"""Model contracts for masked attention, histories, derivative support and branch causality."""

from dataclasses import replace

import pytest
import torch

from exwm_core.model.decoder import InstructionTokens, SampleKey
from exwm_core.model.latent_formation import PhysicsCompiler, StructuredLatent
from exwm_core.model.latent_physics import controller_mask
from exwm_core.model.predictor import StepRoot
from exwm_core.model.predictor_v9 import (
    CommandBatch,
    Predictor,
    PredictorConfig,
    Run,
)
from exwm_joint import MODES, Config, Joint, osc_tokens


def fixture(mode="M11", b=2, tick=17, keys=None, horizon=8):
    """Create a small differentiable root, text and policy for CPU contract tests without any test-set data."""
    torch.manual_seed(71)
    x = torch.randn(b, 32, 96) * 0.1
    x[:, 24, 38:76] = controller_mask("D293_OSC", x.device)
    x[:, 8:24, 3:9] = torch.tensor([1.0, 0, 0, 0, 1, 0])
    x[:, 25:28, 3:9] = x[:, 8:11, 3:9]
    z = StructuredLatent(x, "world", "D293_OSC")
    keys = keys or tuple(
        SampleKey(
            "p" + str(i),
            0,
            f"env{i}@{tick}",
            "observed",
            0,
            "D293_OSC",
            "world",
            (0, 1),
            "test",
        )
        for i in range(b)
    )
    root = StepRoot.compile(z, PhysicsCompiler().requires_grad_(False), keys)
    lang = InstructionTokens(torch.randn(b, 3, 12), torch.ones(b, 3, dtype=torch.bool))
    f = Predictor(
        PredictorConfig(
            run=Run.GC1, width=24, heads=3, layers=1, ffn=48, action_width=16
        )
    )
    f.eval().requires_grad_(False)
    return Joint(f, Config(mode, text_width=12, horizon=horizon)), root, lang


@pytest.mark.parametrize("mode", MODES)
def test_ablation_gradient(mode):
    """Verify which query embeddings receive the two cross-stream gradients in each mode."""
    net, r, t = fixture(mode)
    p = net.generate(r, t)
    w2a = torch.autograd.grad(
        p.arm.square().sum(), net.w.weight, retain_graph=True, allow_unused=True
    )[0]
    a2w = torch.autograd.grad(
        p.goal.latent(2).square().sum(),
        net.a.weight,
        retain_graph=True,
        allow_unused=True,
    )[0]

    def active(g):
        """Inspect the selected gradient path under the requested information-flow mask."""
        return False if g is None else bool(g.abs().max() > 0)

    assert active(w2a) == (mode[1] == "1")
    assert active(a2w) == (mode[2] == "1")
    joint = p.arm.sum() + p.close_logit.sum() + p.goal.latent(8).sum()
    joint.backward()
    assert all(
        v.grad is not None and torch.isfinite(v.grad).all()
        for v in net.parameters()
        if v.requires_grad
    )


@pytest.mark.parametrize("h", [2, 8])
def test_fit_labels(h):
    """Real released training labels. Deliberately synthetic Z, no released weights."""
    import os

    if not os.getenv("EXWM_PHYSICAL"):
        pytest.skip("requires local signed D293 fit")
    from exwm_joint.data import Fit, FutureTeacher, combine
    from exwm_joint.loss import joint_loss

    x = Fit(os.environ["EXWM_PHYSICAL"])
    assert x.info[8]["with_requested_history"] == 11076
    assert x.info[2]["with_requested_history"] == 744
    step = 3 if h == 2 else 0
    k = x.draw(71, step, 2)[1]
    records = x.records(h, k)
    rec = combine([(records, 1), (records, 0)])
    assert rec.keys[0][0] == records.keys[0][1]
    assert torch.equal(records.query.u.flip(0), rec.query.u)
    net, r, t = fixture(keys=rec.observed)
    p = net.generate(r, t)
    targets = {j: FutureTeacher(rec.keys[j - 1], torch.randn(2, 8, 96)) for j in {h, 2}}
    with pytest.raises(ValueError, match="teacher key"):
        joint_loss(
            p,
            rec,
            {**targets, 2: replace(targets[2], keys=records.keys[1])},
            net.arm_scale,
        )
    loss, _terms = joint_loss(p, rec, targets, net.arm_scale)
    loss.backward()
    assert (
        torch.isfinite(loss)
        and net.read[-1].weight.grad.norm() > 0
        and net.drive[-1].weight.grad.norm() > 0
    )
    from exwm_joint.compare import measure, summarize

    scores = {
        mode: measure(fixture(mode, keys=rec.observed)[0].generate(r, t), rec)
        for mode in MODES
    }
    table = summarize(scores)
    assert table["translation_cmd_l2"]["parents"] == 2
    assert table["goal_object_delta_mm"]["M00"]["delta_vs_M00"] == 0
    scores["M11"].popitem()
    with pytest.raises(ValueError, match="mismatched"):
        summarize(scores)
    bad = rec.query.u.clone()
    bad[0, 0, 0, 0] += 0.001
    with pytest.raises(ValueError, match="prefix"):
        joint_loss(
            p, replace(rec, query=replace(rec.query, u=bad)), targets, net.arm_scale
        )


def qbatch(b=2, candidates=2, h=2):
    """Create a bounded [B,K,H,7] command query and a matching interval clock."""
    u = torch.zeros(b, candidates, h, 7)
    u[..., 6] = 1
    u[:, 1:, :, 1] = 0.22
    return CommandBatch.from_ns(u, torch.full(u.shape[:-1], 50000000, dtype=torch.long))


@pytest.mark.parametrize("mode", MODES)
def test_three_routes_no_teacher_leakage(mode):
    """Verify language, command and joint routing on the same root, with external commands isolated."""
    net, r, t = fixture(mode)
    q = qbatch()
    command = net(r, query=q).physical
    lang = net(r, language=t)
    result = net(r, language=t, query=q)
    alt = replace(q, u=q.u.clone().requires_grad_())
    with torch.no_grad():
        alt.u[..., 0] += 0.3
    changed = net(r, language=t, query=alt)
    for a in (result, changed):
        assert torch.equal(a.proposal.commands, lang.proposal.commands)
        assert torch.equal(a.proposal.goal.latent(8), lang.proposal.goal.latent(8))
    assert (
        torch.autograd.grad(changed.proposal.arm.sum(), alt.u, allow_unused=True)[0]
        is None
    )
    assert not torch.equal(changed.physical.latent(2), command.latent(2))
    original = net.physics(r, q, emit_code=True)
    assert torch.equal(result.physical.trajectory(), original.trajectory())
    assert torch.equal(result.physical.latent(2), command.latent(2))
    other = net(r, language=replace(t, values=t.values.neg()), query=q)
    assert torch.equal(other.physical.latent(2), command.latent(2))
    assert not torch.equal(other.proposal.arm, lang.proposal.arm)
    assert not torch.equal(other.proposal.goal.latent(8), lang.proposal.goal.latent(8))
    assert not torch.equal(other.goal_gap_m, result.goal_gap_m)
    assert result.code(2)["blocks"]["INTENT"]["residual_to_goal_m"].shape == (
        2,
        2,
        19,
        3,
    )
    assert lang.proposal.goal.trajectory().shape == (2, 1, 9, 19, 6, 3)
    assert lang.proposal.query().u.shape == (2, 1, 8, 7)
    assert lang.proposal.goal.code(1)["blocks"]["OSC"]["u"] is None
    with pytest.raises(ValueError):
        lang.proposal.goal.tangent(net.physics)
    with pytest.raises(TypeError):
        net.generate(r, t, query=q)


def test_history_and_bad_inputs():
    """Reject invalid history identities, clocks and malformed conditions before generation."""
    net, r, t = fixture()
    past = fixture(tick=15)[1]
    val = net(r, language=t, history=(past,)).proposal
    assert not torch.equal(val.arm, net.generate(r, t).arm)
    for seq in (
        (r,),
        (fixture(tick=18)[1],),
        (past, past),
        (past, fixture(tick=14)[1]),
    ):
        with pytest.raises(ValueError):
            net.generate(r, t, history=seq)
    wrong = fixture(keys=tuple(replace(k, root="other@13") for k in r.snapshot.keys))[1]
    with pytest.raises(ValueError):
        net.generate(r, t, history=(wrong,))
    with pytest.raises(ValueError):
        net(r)
    invalid = replace(t, valid=torch.zeros_like(t.valid))
    with pytest.raises(ValueError):
        net.generate(r, invalid)
    t.valid[:, 1] = False
    bad = t.values.clone()
    bad[:, 1] = float("nan")
    assert torch.equal(
        net.generate(r, t).commands, net.generate(r, replace(t, values=bad)).commands
    )
    q = qbatch()
    for q2 in (
        replace(q, known=~q.known),
        replace(q, dt_s=q.dt_s * 2),
        replace(q, u=q.u * 2),
        replace(q, u=q.u * 0),
    ):
        with pytest.raises(ValueError):
            net(r, query=q2)


def test_code_wc1():
    """Check normalized command bounds, rotation sensitivity and jaw encoding."""
    import json

    from exwm_joint.code import BLOCKS

    x = torch.tensor([0.02520143, -0.00003525, 0.51396622, 0.0, 0.0, 0.0, 1.0])
    assert osc_tokens(x).tolist() == [2100, 2048, 3101, 2048, 2048, 2048, 4098]
    x[3:6] = torch.tensor([1e-10, -1e-10, -1.0])
    x[6] = -1
    assert osc_tokens(x)[3:].tolist() == [2049, 2047, 0, 4097]
    net, r, _t = fixture()
    w = net(r, query=qbatch()).physical
    o = w.code(2)
    assert tuple(o["blocks"]) == BLOCKS
    assert not o["executed"] and o["end_ns"] == 100000000
    assert o["blocks"]["CONTACT"]["global_probability"].shape == (2, 2, 6)
    assert torch.equal(
        o["blocks"]["SCENE"]["attached_world_m"], w.trajectory()[:, :, 2]
    )
    pos = o["blocks"]["SCENE"]["origin_world_m"]
    assert torch.equal(
        o["blocks"]["RELATE"]["delta_xyz_world_m"][:, :, 4, 2],
        pos[:, :, 2] - pos[:, :, 4],
    )
    assert o["blocks"]["EXECUTE"]["tau_Nm"] is None
    raw = w.export_code(2)
    assert raw["blocks"]["DYNAMICS"]["q_rad_before"]["value"][0][0] == [None] * 7
    json.dumps(raw, allow_nan=False)


def test_tangent_adjoint_and_finite_differences():
    """Compare JVP to numerical differences and check the VJP inner-product identity."""
    net, r, _ = fixture(b=1)
    w = net(r, query=qbatch(1, 1)).physical
    for field in ("U", "X.origin_ref"):
        tangent = w.tangent(net.physics, field, read=lambda x, c: x.physical.origin_ref)
        v = torch.randn_like(tangent.point) * 0.1
        jv = tangent.jvp(v)
        weight = torch.randn_like(jv)
        torch.testing.assert_close(
            (weight * jv).sum(), (tangent.vjp(weight) * v).sum(), rtol=2e-4, atol=1e-6
        )
        eps = 2e-3
        fd = (
            tangent.fn(tangent.point + v * eps) - tangent.fn(tangent.point - v * eps)
        ) / (2 * eps)
        torch.testing.assert_close(jv, fd, rtol=0.01, atol=3e-5)


@pytest.mark.parametrize("h", [16, 32])
def test_long_proposal_short_physics(h):
    """Allow longer proposals without silently extending the physical forecast horizon."""
    net, r, t = fixture(horizon=h)
    p = net.generate(r, t)
    assert p.arm.shape == (2, h, 6) and p.goal.H == 8
    with pytest.raises(ValueError):
        p.query(9)


def test_candidates_causal_and_structured_joint_export():
    """Verify causal candidate independence and the shape of joint WC1 output."""
    import json

    net, r, t = fixture()
    q = qbatch(h=3)
    o = net(r, language=t, query=q)
    q2 = replace(q, u=q.u.clone())
    q2.u[:, 1, -1, 0] = 0.9
    other = net(r, language=t, query=q2)
    assert torch.equal(o.physical.latent(2), other.physical.latent(2))
    assert torch.equal(o.physical.latent(3)[:, 0], other.physical.latent(3)[:, 0])
    assert not torch.equal(o.physical.latent(3)[:, 1], other.physical.latent(3)[:, 1])
    doc = other.export_code(3)
    assert doc["blocks"]["OSC"]["u"][0][1][0] == pytest.approx(0.9)
    assert (
        doc["blocks"]["INTENT"]["proposed_u"][0][1]
        == other.proposal.commands[0, 2].tolist()
    )
    assert doc["blocks"]["DYNAMICS"]["q_rad_before"]["observed"][0][0] == [False] * 7
    json.dumps(doc, allow_nan=False)
