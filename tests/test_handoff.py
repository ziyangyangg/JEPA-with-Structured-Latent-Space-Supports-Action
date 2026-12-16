"""Integration contracts for data receipts, quantization, interfaces and fair comparisons."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_model import fixture, qbatch

from exwm_joint.acquire import copy_pinned
from exwm_joint.annotation import directional_review
from exwm_joint.code import osc_tokens
from exwm_joint.conditions import ControlCode, decode_tokens
from exwm_joint.model import Config
from exwm_joint.task import TASK, require_task
from exwm_joint.variants import CONTROLLED, loss_weights


def test_code_fidelity_and_injection():
    """Check WC1 round trips and the priority of continuous commands over quantized codes."""
    net, r, t = fixture()
    encoder = SimpleNamespace(encode=lambda strings: t)
    u = qbatch().u.clone()
    u[..., 4] = 0.001238
    tokens = osc_tokens(u)
    name = (TASK["instruction"],) * 2
    code = ControlCode(name, u, tokens)
    out = code.predict(net, r, encoder)
    assert torch.equal(out.physical.rollout.query.u, u)
    json_out = out.export_code(1)
    assert json_out["blocks"]["INTENT"]["instruction"] == list(name)
    assert json_out["blocks"]["OSC"]["tokens"] == tokens[:, :, 0].tolist()
    assert out.precision == "continuous_fp32"
    result = ControlCode(tokens=tokens).predict(net, r)
    assert result.precision == "wc1_quantized"
    assert torch.equal(result.physical.rollout.query.u, decode_tokens(tokens))
    assert torch.equal(osc_tokens(decode_tokens(tokens)), tokens)
    pure = ControlCode(texts=name).predict(net, r, encoder)
    assert torch.equal(out.proposal.arm, pure.proposal.arm)
    assert pure.physical is None
    assert pure.export_code(1)["blocks"]["OSC"]["u"] is None
    with pytest.raises(ValueError):
        ControlCode(name, u, tokens + 1)
    with pytest.raises(ValueError):
        ControlCode()
    with pytest.raises(ValueError):
        require_task("move something")


@pytest.mark.parametrize("arm", CONTROLLED)
def test_variants(arm):
    """Check that a selected intervention affects only the intended control."""
    net, r, t = fixture(mode="M10")
    net.cfg = replace(net.cfg, variant=arm)
    past = fixture(tick=15)[1]
    p = net.generate(r, t, (past,))
    if arm == "no_text":
        alt = net.generate(r, replace(t, values=-t.values), (past,))
        assert torch.equal(p.commands, alt.commands)
        assert torch.equal(p.goal.latent(8), alt.goal.latent(8))
    if arm == "no_history":
        alt = net.generate(r, t, (fixture(tick=10)[1],))
        assert torch.equal(p.commands, alt.commands)
    if arm == "no_goal_gradient":
        assert (
            torch.autograd.grad(p.arm.sum(), net.w.weight, allow_unused=True)[0] is None
        )
    assert sum(loss_weights(arm).values()) > 0
    if arm == "no_goal_loss":
        assert sum(loss_weights(arm).values()) == 2
    if arm == "no_contact":
        assert loss_weights(arm)["contact"] == 0


def test_bad_arms_and_paired_effect():
    """Reject unsupported combinations and recover the constructed paired effect."""
    from exwm_joint.compare import summarize

    with pytest.raises(ValueError):
        Config("M00", variant="visual_query_only")
    with pytest.raises(ValueError):
        Config("M10", variant="none")
    values = {"M00": 4.0, "M10": 2.0, "M01": 3.0, "M11": 0.5}
    scores = {
        k: {(i, 0, "root", 8, "hash"): {"e": v + i} for i in (0, 1)}
        for k, v in values.items()
    }
    assert summarize(scores)["e"]["contrasts"]["interaction"]["delta"] == -0.5


def test_jacobian_qualification():
    """Require valid directions and verify that a numerical screen never grants training permission."""
    key = {
        "source": "synthetic",
        "ancestor": "0",
        "snapshot": "s",
        "world": 0,
        "j": 0,
        "h": 2,
        "field": "xyz",
        "axis": "x",
        "unit": "m/m",
        "kind": "B",
    }
    v = np.array([0, -1, 1, -2, 2])[:, None] * np.array([[0.1, 0.1, 0, 0.1]])
    v[4, 1] = 1
    kw = {
        "replay_ok": True,
        "receipt_ok": True,
        "mode_stable": True,
        "source_mask": [True, True, True, False],
    }
    out = directional_review(key, 0.1, v, [1e-6] * 4, **kw)
    assert not out["can_train"] and out["mask"].tolist() == [True, False, False, False]
    assert out["slope"][0] == 1 and np.isnan(out["slope"][1:]).all()
    kw["mode_stable"] = False
    assert not directional_review(key, 0.1, v, [1e-6] * 4, **kw)["mask"].any()


def test_fetch_and_integrity(tmp_path):
    """Reject untrusted or changed content and verify immutable local acquisition."""
    from hashlib import sha256

    source = tmp_path / "part"
    source.write_bytes(b"sample")
    h = sha256(source.read_bytes()).hexdigest()
    dest = tmp_path / "copy"
    copy_pinned(str(source), dest, h, 6)
    assert dest.read_bytes() == source.read_bytes()
    with pytest.raises(ValueError):
        copy_pinned(str(source), tmp_path / "bad", "0" * 64)
    assert not (tmp_path / "bad").exists()
    with pytest.raises(ValueError):
        copy_pinned("http://invalid/", tmp_path / "bad", h)


def test_matrix_and_qualified_views():
    """Check four registered arms, ten controls and one caption per repeated text embedding."""
    from exwm_joint.plan import matrix
    from exwm_joint.task import TaskWords
    from exwm_joint.train import text_batch

    registry = matrix()
    assert len(registry["main"]) == 4 and len(registry["controls"]) == 10
    t = fixture(b=1)[2]
    x = text_batch(TaskWords(t.values, t.valid, ("verified",)), 2)
    assert x.captions == ("verified", "verified")


def test_signed_views():
    """Require common keys, no unobserved derivatives, and identical BC and Code command tensors."""
    import os

    if not os.environ.get("EXWM_PHYSICAL"):
        pytest.skip("requires signed D293.fit")
    from exwm_joint.annotation import signed_views
    from exwm_joint.data import Fit

    f = Fit(os.environ["EXWM_PHYSICAL"])
    rec = f.records(2, f.pools[2][:1])
    r = fixture(b=1, keys=rec.observed)[1]
    v = signed_views(r, rec)
    assert (
        v["Jacobian"]["B"] is None
        and v["Code"]["causal_pair"] is None
        and v["Joint"]["reward"] is None
    )
    assert torch.equal(v["BC"]["commands"], v["Code"]["OSC"]["continuous"])
    assert torch.equal(v["Code"]["OSC"]["tokens"], osc_tokens(rec.query.u[:, 0]))


def test_benchmark_pairing():
    """Reject incomplete or unmatched LIBERO reports and count wins in a paired panel."""
    import hashlib
    import json

    from benchmarks.libero import SUITES, catalog
    from exwm_joint.benchmark import PROFILES, compare

    groups = dict(zip(SUITES, PROFILES["libero40"]["groups"], strict=True))
    cases = [
        {"id": str(i * 50 + j), "group": groups[suite], "task": uid}
        for i, (suite, uid) in enumerate(catalog())
        for j in range(50)
    ]
    m = {
        k: "check"
        for k in (
            "evaluator_commit",
            "task_catalog_sha256",
            "instructions_sha256",
            "controller",
            "step_limits",
            "views",
            "training_scope",
        )
    }
    m.update(profile="libero40", cases=cases)
    d = hashlib.sha256(
        json.dumps(m, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    a = {
        "seed": 71,
        "checkpoint_sha256": "example",
        "model": "a",
        "protocol_sha256": d,
        "episodes": [{"id": str(i), "success": i > 0} for i in range(2000)],
    }
    b = {**a, "episodes": [{"id": str(i), "success": True} for i in range(2000)]}
    assert compare(m, a, b)["wins"] == 1
    with pytest.raises(ValueError):
        compare(m, a, {**b, "episodes": b["episodes"][1:]})
    with pytest.raises(ValueError):
        compare({**m, "profile": "plus_released"}, a, b)
    with pytest.raises(ValueError):
        compare({**m, "step_limits": "different"}, a, b)


@pytest.mark.parametrize("mode", ["M00", "M10", "M01", "M11"])
def test_action_shortcut(mode):
    """For each mode compare direct actions with complete generation and count required world calls."""
    from unittest.mock import patch

    net, r, t = fixture(mode)
    past = (fixture(tick=15)[1],)
    with pytest.raises(ValueError):
        net.action_only(r, t, past)
    net.eval()
    with torch.no_grad():
        ref = net.generate(r, t, past).commands
    with patch.object(net, "_prior", wraps=net._prior) as f:
        out = net.action_only(r, t, past)
        assert f.call_count == (2 if mode[1] == "1" else 0)
    torch.testing.assert_close(out, ref, rtol=1e-6, atol=1e-6)
    assert torch.equal(out[..., 6], ref[..., 6])


def test_eval_measurements():
    """Check H2 error signals and the reduced short-prefix schedule using signed fit records."""
    import os

    if not os.environ.get("EXWM_PHYSICAL"):
        pytest.skip("requires D293 fit")
    from exwm_joint.data import Fit, FutureTeacher
    from exwm_joint.evaluate import average, physical_metrics

    f = Fit(os.environ["EXWM_PHYSICAL"])
    assert sum(f.draw(71, i, 4, short_period=16)[0] == 2 for i in range(16)) == 1
    r = f.records(2, f.pools[2][:1])
    net, root, _ = fixture(b=1, keys=r.observed)
    world = net.commanded(root, r.query)
    metric = physical_metrics(
        world, r, {2: FutureTeacher(r.keys[1], torch.zeros(1, 8, 96))}
    )
    assert all(np.isfinite(list(metric.values())))
    assert average({("p", "a"): metric})["h0_mm"]["parents"] == 1
