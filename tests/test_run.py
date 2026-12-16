"""No real fit optimization. All optimizer state tests use random toy latents."""

import os
import tempfile
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from test_model import fixture

from exwm_core.model.latent_formation import PhysicsCompiler
from exwm_joint.checkpoint import (
    code_id,
    install,
    load_joint,
    read,
    save,
    validate_recipe,
)
from exwm_joint.train import text_batch, text_digest


def test_roundtrip_resume_immutable():
    """Round-trip model and optimizer state and verify that checkpoint names are immutable."""
    net, r, t = fixture("M10")
    parameters = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(parameters)
    meta = {"config": asdict(net.cfg), "world": "example", "code": code_id()}

    def step():
        """Apply one isolated test update for the resume-equivalence assertions."""
        opt.zero_grad(set_to_none=True)
        p = net.generate(r, t)
        (p.arm.square().mean() + p.goal.latent(2).square().mean()).backward()
        opt.step()

    step()
    with torch.no_grad():
        reference = net.eval().generate(r, t).commands
    net.train()
    net.physics.eval()
    with tempfile.TemporaryDirectory(
        dir=Path(__file__).resolve().parents[1] / "reports"
    ) as tmp:
        path = Path(tmp) / "weights.pt"
        save(path, net, opt, 1, meta)
        with pytest.raises(FileExistsError):
            save(path, net, opt, 1, meta)
        with pytest.raises(ValueError):
            load_joint(net.physics, "other", path)
        clone, _ = load_joint(net.physics, "example", path)
        assert all(
            torch.equal(v, clone.state_dict()[k]) for k, v in net.state_dict().items()
        )
        with torch.no_grad():
            torch.testing.assert_close(
                reference, clone.generate(r, t).commands, atol=1e-6, rtol=1e-6
            )
        pt, _ = read(path)
        with pytest.raises(ValueError):
            install(fixture("M11")[0], pt, meta)
        with pytest.raises(ValueError):
            install(net, pt, {**meta, "world": "wrong"})
        step()
        result = net.generate(r, t).commands
        install(net, pt, meta)
        opt.load_state_dict(pt["optimizer"])
        step()
        torch.testing.assert_close(
            result, net.generate(r, t).commands, atol=1e-6, rtol=1e-6
        )
        with path.open("ab") as f:
            f.write(b"changed")
        with pytest.raises(ValueError):
            read(path)


@pytest.mark.parametrize("kind,diagnostic", [("world", True), ("action", False)])
def test_no_unreleased_world(kind, diagnostic):
    """Reject a diagnostic model presented as a completed world release."""
    with pytest.raises(ValueError, match="released"):
        validate_recipe({"kind": kind, "version": 1, "diagnostic": diagnostic})


def test_fair_init():
    """Assert identical initial weights and capacities across the four graph masks."""
    seed_state = fixture("M00")[0].state_dict()
    for mode in ("M01", "M10", "M11"):
        state = fixture(mode)[0].state_dict()
        assert seed_state.keys() == state.keys()
        assert all(torch.equal(seed_state[k], v) for k, v in state.items())
    token = fixture(b=1)[2]
    joined = text_batch(token, 3)
    assert joined.values.shape[0] == 3 and torch.equal(
        joined.values[2], token.values[0]
    )
    assert text_digest(token) == text_digest(text_batch(token, 1))


def test_native_camera_batch_with_stub_encoder():
    """Real camera/history routing and calibration, no DINO/Wan weights or updates."""
    if not os.getenv("EXWM_PHYSICAL"):
        pytest.skip("requires local D293 fit")
    from exwm_joint.data import Fit
    from exwm_joint.loss import joint_loss

    fit = Fit(os.environ["EXWM_PHYSICAL"])
    # One shard. Restrict to a short verified stream for the routing test.
    i = fit.pools[8][0]
    import numpy as np

    rows = np.array([i])
    net, source, t = fixture(b=1)
    captured = []

    class Stub:
        """Mimic the encoder output interface to inspect the exact observation history passed by the fit reader."""

        compiler = PhysicsCompiler()

        def encode(self, w, support=()):
            """Record the window and supply the mock encoder output expected by the test."""
            captured.append(w)
            return SimpleNamespace(latent=source.latent)

    root, history, r, future = fit.batch(Stub(), 8, rows, "cpu")
    assert len(captured) == 4 and len(history) == 1 and set(future) == {2, 8}
    assert captured[0].cameras.rgb.shape == (1, 4, 2, 3, 96, 96)
    assert torch.equal(
        captured[0].robot.actions[:, -1], torch.from_numpy(fit.d["past"][rows, -1])
    )
    assert torch.equal(captured[2].robot.actions[:, -1], r.query.u[:, 0, 1])
    assert torch.equal(captured[3].robot.actions[:, -1], r.query.u[:, 0, 7])
    p = net.generate(root, t, history)
    loss, _ = joint_loss(p, r, future, net.arm_scale)
    assert torch.isfinite(loss)
    with pytest.raises(ValueError):
        fit.records(8, [-1])
    with pytest.raises(ValueError):
        fit.records(8, fit.pools[2][:1])
    h, global_rows = fit.draw(71, 23, 16)
    assert h == 2 and len(set(fit.d["ancestor"][global_rows])) == 16
    assert np.array_equal(global_rows, fit.draw(71, 23, 16)[1])


def test_comparison_protocol():
    """Reject a four-arm comparison when the saved experiment settings disagree."""
    from exwm_joint import MODES
    from exwm_joint.compare import validate_comparison

    registry = {
        m: (
            {
                "config": asdict(fixture(m)[0].cfg),
                "steps": 2048,
                "seed": 71,
                "world": "dummy",
            },
            1024,
        )
        for m in MODES
    }
    validate_comparison(registry)
    registry["M11"][0]["seed"] = 73
    with pytest.raises(ValueError, match="unpaired"):
        validate_comparison(registry)


def test_inference_history_contract():
    """Ensure deployment cannot silently use a different observation lag."""
    from exwm_joint.inference import Session

    net, r, t = fixture()
    s = Session(None, net, None, {"lag": 2})
    past = fixture(tick=15)[1]
    with pytest.raises(ValueError, match="history differs"):
        s.predict(r, words=t)
    with pytest.raises(ValueError, match="history differs"):
        s.predict(r, words=t, history=(fixture(tick=16)[1],))
    p = s.predict(r, words=t, history=(past,)).proposal
    assert not p.commands.requires_grad
    assert s.predict(r, query=p.query(2)).physical.H == 2
