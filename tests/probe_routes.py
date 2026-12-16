"""Exercise the full GC1 width on a synthetic observation, no training or downloads."""

import json

import torch
from test_model import fixture, qbatch

from exwm_core.model.decoder import InstructionTokens
from exwm_core.model.predictor_v9 import Predictor, PredictorConfig, Run
from exwm_joint import Config, Joint


def probe(mode):
    """Exercise both gradient directions for one mode using synthetic text and return norms and command invariance diagnostics."""
    root = fixture(b=1)[1]
    past = fixture(b=1, tick=15)[1]
    torch.manual_seed(71)
    f = (
        Predictor(
            PredictorConfig(
                run=Run.GC1,
                width=192,
                heads=6,
                layers=3,
                ffn=384,
                action_width=64,
                code_seed=7101,
            )
        )
        .eval()
        .requires_grad_(False)
    )
    net = Joint(f, Config(mode))
    text = InstructionTokens(
        torch.randn(1, 9, 1024), torch.ones(1, 9, dtype=torch.bool)
    )
    q = qbatch(b=1, candidates=2, h=8)
    p = net(root, language=text, query=q, history=(past,))
    arm = p.proposal.arm
    future = p.proposal.goal.latent(8)
    w2a = (
        torch.autograd.grad(arm.square().mean(), net.w.weight, retain_graph=True)[0]
        .norm()
        .item()
    )
    a2w = torch.autograd.grad(future.square().mean(), net.a.weight)[0].norm().item()
    assert (w2a > 0) == (mode[1] == "1") and (a2w > 0) == (mode[2] == "1")
    with torch.no_grad():
        alt = qbatch(b=1, candidates=2, h=8)
        alt.u[..., 0] = 0.5
        changed = net(root, language=text, query=alt, history=(past,))
        delta = (changed.proposal.commands - p.proposal.commands).abs().max().item()
        shift = (
            (changed.physical.trajectory() - p.physical.trajectory()).abs().max().item()
        )
        assert delta == 0 and shift > 0
    return {
        "trainable": sum(v.numel() for v in net.parameters() if v.requires_grad),
        "arm_loss_grad_w_norm": w2a,
        "goal_loss_grad_a_norm": a2w,
        "external_u_change_max_actor_delta": delta,
        "external_u_change_max_physical_point_delta_m": shift,
    }


if __name__ == "__main__":
    result = {m: probe(m) for m in ("M00", "M10", "M01", "M11")}
    assert len({r["trainable"] for r in result.values()}) == 1
    print(
        json.dumps(
            {
                "scope": "synthetic input, random initialization, CPU FP32, no updates",
                "seed": 71,
                "torch": str(torch.__version__),
                "results": result,
            },
            indent=2,
            allow_nan=False,
        )
    )
