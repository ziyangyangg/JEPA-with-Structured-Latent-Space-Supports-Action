"""Single-root gradient reachability on signed fit samples. No optimizer or weight updates."""

import json
import os

import torch

from exwm_joint.data import Fit
from exwm_joint.foundation import Chain, Stage


def run():
    """Backpropagate one real H8 geometry sample and H2/H8 dynamics samples on CPU. Print finite gradient counts without taking a step."""
    torch.set_num_threads(1)
    f = Fit(os.environ["EXWM_PHYSICAL"])
    w = Chain(71, fit_view=True)
    out = {}
    for name, h in [("geometry", 8), ("dynamics", 8), ("dynamics", 2)]:
        stage = Stage(w, f, name)
        stage.zero_grad(set_to_none=True)
        loss = stage(h, f.pools[h][:1], "cpu")
        sum(loss.values()).backward()
        params = [p for p in stage.parameters() if p.requires_grad]
        gr = [p.grad for p in params if p.grad is not None]
        if (
            not gr
            or not all(torch.isfinite(x).all() for x in gr)
            or not any(x.abs().max() > 0 for x in gr)
        ):
            raise RuntimeError("missing/nonfinite gradient")
        out[name + str(h)] = {
            "gradient_tensors": len(gr),
            "trainable_tensors": len(params),
            "terms": {k: float(v.detach()) for k, v in loss.items()},
        }
    print(
        json.dumps(
            {
                "scope": "one fit root per check, pretrained vision, no optimizer, GC0",
                "results": out,
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    run()
