"""No-update CPU test of real portable fit data, text, vision and policy gradients."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from exwm_core.bridge.build import Chain
from exwm_core.bridge.manifest import require
from exwm_core.model.instruction import FrozenText
from exwm_joint.annotation import signed_views
from exwm_joint.code import World
from exwm_joint.compare import measure, summarize
from exwm_joint.evaluate import physical_metrics
from exwm_joint.fitpack import PortableFit
from exwm_joint.loss import joint_loss
from exwm_joint.model import Config, Joint
from exwm_joint.statistics import summarize as stats
from exwm_joint.task import TASK, encode_task, verify_text
from exwm_joint.train import audit
from tools.frozen_query import score as reading_ablation
from tools.frozen_query import summarize as reading_summary


def run(f, text_dir):
    """Verify portable statistics, real input gradients, proposal feedback and the four modes. Return a JSON-ready diagnostic dictionary."""
    torch.set_num_threads(1)
    verify_text(text_dir)
    words = encode_task(FrozenText.from_local(text_dir), [TASK["instruction"]])
    counts = stats(f)
    expected = json.loads(
        (Path(__file__).resolve().parents[1] / "reports/fit_stats.json").read_text()
    )
    require(json.loads(json.dumps(counts)) == expected, "portable statistics changed")
    w = Chain(71, fit_view=True)
    result = {
        "scope": "fit only, GC0 random dynamics and untrained heads, no optimizer",
        "all_statistics_match": True,
        "audit": audit(f),
        "horizons": {},
    }
    for h in (2, 8):
        root, past, r, future = f.batch(w, h, f.pools[h][:1], "cpu")
        annotations = signed_views(root, r)
        require(
            annotations["Jacobian"]["A"] is None
            and annotations["Joint"]["reward"] is None,
            "unexpected teacher",
        )
        raw = World.from_rollout(w.predictor(root, r.query, emit_code=True))
        scores = physical_metrics(raw, r, future)
        runs = {}
        metrics = {}
        for mode in ["M00", "M10", "M01", "M11"]:
            torch.manual_seed(71)
            cfg = Config(mode, text_width=words.values.shape[-1])
            net = Joint(w.predictor, cfg)
            net.calibrate(*f.scale())
            net.train()
            net.physics.eval()
            pred = net(root, language=words, history=past)
            loss, _ = joint_loss(pred.proposal, r, future, net.arm_scale)
            loss.backward()
            pp = [p for p in net.parameters() if p.requires_grad]
            require(
                all(p.grad is not None and torch.isfinite(p.grad).all() for p in pp),
                "missing head gradient",
            )
            net.eval()
            with torch.no_grad():
                physical = net.commanded(root, pred.proposal.query(h))
                require(
                    physical.trajectory().isfinite().all(), "invalid proposal rollout"
                )
                fast = net.action_only(root, words, past)
                torch.testing.assert_close(
                    fast, pred.proposal.commands, rtol=1e-6, atol=1e-6
                )
                metrics[mode] = measure(pred.proposal, r)
            if cfg.a_reads_w:
                paired = reading_summary(reading_ablation(net, root, past, words, r))
                require(
                    paired["translation_cmd_l2"]["parents"] == 1, "masked read check"
                )
            runs[mode] = {
                "frozen_read_control_checked": cfg.a_reads_w,
                "config": asdict(cfg),
                "trainable": sum(p.numel() for p in pp),
                "gradients_checked": len(pp),
                "proposal_rollout_shape": list(physical.trajectory().shape),
            }
        summary = summarize(metrics)
        result["horizons"][h] = {
            "checked_physical_metrics": sorted(scores),
            "paired_policy_metrics": sorted(summary),
            "modes": runs,
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit-pack", type=Path, required=True)
    p.add_argument("--text-dir", type=Path, required=True)
    a = p.parse_args()
    print(
        json.dumps(run(PortableFit(a.fit_pack), a.text_dir), indent=2, allow_nan=False)
    )
