"""Offline, read-only V9 wiring audit. Outputs aggregate diagnostics, never weights."""

import argparse
import json
import os
import time
from dataclasses import replace
from pathlib import Path

import torch

from exwm_core.bridge.build import Chain, category
from exwm_core.bridge.manifest import checked, require, verify_model
from exwm_core.model.instruction import FrozenText
from exwm_joint.data import Fit
from exwm_joint.loss import joint_loss, signed_targets
from exwm_joint.model import Config, Joint
from exwm_joint.task import TASK, encode_task, verify_text


def base(overlay):
    """Return a frozen model loaded with the optional signed step-128 diagnostic overlay. Never accept arbitrary partial weights."""
    w = Chain(71)
    if overlay:
        # This exact partial checkpoint is diagnostic only. No decoder calls or resume.
        checked(
            overlay, "53d664b377bc2eb4d58c465695291d5bd8db8a875a9c1a20cafdd0a607299fd7"
        )
        blob = torch.load(overlay, map_location="cpu", weights_only=True, mmap=True)
        require(
            blob["progress"]["next_step"] == 129
            and blob["meta"]["model"] == verify_model(),
            "wrong overlay",
        )
        expected = {k for k, p in w.named_parameters() if category(k) is not None}
        expected.update(k for k, _ in w.named_buffers())
        expected.intersection_update(w.state_dict())
        require(expected == set(blob["state"]), "unexpected tensors")
        s = w.state_dict()
        for k, t in blob["state"].items():
            require(t.dtype == s[k].dtype and t.shape == s[k].shape, k)
            s[k] = t
        require(
            all(
                k in expected
                or k.startswith(
                    (
                        "encoder.visual.dino.model.",
                        "encoder.visual.wan.vae.",
                        "decoder.",
                    )
                )
                for k in s
            ),
            "unknown frozen path",
        )
        w.load_state_dict(s, strict=True)
    return w.eval().requires_grad_(False)


@torch.no_grad()
def main():
    """Inspect two-camera inputs, instruction and action isolation and directional response on one verified fit root."""
    p = argparse.ArgumentParser()
    p.add_argument("--diagnostic-overlay", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(71)
    start = time.monotonic()
    text_dir = Path(os.environ["EXWM_TEXT"])
    verify_text(text_dir)
    if os.environ.get("EXWM_BDDL"):
        checked(Path(os.environ["EXWM_BDDL"]), TASK["bddl_sha"])
    t = FrozenText.from_local(text_dir)
    lang = encode_task(t, [TASK["instruction"]])
    alt = encode_task(t, ["Place the plate on the bowl."])
    del t
    dataset = Fit(os.environ["EXWM_PHYSICAL"])
    net = base(a.diagnostic_overlay)
    pool = dataset.pools[8]
    k = pool[:1]
    root, past, rec, future = dataset.batch(net, 8, k, "cpu")
    window = dataset.bank.window(dataset.bank.rows[k])

    def encode(w):
        """Encode a camera and robot window into the canonical structured latent with the frozen frontend."""
        return net.encode(w).latent.values

    z = encode(window)
    require(torch.isfinite(z).all() and z.shape == (1, 32, 96), "invalid latent")
    repeat = (encode(window) - z).abs().max().item()

    def probe(ti, vi):
        """Mask one time and view combination to quantify its effect on visual latent rows."""
        pixels = window.cameras.rgb.clone()
        pixels[:, ti, vi] = 0
        x = encode(replace(window, cameras=replace(window.cameras, rgb=pixels)))
        return float((x[:, :8] - z[:, :8]).norm())

    shifts = {
        "current_0": probe(-1, 0),
        "current_1": probe(-1, 1),
        "history_0": probe(0, 0),
    }
    require(
        repeat < 1e-5 and min(shifts.values()) > 0,
        "missing camera or unstable frontend",
    )
    out = {
        "scope": "fit connectivity only, untrained joint head",
        "world": "g09_step128_diagnostic"
        if a.diagnostic_overlay
        else "seed71_untrained",
        "rgb": list(window.cameras.rgb.shape),
        "z": list(z.shape),
        "camera_ablation_visual_l2": shifts,
        "repeat_max": repeat,
        "text": list(lang.values.shape),
        "depth": window.cameras.depth_m is not None,
        "teacher_visual_delta_h8": float((future[8].values - z[:, :8]).norm()),
        "modes": {},
    }
    for mode in ("M00", "M10", "M01", "M11"):
        torch.manual_seed(71)
        m = Joint(net.predictor, Config(mode, text_width=lang.values.shape[-1])).eval()
        m.calibrate(*dataset.scale())
        q = rec.query
        plain = m(root, language=lang, history=past)
        both = m(root, language=lang, history=past, query=q)
        other = m(root, language=alt, history=past, query=q)
        phys = m(root, query=q).physical
        for end, keys in enumerate(rec.keys, 1):
            phys.rollout.check_keys(end, keys)
        p = both.proposal
        require(
            torch.equal(plain.proposal.commands, p.commands)
            and torch.equal(phys.latent(8), both.physical.latent(8))
            and torch.equal(phys.latent(8), other.physical.latent(8)),
            "condition leakage",
        )
        if mode == "M00":
            target = signed_targets(root, rec).boundary.position
            mask = target.valid[0, 0, :, :16].all(-1)
            gt = target.values[0, 0, :, :16]
            xyz = torch.stack([st.physical.origin_ref[0, :16] for st in phys.states])
            good = mask[-1] & mask[0]

            def mm(v, good=good):
                """Return the mean Euclidean position error in millimetres for the eligible bodies."""
                return float(v[good].norm(dim=-1).mean() * 1000)

            out["one_root_not_a_score"] = {
                "objects": int(good.sum()),
                "h0_error_mm": mm(xyz[0] - gt[0]),
                "h8_error_mm": mm(xyz[-1] - gt[-1]),
                "h8_copy_error_mm": mm(xyz[0] - gt[-1]),
                "h8_delta_error_mm": mm((xyz[-1] - xyz[0]) - (gt[-1] - gt[0])),
                "h8_stationary_delta_error_mm": mm(gt[-1] - gt[0]),
                "h8_visual_mse": float(
                    (phys.latent(8)[:, 0, :8] - future[8].values).square().mean()
                ),
                "copy_visual_mse": float(
                    (root.canonical()[:, :8] - future[8].values).square().mean()
                ),
            }
            out["tangents"] = {}
            for field in ("U", "X.origin_ref", "X.visual"):
                jac = phys.tangent(net.predictor, field, end=2)
                v = torch.zeros_like(jac.point)
                if field == "U":
                    v[0, 0, 0] = 1
                elif field == "X.origin_ref":
                    v[0, torch.where(good)[0][0], 0] = 1
                else:
                    v[0, 0, 0] = 1
                jv = jac.jvp(v)
                eps = 0.002 if field != "X.origin_ref" else 0.0002
                fd = (jac.fn(jac.point + eps * v) - jac.fn(jac.point - eps * v)) / (
                    2 * eps
                )
                err = float((jv - fd).norm() / fd.norm().clamp_min(1e-8))
                out["tangents"][field] = {
                    "relative_l2": err,
                    "max_abs": float((jv - fd).abs().max()),
                    "h": 2,
                    "eps": eps,
                }
        loss, _ = joint_loss(p, rec, future, m.arm_scale)
        json.dumps(both.export_code(8), allow_nan=False)
        da = float((p.arm - other.proposal.arm).norm())
        dw = float((p.goal.latent(8) - other.proposal.goal.latent(8)).norm())
        require(da > 0 and dw > 0, "text disconnected")
        out["modes"][mode] = {
            "text_swap_arm_l2": da,
            "text_swap_goal_l2": dw,
            "u_to_actor_max": 0,
            "text_to_physical_max": 0,
            "finite_joint_loss": bool(loss.isfinite()),
            "trajectory": list(phys.trajectory().shape),
        }
    out["elapsed_cpu_host_s"] = round(time.monotonic() - start, 2)
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
