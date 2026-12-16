"""Optional D293-only cold-start path. It cannot issue an official V9 release.
No physical Jacobian labels are present here. Use GC0, keep GC1 release loading separate.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from exwm_core.bridge.build import Chain
from exwm_core.bridge.manifest import publish, require, sha, verify_model
from exwm_core.bridge.routes import observed
from exwm_core.model.predictor_data import D293FingerCalibration
from exwm_core.model.predictor_supervision import PredictorLoss
from exwm_core.model.predictor_v9 import Run

from .checkpoint import code_id, read
from .fitpack import PortableFit
from .loss import reduce_root, signed_targets

LENGTH = {"geometry": 4096, "dynamics": 20480}


def geometry(root, y):
    # No assumed negatives for unobserved bodies. D293 contains five labelled entities.
    """Compare the five H0 object assignments against positions, rotations, velocities and occupancy. Return one masked scalar."""
    b = y.boundary
    st = root.state
    terms = {}
    for name, value, scale in (
        ("position", st.origin_ref, 0.05),
        ("rotation", st.rotation_ref_from_body, 0.2),
        ("velocity", st.velocity_ref, 0.1),
        ("omega", st.omega_ref, 1.0),
    ):
        label = getattr(b, name)
        mask = label.valid[:, 0, 0, :16]
        truth = label.values[:, 0, 0, :16]
        while mask.ndim < truth.ndim:
            mask = mask.unsqueeze(-1)
        pred = value[:, :16]
        terms[name] = reduce_root(
            F.smooth_l1_loss(
                pred / scale, truth.masked_fill(~mask, 0) / scale, reduction="none"
            ),
            mask,
        )
    target = b.position.valid[:, 0, 0, :16].all(-1)
    require((target.sum(1) == 5).all(), "D293 needs five verified H0 objects")
    # D293-only slot allocation auxiliary (not a visibility label).
    slots = F.binary_cross_entropy_with_logits(
        root.snapshot.fixed.existence_logits[:, :16], target.float()
    )
    return terms["position"] + 0.2 * (
        terms["rotation"] + terms["velocity"] + terms["omega"] + slots
    )


def dynamics(predictor, root, r, y, teachers):
    """Roll the issued query from the observed root. Return scalar state, trajectory, contact and visual losses for h=2 or 8."""
    pred = predictor(root, r.query, emit_code=True)
    obj = PredictorLoss(
        Run.GC0, horizons=tuple(i for i in (1, 2, 4, 8) if i <= len(r.keys))
    )
    atoms = obj(predictor, pred, y, code_scheduled=True)
    terms = obj.reduce_update([atoms], direction_scheduled=False)
    require(set(teachers) == {2, len(r.keys)}, "wrong teacher times")
    vis = []
    for end, t in teachers.items():
        require(
            t.keys == r.keys[end - 1] and not t.values.requires_grad,
            "future teacher identity",
        )
        vis.append(F.smooth_l1_loss(pred.latent(end)[:, 0, :8], t.values))
    return {
        "state": terms.state,
        "trajectory": terms.trajectory,
        "contact": terms.code,
        "visual": torch.stack(vis).mean(),
    }


def state(w):
    """Collect world tensors while excluding the pinned vision backbones and unused decoder."""
    return {
        k: v
        for k, v in w.state_dict().items()
        if not k.startswith(("encoder.visual.dino.", "encoder.visual.wan.", "decoder."))
    }


def restore(w, data):
    """Validate the exact tensor keys, shapes and dtypes before replacing the trainable world components."""
    current = state(w)
    require(set(data) == set(current), "incomplete D293 foundation")
    for k, value in data.items():
        require(
            value.shape == current[k].shape
            and value.dtype == current[k].dtype
            and torch.isfinite(value).all(),
            k,
        )
    w.load_state_dict({**w.state_dict(), **data}, strict=True)


def load_foundation(path, device, bank=None, stage="dynamics"):
    """Authenticate a completed phase and restore a frozen Chain plus its digest. Optionally verify fit calibration."""
    blob, digest = read(path)
    meta = blob["meta"]
    require(
        blob["kind"] == "d293_gc0"
        and meta["phase"] == stage
        and blob["step"] == LENGTH[stage]
        and meta["code"] == code_id()
        and meta["model"] == verify_model(),
        "wrong phase, code, or incomplete foundation",
    )
    w = Chain(meta["seed"], fit_view=True)
    restore(w, blob["state"])
    f = blob["calibration"]
    if bank is not None:
        require(
            torch.equal(bank.tool.slope, f["slope"])
            and torch.equal(bank.tool.offset_m, f["offset"])
            and set(f["parents"]) == set(bank.tool.parents),
            "calibration mismatch",
        )
    w.joint_calibration = D293FingerCalibration(
        f["slope"].to(device), f["offset"].to(device), frozenset(f["parents"])
    )
    return w.eval().requires_grad_(False).to(device), digest


class Stage(nn.Module):
    """One training phase with an explicit parameter whitelist. The fixed visual teachers stay out of gradient updates."""

    def __init__(self, w, fit, phase):
        """Enable geometry components or the dynamical predictor on the supplied Chain for this phase."""
        super().__init__()
        self.w, self.fit, self.phase = w, fit, phase
        w.eval().requires_grad_(False)
        if phase == "geometry":
            for m in (
                w.formation,
                w.compiler,
                w.encoder.visual.fusion,
                w.encoder.local
                if hasattr(w.encoder, "local")
                else w.encoder.visual.local,
            ):
                m.requires_grad_(True)
        else:
            w.predictor.requires_grad_(True).train()

    def forward(self, h, k, device):
        """Read B indices at a shared horizon and return a mapping of differentiable scalar terms."""
        f = self.fit
        if self.phase == "geometry":
            r = f.records(h, k).to(device)
            _, root, _ = observed(
                self.w, f.bank.window(f.bank.rows[k], device), r.observed, decode=False
            )
            root = f.bank.calibrate(root)
            return {"geometry": geometry(root, signed_targets(root, r, Run.GC0))}
        root, _, r, teachers = f.batch(self.w, h, k, device, with_history=False)
        return dynamics(
            self.w.predictor, root, r, signed_targets(root, r, Run.GC0), teachers
        )


def save(path, w, opt, meta, step, tool):
    """Persist a phase checkpoint, optimizer, calibration and parameter provenance with a SHA-256 sidecar."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as fp:
        tmp = Path(fp.name)
    try:
        torch.save(
            {
                "kind": "d293_gc0",
                "meta": meta,
                "step": step,
                "state": state(w),
                "optimizer": opt.state_dict(),
                "calibration": {
                    "slope": tool.slope,
                    "offset": tool.offset_m,
                    "parents": sorted(tool.parents),
                },
            },
            tmp,
        )
        digest = sha(tmp)
        os.link(tmp, path)
        publish(str(path) + ".sha256", f"{digest}  {path.name}\n".encode())
    finally:
        tmp.unlink(missing_ok=True)


def run():
    """Parse the world training command, distribute a single global root draw, update the selected phase and save on rank zero."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=LENGTH, required=True)
    p.add_argument("--fit-pack", type=Path, required=True)
    p.add_argument("--geometry", type=Path)
    p.add_argument("--train", action="store_true", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--resume", type=Path)
    p.add_argument("--stop-at", type=int)
    p.add_argument("--seed", type=int, default=71)
    p.add_argument("--batch-size", type=int, default=4)
    a = p.parse_args()
    limit = LENGTH[a.phase] if a.stop_at is None else a.stop_at
    require(0 < limit <= LENGTH[a.phase], "invalid stop")
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    size = int(os.environ.get("WORLD_SIZE", "1"))
    require(
        0 < a.batch_size * size <= 100 and bool(a.geometry) == (a.phase == "dynamics"),
        "batch size or predecessor",
    )
    device = (
        torch.device("cuda", local)
        if torch.cuda.is_available()
        else torch.device("cpu")
    )
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if size > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        fit = PortableFit(a.fit_pack)
        prev = None
        if a.phase == "dynamics":
            w, prev = load_foundation(a.geometry, device, fit.bank, "geometry")
            require(w.seed == a.seed, "seed drift")
        else:
            w = Chain(a.seed, fit_view=True).to(device)
        wrap = Stage(w, fit, a.phase)
        params = [v for v in wrap.parameters() if v.requires_grad]
        opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=0.01)
        folder = a.out / "d293_gc0" / f"seed-{a.seed}" / a.phase
        meta = {
            "model": verify_model(),
            "code": code_id(),
            "seed": a.seed,
            "phase": a.phase,
            "world_size": size,
            "previous": prev,
            "per_device": a.batch_size,
            "steps": LENGTH[a.phase],
        }
        start = 0
        if a.resume:
            obj, _ = read(a.resume)
            require(
                obj["meta"] == meta
                and obj["kind"] == "d293_gc0"
                and 0 < obj["step"] < limit
                and a.resume.resolve() == max(folder.glob("step-*.pt")).resolve(),
                "wrong resume",
            )
            start = obj["step"]
            restore(w, obj["state"])
            opt.load_state_dict(obj["optimizer"])
        elif rank == 0:
            folder.mkdir(parents=True, exist_ok=False)
            publish(folder / "settings.json", meta)
        if size > 1:
            peers = [None] * size
            dist.all_gather_object(
                peers, (meta, limit, start, sha(a.resume) if a.resume else None)
            )
            require(all(t == peers[0] for t in peers), "rank metadata drift")
            wrap = nn.parallel.DistributedDataParallel(
                wrap,
                device_ids=[local] if device.type == "cuda" else None,
                find_unused_parameters=True,
                broadcast_buffers=False,
            )
        for i in range(start, limit):
            h, k = fit.draw(
                a.seed,
                i + (0 if a.phase == "geometry" else LENGTH["geometry"]),
                size * a.batch_size,
            )
            opt.zero_grad(set_to_none=True)
            losses = wrap(h, k[rank::size], device)
            total = sum(losses.values())
            if not total.isfinite():
                raise FloatingPointError("nonfinite loss")
            total.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            if i == 0 or (i + 1) % 20 == 0:
                values = torch.stack([v.detach() for v in losses.values()])
                if size > 1:
                    dist.all_reduce(values)
                    values /= size
                if rank == 0:
                    print(
                        json.dumps(
                            {
                                "step": i + 1,
                                "h": h,
                                **dict(zip(losses, values.tolist(), strict=True)),
                            }
                        ),
                        flush=True,
                    )
            if (i + 1) % 512 == 0 or i + 1 == limit:
                if rank == 0:
                    save(
                        folder / f"step-{i + 1:08d}.pt",
                        w,
                        opt,
                        meta,
                        i + 1,
                        fit.bank.tool,
                    )
                if size > 1:
                    dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    run()
