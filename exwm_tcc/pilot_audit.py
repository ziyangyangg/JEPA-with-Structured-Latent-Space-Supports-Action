"""Measure Gate 0 on a fixed LIBERO batch before launching a full training run."""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

from . import atomic_write_json
from .cache import verify_root_cache_equivalence
from .dataset import LiberoDataset
from .train_fast import (
    CompileTrial, TaskTable, _adamw, _batch, _cached_predictor, _configure_precision,
    _draw, _dynamics_terms, _geometry_terms, _gpu_list, _joint_loss, _joint_terms, _load,
    _make_joint, _manifest, _neural_amp, _prepare_dynamics, _prepare_geometry,
    _root_bank, _seed, _update, _visual_bank, _world,
)

BATCH_SIZE = 16
TIERS = (
    ("fp32", "fp32", False, False),
    ("tf32", "tf32", False, False),
    ("bf16_whitelist", "bf16", False, False),
    ("bf16_whitelist_fused_adamw", "bf16", True, False),
    ("bf16_whitelist_compile", "bf16", True, True),
)


def _cuda():
    if not torch.cuda.is_available():
        raise RuntimeError("Gate 0 timing requires a CUDA GPU")
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    return device


def _parameters(module):
    return [p for p in module.parameters() if p.requires_grad]


def _snapshot(params):
    return [p.detach().cpu().clone() for p in params]


@torch.no_grad()
def _reset(params, snapshot):
    for p, saved in zip(params, snapshot, strict=True):
        p.copy_(saved)
        p.grad = None


def _bench(call, params, initial, device, *, seed, fused=False, compiler=None, warmup=5, timed=10):
    """Run full optimizer updates, including data/cache access, on one fixed batch."""
    _reset(params, initial)
    _seed(seed)
    opt = _adamw(params, fused)
    samples, elapsed = [], []
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    for i in range(warmup + timed):
        if i == warmup:
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        loss, _, norm = _update(call, opt, params, device, compiler)
        torch.cuda.synchronize(device)
        if i >= warmup:
            elapsed.append((time.perf_counter() - start) * 1000)
        samples.append({"loss": loss.item(), "grad_norm": norm.item()})
    return {
        "ms_per_step": float(np.mean(elapsed)),
        "peak_vram_mb": torch.cuda.max_memory_allocated(device) / 2**20,
        "warmup_steps": warmup,
        "timed_steps": timed,
        "first_loss": samples[0]["loss"],
        "first_grad_norm": samples[0]["grad_norm"],
        "timed_losses": [row["loss"] for row in samples[warmup:]],
        "timed_grad_norms": [row["grad_norm"] for row in samples[warmup:]],
    }


def _speed(online, cached):
    a, b = online["ms_per_step"], cached["ms_per_step"]
    return {
        "online_ms_per_step": a,
        "cached_ms_per_step": b,
        "speedup": a / b,
        "online_first_loss": online["first_loss"],
        "cached_first_loss": cached["first_loss"],
        "loss_abs_diff": abs(online["first_loss"] - cached["first_loss"]),
    }


def _audit_geometry(a, ds, device, rows):
    _configure_precision("fp32")
    world = _world(ds, device, seed=a.seed)
    _prepare_geometry(world)
    visual = _visual_bank(a, ds, world, device)
    params = _parameters(world)
    initial = _snapshot(params)

    def step(cache=None, *, latent=False):
        return _geometry_terms(world, ds, 8, rows, device, cache, latent=latent)

    with torch.no_grad():
        _, online_latent = step(latent=True)
        _, cached_latent = step(visual, latent=True)
        err = (online_latent - cached_latent).abs().max().item()
    online = _bench(step, params, initial, device, seed=a.seed, warmup=2, timed=5)
    cached = _bench(lambda: step(visual), params, initial, device, seed=a.seed, warmup=2, timed=5)
    equiv = {**_speed(online, cached), "max_latent_abs_err": err, "max_abs": err,
             "n_samples": len(rows), "within_tolerance": err <= a.visual_atol}
    tiers = {}
    amp = (world.encoder.visual.local, world.encoder.visual.fusion)
    for name, precision, fused, compile_ in TIERS:
        _configure_precision(precision)
        with _neural_amp(device, precision, amp):
            trial = CompileTrial(world.encoder.visual.fusion, compile_, lambda event: print(
                json.dumps(event), file=sys.stderr, flush=True))
            try:
                result = _bench(lambda: step(visual), params, initial, device,
                                seed=a.seed, fused=fused, compiler=trial)
                if compile_ and trial.status == "fallback_eager":
                    # A failed compile must not contaminate warmup, timings or the
                    # measured optimizer trajectory of the eager fallback.
                    result = _bench(lambda: step(visual), params, initial, device, seed=a.seed, fused=fused)
                result["status"] = trial.status if compile_ else "ok"
                result["fused_adamw"] = fused
                if trial.reason:
                    result["reason"] = trial.reason
            finally:
                trial.close()
        base = tiers.get("fp32", result)
        result["loss_diff"] = abs(result["first_loss"] - base["first_loss"])
        result["grad_norm_diff"] = abs(result["first_grad_norm"] - base["first_grad_norm"])
        result["timed_loss_max_abs_diff"] = max(
            abs(x - y) for x, y in zip(result["timed_losses"], base["timed_losses"], strict=True)
        )
        result["timed_grad_norm_max_abs_diff"] = max(
            abs(x - y) for x, y in zip(result["timed_grad_norms"], base["timed_grad_norms"], strict=True)
        )
        tiers[name] = result
    from exwm_joint.model import Config, Joint

    joint = Joint(world.predictor, Config("M10", text_width=512))
    bn = [f"{owner}.{name}" for owner, module in (("Chain", world), ("Joint", joint))
          for name, layer in module.named_modules()
          if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm)]
    return bn, equiv, tiers


def _audit_root_stages(a, ds, words, device, rows):
    _configure_precision("fp32")
    # The prepared geometry fixes observation representation; dynamics, if
    # supplied, supplies real trained physics for both timing arms.
    world = _world(ds, device, a.dynamics or a.geometry, seed=a.seed)
    dyn_blob = _load(a.dynamics) if a.dynamics else None
    bank = _root_bank(ds, device, a.root_cache, geometry=a.geometry, dynamics_blob=dyn_blob)
    eq = None
    if bank is not None:
        geometry_world = _world(ds, device, a.geometry) if a.dynamics else world
        eq = verify_root_cache_equivalence(
            a.dataset, a.geometry, a.root_cache, device=device,
            dataset=ds, world=geometry_world, bank=bank, rows=rows,
        )
        eq["within_tolerance"] = eq["max_abs"] <= a.root_atol
        del geometry_world, dyn_blob
        torch.cuda.empty_cache()

    def compare(params, call):
        initial = _snapshot(params)
        online = _bench(lambda: call(None), params, initial, device, seed=a.seed, warmup=2, timed=5)
        results = {"online_ms_per_step": online["ms_per_step"]}
        if bank is not None:
            cached = _bench(lambda: call(bank), params, initial, device, seed=a.seed, warmup=2, timed=5)
            results = _speed(online, cached)
        _reset(params, initial)
        return results

    _prepare_dynamics(world)
    dynamics = compare(_parameters(world.predictor), lambda cache: _dynamics_terms(
        world, ds, 8, rows, device, cache))
    world.eval().requires_grad_(False)
    joint = _make_joint(world, ds, device, "M10", words, a.seed)
    policy = compare(_parameters(joint), lambda cache: _joint_terms(
        world, joint, words, ds, 8, rows, device, cache))
    return eq, dynamics, policy


def _ddp_fit(a, ds, device, manifest):
    """Use one shared global manifest; an uneven shard contributes by root count."""
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel

    size = int(os.environ.get("WORLD_SIZE", "1")) if a.ddp_worker else 1
    rank = int(os.environ.get("RANK", "0")) if a.ddp_worker else 0
    _configure_precision("fp32")
    _seed(a.seed)
    predecessor = a.dynamics or a.geometry
    blob = _load(predecessor) if predecessor else None
    bank = _root_bank(ds, device, a.root_cache, geometry=a.geometry,
                      dynamics_blob=blob if a.dynamics else None)
    world = (_cached_predictor(ds, device, predecessor, blob) if bank is not None
             else _world(ds, device, seed=a.seed, blob=blob))
    words = TaskTable(ds, a.text_dir, device)
    net = _make_joint(world, ds, device, "M10", words, a.seed)

    class Objective(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.net = model

        def forward(self, root, past, records, future, lang):
            # Return loss as a Tensor through DDP; only this graph is traversed
            # for used parameters and backward, not the other proposal outputs.
            return _joint_loss(self.net, root, past, records, future,
                               lang, self.net.arm_scale, device)["loss"]

    objective = Objective(net)
    runner = DistributedDataParallel(objective, device_ids=[device.index],
                                     broadcast_buffers=False, find_unused_parameters=True) if size > 1 else objective
    params = _parameters(net)
    opt = _adamw(params, False)
    losses = []
    for i in range(5):
        h, global_rows = _draw(manifest, i)
        rows = global_rows[rank::size]
        root, past, records, future = _batch(world, bank, ds, h, rows, device, with_history=True)
        lang = words.gather(ds, rows)
        weight = size * len(rows) / len(global_rows)

        def call():
            return {"loss": runner(root, past, records, future, lang) * weight}

        value, _, _ = _update(call, opt, params, device)
        if size > 1:
            dist.all_reduce(value)
            value /= size
        losses.append(value.item())
    if rank == 0:
        return {"losses": losses, "parameters": {
            name: p.detach().cpu() for name, p in net.named_parameters() if p.requires_grad
        }}
    return None


def _ddp_worker(a):
    import torch.distributed as dist

    device = _cuda()
    dist.init_process_group(backend="nccl")
    try:
        ds = LiberoDataset(a.dataset, split="train", verify_sha=False)
        manifest = _manifest(ds, a.batch_manifest, a.seed, 5, BATCH_SIZE)
        result = _ddp_fit(a, ds, device, manifest)
        if result is not None:
            torch.save(result, a.out)
    finally:
        dist.destroy_process_group()


def _audit_ddp(a, ds, device, gpus):
    if len(gpus) > BATCH_SIZE:
        raise ValueError("DDP cannot have more ranks than the global batch of 16")
    with tempfile.TemporaryDirectory(prefix="exwm-gate0-") as tmp:
        manifest_path = a.batch_manifest or str(Path(tmp) / "batches.json")
        manifest = _manifest(ds, manifest_path, a.seed, 5, BATCH_SIZE)
        single = _ddp_fit(a, ds, device, manifest)
        gc.collect()
        torch.cuda.empty_cache()
        artifact = Path(tmp) / "ddp.pt"
        cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone",
               "--nproc_per_node", str(len(gpus)), "--module", "exwm_tcc.pilot_audit",
               "--ddp-worker", "--dataset", a.dataset, "--out", str(artifact),
               "--batch-manifest", manifest_path, "--seed", str(a.seed), "--text-dir", a.text_dir]
        for flag in ("root_cache", "geometry", "dynamics"):
            value = getattr(a, flag)
            if value:
                cmd.extend(("--" + flag.replace("_", "-"), value))
        subprocess.run(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(gpus)}, check=True)
        parallel = torch.load(artifact, map_location="cpu", weights_only=True)

    keys = single["parameters"].keys()
    if keys != parallel["parameters"].keys():
        raise ValueError("DDP final parameter sets do not match")
    param_err = max((single["parameters"][k] - parallel["parameters"][k]).abs().max().item()
                    for k in keys)
    loss1 = abs(single["losses"][0] - parallel["losses"][0])
    loss5 = abs(single["losses"][4] - parallel["losses"][4])
    return {
        "gpus": gpus, "global_batch": BATCH_SIZE, "steps": 5,
        "per_rank_batches": [len(range(i, BATCH_SIZE, len(gpus))) for i in range(len(gpus))],
        "single_losses": single["losses"], "ddp_losses": parallel["losses"],
        "step1_loss_abs_diff": loss1, "step5_loss_abs_diff": loss5,
        "max_abs_diff": param_err, "atol": a.ddp_atol,
        "within_tolerance": max(loss1, loss5, param_err) <= a.ddp_atol,
    }


def _predictions(geometry, dynamics, joint):
    def duration(steps):
        ms = {key: steps[key] * latency[key] for key in steps}
        total = sum(ms.values())
        return {"steps": steps, "stage_minutes": {k: v / 60000 for k, v in ms.items()},
                "minutes": total / 60000, "hours": total / 3600000}

    latency = {"geometry": geometry["cached_ms_per_step"]}
    latency.update({key: row.get("cached_ms_per_step", row["online_ms_per_step"])
                    for key, row in (("dynamics", dynamics), ("joint", joint))})
    return {
        "basis": "FP32 batch=16; H8 per step; serial total; M10 proxy for all four heads",
        "ms_per_step": latency,
        "mvp": duration({"geometry": 512, "dynamics": 2048, "joint": 4 * 2048}),
        "official": duration({"geometry": 4096, "dynamics": 20480, "joint": 4 * 24576}),
    }


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True)
    p.add_argument("--visual-cache")
    p.add_argument("--root-cache")
    p.add_argument("--geometry")
    p.add_argument("--dynamics", help="optional trained physics checkpoint for joint timing and DDP")
    p.add_argument("--text-dir", help="default: EXWM_TEXT or the text directory beside EXWM_TRANSFER")
    p.add_argument("--out", required=True)
    p.add_argument("--gpus", help="first GPU runs the single GPU audit; defaults to the first DDP GPU or 0")
    p.add_argument("--ddp-gpus", help="comma-separated GPU IDs for the optional torchrun check")
    p.add_argument("--batch-manifest", help="shared five-step global batch manifest for the DDP audit")
    p.add_argument("--samples", type=int, choices=(16,), default=16)
    p.add_argument("--seed", type=int, default=71)
    p.add_argument("--visual-atol", type=float, default=1e-2)
    p.add_argument("--root-atol", type=float, default=1e-2)
    p.add_argument("--ddp-atol", type=float, default=1e-4)
    p.add_argument("--ddp-worker", action="store_true", help=argparse.SUPPRESS)
    return p


def main():
    p = parser()
    a = p.parse_args()
    if a.root_cache and not a.geometry:
        p.error("--root-cache requires --geometry for equivalence and provenance")
    a.text_dir = a.text_dir or os.environ.get("EXWM_TEXT") or str(
        Path(os.environ.get("EXWM_TRANSFER", "data/base/transfer")).parent / "text"
    )
    if a.ddp_worker:
        _ddp_worker(a)
        return
    if not a.visual_cache:
        p.error("--visual-cache is required")
    if not Path(a.text_dir).is_dir():
        p.error(f"text encoder directory not found: {a.text_dir}; supply --text-dir")
    ddp_gpus = _gpu_list(a.ddp_gpus) if a.ddp_gpus else []
    if a.ddp_gpus and len(ddp_gpus) < 2:
        p.error("--ddp-gpus requires at least two GPUs")
    gpus = _gpu_list(a.gpus) if a.gpus else ddp_gpus or ["0"]
    os.environ["CUDA_VISIBLE_DEVICES"] = gpus[0]
    device = _cuda()
    ds = LiberoDataset(a.dataset, split="train", lag=2)
    _, rows = ds.draw(a.seed, 0, BATCH_SIZE)
    print("Gate 0: visual cache and precision tiers", file=sys.stderr, flush=True)
    bn, visual, tiers = _audit_geometry(a, ds, device, rows)
    gc.collect()
    torch.cuda.empty_cache()
    words = TaskTable(ds, a.text_dir, device)
    print("Gate 0: dynamics and joint timing", file=sys.stderr, flush=True)
    root, dynamics, joint = _audit_root_stages(a, ds, words, device, rows)
    report = {
        "device": torch.cuda.get_device_name(device),
        "batch_size": BATCH_SIZE,
        "fixed_batch": {"seed": a.seed, "horizon": 8, "rows": rows.tolist()},
        "batchnorm_modules": bn,
        "batchnorm_absent": not bn,
        "visual_cache_equivalence": visual,
        "precision_tiers": tiers,
        "dynamics_timing": dynamics,
        "joint_M10_timing": joint,
        "time_prediction": _predictions(visual, dynamics, joint),
    }
    if root is not None:
        report["root_cache_equivalence"] = root
    if ddp_gpus:
        del words
        gc.collect()
        torch.cuda.empty_cache()
        print("Gate 0: single GPU and DDP continuation", file=sys.stderr, flush=True)
        report["ddp_check"] = _audit_ddp(a, ds, device, ddp_gpus)
    report["passed"] = bool(not bn and visual["within_tolerance"]
                            and (root is None or root["within_tolerance"])
                            and report.get("ddp_check", {}).get("within_tolerance", True))
    rendered = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    atomic_write_json(a.out, report)
    print(rendered)
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
