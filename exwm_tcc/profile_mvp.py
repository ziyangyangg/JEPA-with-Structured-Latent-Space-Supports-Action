"""Profile the cached LIBERO MVP training steps on one CUDA device.

Updates run on disposable models and optimizers. The only retained output is
the JSON report. By default the benchmark uses eager FP32 AdamW, as in MVP50.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from functools import partial, wraps
import json
import multiprocessing as mp
import os
import subprocess
from types import ModuleType
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from . import atomic_write_json, sha256_file
from . import train_fast as train
from .cache import cached_batch
from .dataset import LiberoDataset, records_to


PHASES = ("data_gather_h2d", "forward", "loss", "backward", "grad_clip", "optimizer",
          "zero_grad", "step_metrics")
HOTSPOTS = ("aten::item", "aten::_local_scalar_dense", "cudaStreamSynchronize",
            "Memcpy HtoD", "Memcpy DtoH")
UPDATE_RANGE = "profile_mvp_update"


class GeometryStep:
    def __init__(self, world, ds, device, visual):
        self.ds, self.device, self.visual = ds, device, visual
        self.terms = partial(train._geometry_terms, world, ds, device=device, visual=visual)

    @torch.no_grad()
    def gather(self, h, rows):
        ds, visual, device = self.ds, self.visual, self.device
        records = records_to(ds.records(h, rows), device)
        window = ds.bank.window(ds.windows["root_frame_idx"][rows], device)
        anchors = ds.get_window_frame_ids(rows)
        visual.anchors = anchors
        # Use the same lookup and FP32 cast as the two cached forwards. Wan's
        # validity mask still runs inside the original forward on both paths.
        features = (visual._feature(visual.dino, window.cameras.rgb),
                    visual._feature(visual.wan_rgb, window.cameras.rgb))
        return records, window, anchors, features

    def __call__(self, h, rows, batch=None):
        if batch is None:
            return self.terms(h, rows)
        records, window, anchors, features = batch

        def feature(table, rgb):
            if rgb.device != self.device or rgb.shape[:2] != anchors.shape:
                raise ValueError("prestaged visual anchor/time shape or device mismatch")
            return features[0 if table is self.visual.dino else 1]

        with (
            patch.object(self.ds, "records", lambda *_: records),
            patch.object(self.ds.bank, "window", lambda *_: window),
            patch.object(self.ds, "get_window_frame_ids", lambda *_: anchors),
            patch.object(self.visual, "_feature", feature),
        ):
            return self.terms(h, rows)


class CachedStep:
    def __init__(self, ds, device, bank, predictor, *, net=None, words=None, gather_batch=cached_batch):
        from exwm_core.model.predictor_v9 import Run
        from exwm_joint.foundation import dynamics
        from exwm_joint.loss import signed_targets

        self.ds, self.device, self.bank = ds, device, bank
        self.predictor, self.net, self.words = predictor, net, words
        self.gather_batch = gather_batch
        self.forward_module = predictor if net is None else net
        self.dynamics = dynamics
        self.targets = partial(signed_targets, run=Run.GC0)

    @torch.no_grad()
    def gather(self, h, rows):
        with train._fp32(self.device):
            root, past, records, future = self.gather_batch(
                self.bank, self.ds, h, rows, with_history=self.net is not None,
            )
        language = self.words.gather(self.ds, rows) if self.words is not None else None
        return root, past, records, future, language

    def __call__(self, h, rows, batch=None, *, mark=nullcontext):
        with mark("data_gather_h2d"):
            root, past, records, future, language = self.gather(h, rows) if batch is None else batch
        # The native loss functions call the model. The profiler marks that
        # nested call and subtracts it from the enclosing loss range.
        with mark("loss"):
            if self.net is None:
                with train._fp32(self.device):
                    return self.dynamics(self.predictor, root, records, self.targets(root, records), future)
            return train._joint_loss(self.net, root, past, records, future, language,
                                     self.net.arm_scale, self.device)


def _metrics(result, stage):
    loss, terms, norm = result
    # Keep the same scalar reads as train_fast before periodic output/validation.
    return loss.item(), norm.item(), (loss.item() if stage == "geometry" else train._numbers(terms))


def _snapshot(modules):
    snapshots = [{key: tensor.detach().cpu().clone() for key, tensor in mod.state_dict().items()}
                 for mod in modules]
    rng = train._rng_state()

    def restore():
        for mod, state in zip(modules, snapshots, strict=True):
            mod.load_state_dict(state)
        train._restore_rng({"rng": rng})

    return restore


def _benchmark(device, draws, step, batches=None):
    # Prime event objects before the timed window. Individual measurements are
    # read only after the final barrier. GPU event spans can include stream idle.
    events = [torch.cuda.Event(enable_timing=True) for _ in range(len(draws) + 1)]
    for event in events:
        event.record()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    metrics, host_ms = [], []
    start = perf_counter()
    events[0].record()
    for i, (h, rows) in enumerate(draws):
        begin = perf_counter()
        metrics.append(step(h, rows, None if batches is None else batches[i]))
        events[i + 1].record()
        host_ms.append((perf_counter() - begin) * 1000)
    torch.cuda.synchronize(device)
    wall_ms = (perf_counter() - start) * 1000
    stream_ms = [a.elapsed_time(b) for a, b in zip(events[:-1], events[1:], strict=True)]
    by_horizon = {}
    for h in (2, 8):
        indices = [i for i, (horizon, _) in enumerate(draws) if horizon == h]
        by_horizon[f"H{h}"] = {
            "steps": len(indices),
            "cuda_stream_ms_per_step": mean(stream_ms[i] for i in indices),
            "host_ms_per_step": mean(host_ms[i] for i in indices),
        }
    return {"ms_per_step": wall_ms / len(draws), "by_horizon": by_horizon,
            "peak_vram_mb": torch.cuda.max_memory_allocated(device) / 2**20,
            "peak_reserved_mb": torch.cuda.max_memory_reserved(device) / 2**20}, metrics


def _marked_update(step, h, rows, opt, params, device):
    # Preserve the original profiler's phase boundaries and finite checks.
    with record_function("zero_grad"):
        opt.zero_grad(set_to_none=True)
    terms = step(h, rows, mark=record_function)
    with record_function("loss"):
        loss = train._total(terms)
        if not torch.isfinite(loss).item():
            raise FloatingPointError("nonfinite training loss")
    with record_function("backward"):
        loss.backward()
    with record_function("grad_clip"), train._fp32(device):
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    with record_function("optimizer"), train._fp32(device):
        opt.step()
    return loss.detach(), terms, norm


def _union_us(events):
    end, duration = float("-inf"), 0.0
    for start, finish in sorted((row["ts"], row["ts"] + row["dur"]) for row in events):
        duration += max(0.0, finish - max(start, end))
        end = max(end, finish)
    return duration


def _trace_summary(trace, n, wall_s):
    events = [row for row in trace["traceEvents"] if row.get("ph") == "X"]
    updates = [row for row in events if row.get("name") == UPDATE_RANGE]
    if len(updates) != n:
        raise RuntimeError(f"expected {n} profiler update ranges, got {len(updates)}")
    start = min(row["ts"] for row in updates)
    host_end = max(row["ts"] + row["dur"] for row in updates)
    kernels = [row for row in events if row.get("cat") == "kernel" and row["ts"] >= start]
    if not kernels:
        raise RuntimeError("torch.profiler captured no CUDA kernels; check Kineto/CUPTI availability")
    summed_us = sum(row["dur"] for row in kernels)
    union_us = _union_us(kernels)

    def hotspot(name, row):
        label = row["name"]
        if name.startswith("Memcpy"):
            return row.get("cat") == "gpu_memcpy" and label.startswith(name)
        return label.startswith(name) and (label == name or name == "cudaStreamSynchronize")

    hotspots = {}
    for name in HOTSPOTS:
        # GPU copies can outlive the last CPU range. The only work after the
        # last host range is the final device barrier.
        matching = [row for row in events if row["ts"] >= start and hotspot(name, row)
                    and (name.startswith("Memcpy") or row["ts"] <= host_end)]
        ms = sum(row["dur"] for row in matching) / 1000
        hotspots[name] = {"calls": len(matching), "calls_per_step": len(matching) / n,
                          "total_ms": ms, "ms_per_step": ms / n}
    return {
        "gpu_active": {
            "kernel_sum_over_wall_pct": 100 * summed_us / (wall_s * 1e6),
            "kernel_union_over_wall_pct": 100 * union_us / (wall_s * 1e6),
            "kernel_sum_ms": summed_us / 1000,
            "kernel_union_ms": union_us / 1000,
            "kernel_times_can_overlap": True,
            "overlap_observed": summed_us - union_us > 1.0,
        },
        "cuda_kernel_launch_count": len(kernels),
        "cuda_kernel_launches_per_step": len(kernels) / n,
        "hotspots": hotspots,
    }


def _operator_summary(prof, n):
    averages = {event.key: event for event in prof.key_averages()}
    phases = {}
    for name in PHASES:
        event = averages[name]
        cpu_us, cuda_us = event.cpu_time_total, event.device_time_total
        if name == "loss":
            cpu_us -= averages["forward"].cpu_time_total
            cuda_us -= averages["forward"].device_time_total
        phases[name] = {"cpu_total_ms_per_step": cpu_us / (1000 * n),
                        "cuda_total_ms_per_step": cuda_us / (1000 * n)}

    def top(clock):
        candidates = [(getattr(event, clock), name, event) for name, event in averages.items()
                      if name not in PHASES and name != UPDATE_RANGE
                      and event.device_type == torch.autograd.DeviceType.CPU and getattr(event, clock) > 0]
        return [{"op": name, "calls": event.count,
                 "self_ms_per_step": us / (1000 * n)}
                for us, name, event in sorted(candidates, key=lambda row: (-row[0], row[1]))[:10]]

    return {"phases": phases, "top_cpu_ops": top("self_cpu_time_total"),
            "top_cuda_ops": top("self_device_time_total")}


def _profile(device, draws, step, opt, params, stage):
    module = step.forward_module
    forward = module.forward

    @wraps(forward)
    def marked_forward(*args, **kwargs):
        with record_function("forward"):
            return forward(*args, **kwargs)

    torch.cuda.synchronize(device)
    with (
        patch.object(module, "forward", marked_forward),
        profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                record_shapes=False, with_stack=False, profile_memory=False) as prof,
    ):
        start = perf_counter()
        for h, rows in draws:
            with record_function(UPDATE_RANGE):
                result = _marked_update(step, h, rows, opt, params, device)
                with record_function("step_metrics"):
                    _metrics(result, stage)
                del result
        torch.cuda.synchronize(device)
        wall_s = perf_counter() - start

    # The Kineto trace distinguishes GPU kernels, GPU copies and host runtime
    # calls. The ephemeral export avoids depending on private Kineto bindings.
    with TemporaryDirectory(prefix="profile-mvp-") as directory:
        path = Path(directory) / "trace.json"
        prof.export_chrome_trace(str(path))
        with path.open(encoding="utf-8") as stream:
            trace = _trace_summary(json.load(stream), len(draws), wall_s)
    return {"steps": len(draws), "wall_ms_per_step": wall_s * 1000 / len(draws), **trace,
            **_operator_summary(prof, len(draws))}


def _stage(a, ds, device, stage, warmup, draws, prof_draws, *, bank=None, dynamics=None, dynamics_sha=None):
    train._seed(a.seed)
    if stage == "geometry":
        world = train._world(ds, device, a.geometry, visual_cached=True)
        train._prepare_geometry(world)
        visual = train._visual_bank(a, ds, world, device)
        step = GeometryStep(world, ds, device, visual)
        modules = train._geometry_modules(world)
        target = world
    else:
        world = train._cached_predictor(ds, device, a.dynamics, dynamics)
        if stage == "dynamics":
            target = world.predictor.requires_grad_(True).train()
            step = CachedStep(ds, device, bank, world.predictor)
        else:
            from .eval_fast import _check_head

            words = train.TaskTable(ds, a.text_dir, device)
            blob = train._load(a.joint_m10)
            if blob["config"]["mode"] != "M10":
                raise ValueError("--joint-m10 must be an M10 joint checkpoint")
            _check_head(ds, blob, words, dynamics_sha, train._world_state(dynamics),
                        bank.manifest["roots_sha256"])
            target = train._make_joint(world, ds, device, "M10", words, a.seed,
                                       blob["config"].get("variant", "main"))
            train._install_head(target, blob)
            del blob
            step = CachedStep(ds, device, bank, world.predictor, net=target, words=words)
        modules = (target,)

    params = [p for p in target.parameters() if p.requires_grad]
    restore = _snapshot(modules)

    def prepare():
        restore()
        opt = train._adamw(params, fused=False)

        def update(h, rows, batch=None):
            return _metrics(train._update(lambda: step(h, rows, batch), opt, params, device), stage)

        for h, rows in warmup:
            update(h, rows)
        return update, opt

    normal_update, opt = prepare()
    normal, normal_metrics = _benchmark(device, draws, normal_update)
    del normal_update, opt
    begin = perf_counter()
    batches = [step.gather(h, rows) for h, rows in draws]
    torch.cuda.synchronize(device)
    prestage_seconds = perf_counter() - begin
    staged_update, opt = prepare()
    staged, staged_metrics = _benchmark(device, draws, staged_update, batches)
    del batches, staged_update, opt
    by_horizon = {}
    for h in ("H2", "H8"):
        left, right = normal["by_horizon"][h], staged["by_horizon"][h]
        by_horizon[h] = {"steps": left["steps"],
                         "normal_cuda_stream_ms_per_step": left["cuda_stream_ms_per_step"],
                         "prestaged_cuda_stream_ms_per_step": right["cuda_stream_ms_per_step"],
                         "normal_host_ms_per_step": left["host_ms_per_step"],
                         "prestaged_host_ms_per_step": right["host_ms_per_step"]}
    result = {
        "normal_ms_per_step": normal["ms_per_step"],
        "prestaged_ms_per_step": staged["ms_per_step"],
        "data_gather_h2d_upper_bound_ms": normal["ms_per_step"] - staged["ms_per_step"],
        "peak_vram_mb": max(normal["peak_vram_mb"], staged["peak_vram_mb"]),
        "normal_peak_vram_mb": normal["peak_vram_mb"],
        "prestaged_peak_vram_mb": staged["peak_vram_mb"],
        "normal_peak_reserved_mb": normal["peak_reserved_mb"],
        "prestaged_peak_reserved_mb": staged["peak_reserved_mb"],
        "prestage_seconds": prestage_seconds,
        "by_horizon": by_horizon,
        "ab_max_abs_loss_diff": max(abs(x[0] - y[0]) for x, y in zip(normal_metrics, staged_metrics, strict=True)),
        "ab_max_abs_grad_norm_diff": max(abs(x[1] - y[1]) for x, y in zip(normal_metrics, staged_metrics, strict=True)),
    }
    if stage != "geometry" and prof_draws:
        _, opt = prepare()
        result["profiler"] = _profile(device, prof_draws, step, opt, params, stage)
    return result


def _print_stage(stage, row):
    print(f"{stage}: normal {row['normal_ms_per_step']:.2f}, prestaged "
          f"{row['prestaged_ms_per_step']:.2f}, A-B {row['data_gather_h2d_upper_bound_ms']:+.2f} ms/step. "
          f"Peak {row['peak_vram_mb']:.0f} MiB, max |loss diff| {row['ab_max_abs_loss_diff']:.3g}.", flush=True)
    for h, part in row["by_horizon"].items():
        print(f"  {h} ({part['steps']} steps): CUDA stream normal/prestaged "
              f"{part['normal_cuda_stream_ms_per_step']:.2f}/{part['prestaged_cuda_stream_ms_per_step']:.2f}, "
              f"host {part['normal_host_ms_per_step']:.2f}/{part['prestaged_host_ms_per_step']:.2f} ms/step.", flush=True)
    prof = row.get("profiler")
    if prof is None:
        return
    active = prof["gpu_active"]
    print(f"  Profiler: {prof['cuda_kernel_launches_per_step']:.1f} kernels/step, "
          f"GPU active sum {active['kernel_sum_over_wall_pct']:.1f}%, "
          f"union {active['kernel_union_over_wall_pct']:.1f}% (kernel times can overlap).", flush=True)
    for name, phase in prof["phases"].items():
        print(f"    {name}: CPU {phase['cpu_total_ms_per_step']:.2f}, "
              f"CUDA {phase['cuda_total_ms_per_step']:.2f} ms/step.", flush=True)
    for name, hot in prof["hotspots"].items():
        print(f"    {name}: {hot['calls']} calls, {hot['total_ms']:.2f} ms total.", flush=True)
    for kind in ("cpu", "cuda"):
        top = ", ".join(f"{op['op']} ({op['self_ms_per_step']:.2f})" for op in prof[f"top_{kind}_ops"][:3])
        print(f"    Top {kind.upper()} self ms/step: {top}.", flush=True)


_OPT0_STAGES = ("dynamics", "joint_m10")
_PUBLISHED_MS = {"dynamics": 307.82, "joint_m10": 512.87}
_OPT0_BASELINE_REF = "9df31d1343067234ffc8ab81deff84087b481b59"


def _legacy_modules():
    """Read the pinned baseline from Git without a checkout or writes."""
    sources = {}
    for name in ("dataset", "cache"):
        source = subprocess.check_output(
            ["git", "show", f"{_OPT0_BASELINE_REF}:exwm_tcc/{name}.py"], stderr=subprocess.PIPE,
        )
        module = ModuleType(f"exwm_tcc._opt0_legacy_{name}")
        exec(compile(source, f"git:{name}.py", "exec"), module.__dict__)
        sources[name] = module
    return sources["dataset"], sources["cache"]


def _opt0_runtime(a, device, *, include_legacy=False):
    torch.cuda.set_device(0 if device.index is None else device.index)
    train._configure_precision("fp32")
    torch.set_num_threads(2)
    ds = LiberoDataset(a.dataset, split="train", lag=2)
    dynamics = train._load(a.dynamics)
    bank = train._root_bank(ds, device, a.root_cache, geometry=a.geometry, dynamics_blob=dynamics)
    bank.bind(ds, with_history=True)
    words = train.TaskTable(ds, a.text_dir, device)
    head = train._load(a.joint_m10)
    if head["config"]["mode"] != "M10":
        raise ValueError("--joint-m10 must be an M10 joint checkpoint")
    from .eval_fast import _check_head

    _check_head(ds, head, words, sha256_file(a.dynamics), train._world_state(dynamics),
                bank.manifest["roots_sha256"])
    draws = train._manifest(ds, None, a.seed, a.warmup + a.steps, a.batch_size)
    picks = [train._draw(draws, i) for i in range(len(draws["draws"]))]
    legacy_gather = None
    if include_legacy:
        old_dataset, old_cache = _legacy_modules()
        old_bank = old_cache.CachedRootBank(a.root_cache, device)
        old_ds = object.__new__(old_dataset.LiberoDataset)
        old_ds.__dict__.update(ds.__dict__)

        def legacy_gather(_bank, _ds, h, rows, *, with_history):
            return old_cache.cached_batch(old_bank, old_ds, h, rows, with_history=with_history)

    return ds, dynamics, bank, words, head, picks[:a.warmup], picks[:a.steps], legacy_gather


def _opt0_stage(a, device, runtime, stage):
    ds, dynamics, bank, words, head, *_ = runtime
    train._seed(a.seed)
    world = train._cached_predictor(ds, device, a.dynamics, dynamics)
    net = None
    if stage == "dynamics":
        target = world.predictor.train().requires_grad_(True)
    else:
        net = target = train._make_joint(
            world, ds, device, "M10", words, a.seed, head["config"].get("variant", "main"),
        )
        train._install_head(net, head)
    return world, net, target


def _opt0_pass(a, device, runtime, stage, *, legacy=False, compiled=False, wait=None):
    ds, _, bank, words, _, warmup, draws, legacy_gather = runtime
    world, net, target = _opt0_stage(a, device, runtime, stage)
    state_keys = tuple(target.state_dict())
    step = CachedStep(ds, device, bank, world.predictor, net=net, words=words if net else None,
                      gather_batch=legacy_gather if legacy else cached_batch)
    params = [p for p in target.parameters() if p.requires_grad]
    opt = train._adamw(params, fused=False)
    restore = _snapshot((target,))
    compile_context = train._compile_submodules(world.predictor, net) if compiled else nullcontext(())

    def advance(h, rows):
        if not legacy:
            return train._update(lambda: step(h, rows), opt, params, device)
        opt.zero_grad(set_to_none=True)
        terms = step(h, rows)
        loss = train._total(terms)
        if not torch.isfinite(loss).item():
            raise FloatingPointError("nonfinite training loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        _metrics((loss, terms, norm), stage)
        return loss.detach(), terms, norm

    with compile_context as modules:
        torch.cuda.synchronize(device)
        start = perf_counter()
        for h, rows in warmup:
            advance(h, rows)
        torch.cuda.synchronize(device)
        warmup_s = perf_counter() - start
        restore()
        opt = train._adamw(params, fused=False)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        if wait is not None:
            wait()

        def timed():
            losses = []
            for i, (h, rows) in enumerate(draws):
                loss, terms, norm = advance(h, rows)
                if not legacy and i in (0, len(draws) - 1):
                    torch.stack([loss, norm.detach(), *(v.detach() for v in terms.values())]).tolist()
                if i < 6:
                    losses.append(loss)
            torch.cuda.synchronize(device)
            return losses

        start = perf_counter()
        losses = timed()
        finish = perf_counter()
        peak = torch.cuda.max_memory_allocated(device) / 2**20
        saved = train._canonical_state(target.state_dict())
        canonical = tuple(saved) == state_keys and not any("_orig_mod" in k.split(".") for k in saved)
        if compiled:
            # The actual serialized state must load strictly into an eager copy.
            from io import BytesIO

            with BytesIO() as stream:
                torch.save(saved, stream)
                stream.seek(0)
                eager = _opt0_stage(a, device, runtime, stage)[2]
                eager.load_state_dict(torch.load(stream, map_location=device, weights_only=True), strict=True)
        return {"ms_per_step": (finish - start) * 1000 / len(draws),
                "start": start, "finish": finish, "warmup_seconds": warmup_s,
                "peak_vram_mb": peak,
                "first_six_losses": torch.stack(losses).tolist(), "state_dict_keys_ok": canonical,
                "compiled_modules": modules}


def _opt0_worker(a, device, pipe):
    try:
        runtime = _opt0_runtime(a, device)
        for stage in _OPT0_STAGES:
            def ready():
                pipe.send(("ready", stage))
                if pipe.recv() != "go":
                    raise RuntimeError("benchmark worker start signal mismatch")

            pipe.send(("result", _opt0_pass(a, device, runtime, stage, wait=ready)))
    except BaseException as exc:
        pipe.send(("error", f"{type(exc).__name__}: {exc}"))
        raise
    finally:
        pipe.close()


def _receive(pipe, process, kind):
    if not pipe.poll(60):
        raise TimeoutError(f"timed out waiting for benchmark worker {kind}; exitcode={process.exitcode}")
    actual, value = pipe.recv()
    if actual != kind:
        raise RuntimeError(f"expected worker {kind}; got {actual}: {value}")
    return value


def _run_opt0(a, device, out, started):
    runtime = _opt0_runtime(a, device, include_legacy=True)
    report = {
        "device": torch.cuda.get_device_name(device), "batch_size": a.batch_size, "seed": a.seed,
        "steps": a.steps, "warmup": a.warmup, "baseline_ref": _OPT0_BASELINE_REF,
        "loss_atol": a.opt0_loss_atol, "throughput_threshold": 1.2, "stages": {},
        "timing": "FP32 eager AdamW, 2 CPU threads per process. Each timed pass starts from the checkpoint "
                  "with fresh optimizer slots. Compile warmup and process startup are excluded.",
    }
    for stage in _OPT0_STAGES:
        baseline = _opt0_pass(a, device, runtime, stage, legacy=True)
        eager = _opt0_pass(a, device, runtime, stage)
        row = report["stages"][stage] = {
            "published_baseline_ms_per_step": _PUBLISHED_MS[stage], "legacy": baseline, "eager": eager,
        }
        print(f"{stage} legacy: {baseline['ms_per_step']:.2f} ms/step "
              f"(published {_PUBLISHED_MS[stage]:.2f} ms/step)", flush=True)
        for name in ("eager", "compiled"):
            try:
                measurement = eager if name == "eager" else _opt0_pass(a, device, runtime, stage, compiled=True)
            except Exception as exc:
                row[name] = {"error": f"{type(exc).__name__}: {exc}", "loss_ok": False,
                             "state_dict_keys_ok": False}
                print(f"{stage} {name} failed: {row[name]['error']}", flush=True)
                continue
            measurement["max_abs_loss_diff"] = max(
                abs(x - y) for x, y in zip(baseline["first_six_losses"], measurement["first_six_losses"], strict=True)
            )
            measurement["loss_ok"] = measurement["max_abs_loss_diff"] <= a.opt0_loss_atol
            measurement["speedup_vs_legacy"] = baseline["ms_per_step"] / measurement["ms_per_step"]
            row[name] = measurement
            print(f"{stage} {name}: {measurement['ms_per_step']:.2f} ms/step, "
                  f"max |loss diff|={measurement['max_abs_loss_diff']:.3g}, "
                  f"warmup {measurement['warmup_seconds']:.1f}s", flush=True)

    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    worker = ctx.Process(target=_opt0_worker, args=(a, device, child))
    with patch.dict(os.environ, {"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}):
        worker.start()
    child.close()
    try:
        for stage in _OPT0_STAGES:
            row = report["stages"][stage]
            def ready():
                if _receive(parent, worker, "ready") != stage:
                    raise RuntimeError("benchmark worker stage mismatch")
                parent.send("go")

            local = _opt0_pass(a, device, runtime, stage, wait=ready)
            remote = _receive(parent, worker, "result")
            duration = max(local["finish"], remote["finish"]) - min(local["start"], remote["start"])
            speedup = 2 * a.steps / duration / (1000 / row["eager"]["ms_per_step"])
            row["same_gpu_2proc"] = {"throughput_multiplier": speedup, "passes_1_2x": speedup >= 1.2,
                                     "aggregate_steps_per_second": 2 * a.steps / duration}
            print(f"{stage} same GPU, 2 processes: {speedup:.2f}x aggregate throughput", flush=True)
        worker.join(10)
        if worker.exitcode != 0:
            raise RuntimeError(f"benchmark worker exitcode={worker.exitcode}")
    finally:
        parent.close()
        if worker.is_alive():
            worker.terminate()
            worker.join()
    for row in report["stages"].values():
        for name in ("legacy", "eager", "compiled"):
            row[name].pop("start", None)
            row[name].pop("finish", None)
    report["elapsed_seconds"] = perf_counter() - started
    report["equivalence_pass"] = all(
        row[name]["loss_ok"] and row[name]["state_dict_keys_ok"]
        for row in report["stages"].values() for name in ("eager", "compiled")
    )
    atomic_write_json(out, report)
    print(f"Wrote {out} in {report['elapsed_seconds']:.1f}s.", flush=True)
    if not report["equivalence_pass"]:
        raise SystemExit(1)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "root-cache", "geometry", "dynamics", "joint-m10", "text-dir", "out"):
        p.add_argument(f"--{name}", required=True, type=Path)
    p.add_argument("--visual-cache", type=Path, help="required for geometry profiling")
    p.add_argument("--benchmark-opt0", action="store_true", help="compare eager, compiled and two same-GPU workers")
    p.add_argument("--opt0-loss-atol", type=float, default=1e-5)
    p.add_argument("--steps", type=int, help="timed steps (default: 24 for profiling, 8 for Opt-0)")
    p.add_argument("--warmup", type=int, default=4)
    p.add_argument("--prof-steps", type=int, default=12, help="0 skips the Kineto passes")
    p.add_argument("--seed", type=int, default=71)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", default="cuda:0", help="one CUDA device, e.g. cuda:0")
    return p


def main():
    p = parser()
    a = p.parse_args()
    if a.steps is None:
        a.steps = 8 if a.benchmark_opt0 else 24
    if min(a.warmup, a.prof_steps, a.seed) < 0 or a.steps < 4 or a.batch_size < 1:
        p.error("require --steps >= 4, positive --batch-size and nonnegative warmup, prof steps and seed")
    if a.benchmark_opt0 and (a.steps < 6 or a.warmup < 4 or not 0 <= a.opt0_loss_atol < float("inf")):
        p.error("Opt-0 needs at least 6 timed steps, 4 warmup steps and a finite nonnegative tolerance")
    if not a.benchmark_opt0 and a.visual_cache is None:
        p.error("--visual-cache is required for geometry profiling")
    device = torch.device(a.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        p.error("one visible CUDA device is required")
    out = a.out.resolve()
    if out.suffix.lower() != ".json" or a.out.exists() or a.out.is_symlink():
        p.error("--out must be a new .json file")
    if any(folder is not None and folder.resolve() in out.parents
           for folder in (a.dataset, a.visual_cache, a.root_cache, a.text_dir)):
        p.error("--out must be outside input data, cache and text directories")
    torch.cuda.set_device(0 if device.index is None else device.index)
    device = torch.device("cuda", torch.cuda.current_device())
    train._configure_precision("fp32")
    started = perf_counter()
    if a.benchmark_opt0:
        _run_opt0(a, device, out, started)
        return
    ds = LiberoDataset(a.dataset, split="train", lag=2)
    manifest = train._manifest(ds, None, a.seed, a.warmup + max(a.steps, a.prof_steps), a.batch_size)
    picks = [train._draw(manifest, i) for i in range(len(manifest["draws"]))]
    warmup = picks[:a.warmup]
    draws = picks[a.warmup:a.warmup + a.steps]
    prof_draws = picks[a.warmup:a.warmup + a.prof_steps]
    counts = {f"H{h}": sum(horizon == h for horizon, _ in prof_draws) for h in (2, 8)}
    report = {
        "device": torch.cuda.get_device_name(device), "torch": torch.__version__,
        "cuda": torch.version.cuda, "precision": "fp32", "optimizer": "eager AdamW (fresh slots)",
        "steps": a.steps, "warmup": a.warmup, "prof_steps": a.prof_steps,
        "profile_horizon_steps": counts, "batch_size": a.batch_size, "seed": a.seed,
        "manifest_sha256": train._json_digest(manifest), "batch_manifest": manifest,
        "dataset_sha256": sha256_file(ds.folder / "manifest.json"),
        "timing_notes": {
            "ab": "Same weights, RNG, fresh optimizer and warmup rows in A and B. Includes step scalar reads. "
                  "Excludes preload, checkpoint I/O, validation and output. A-B estimates the removable batch "
                  "construction, gather and transfer cost with full residency. Noise can give negative values.",
            "per_horizon": "CUDA event spans on the training stream can include CPU-induced idle. Host timings "
                           "include native waits but may omit queued GPU work. Whole-pass wall times use end barriers.",
            "phase_times": "CPU totals include children. CUDA totals sum attributed GPU work. Loss excludes its "
                           "nested forward. Kernel sums and hotspot ranges may overlap. Top ops use self time.",
            "memory": "Peak allocator MiB during timed steps. Prestaged inputs count toward the B peak.",
        },
        "stages": {},
    }
    row = _stage(a, ds, device, "geometry", warmup, draws, prof_draws)
    report["stages"]["geometry"] = row
    _print_stage("geometry", row)
    # Drop inactive stage allocator blocks before resetting the next peak.
    torch.cuda.empty_cache()
    dynamics = train._load(a.dynamics)
    bank = train._root_bank(ds, device, a.root_cache, geometry=a.geometry, dynamics_blob=dynamics)
    dynamics_sha = sha256_file(a.dynamics)
    report["checkpoints"] = {"geometry_sha256": bank.manifest["geometry_ckpt_sha256"],
                             "dynamics_sha256": dynamics_sha,
                             "joint_m10_sha256": sha256_file(a.joint_m10),
                             "roots_sha256": bank.manifest["roots_sha256"]}
    for stage in ("dynamics", "joint_m10"):
        row = _stage(a, ds, device, stage, warmup, draws, prof_draws,
                     bank=bank, dynamics=dynamics, dynamics_sha=dynamics_sha)
        report["stages"][stage] = row
        _print_stage(stage, row)
        torch.cuda.empty_cache()
    report["elapsed_seconds"] = perf_counter() - started
    json.dumps(report, allow_nan=False)
    atomic_write_json(out, report)
    print(f"Wrote {out} in {report['elapsed_seconds']:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
