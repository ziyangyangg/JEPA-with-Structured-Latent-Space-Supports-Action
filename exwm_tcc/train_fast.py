"""Train EX-WM LIBERO geometry, dynamics and the four paired action heads."""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import asdict, replace
from functools import partial, wraps
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from . import atomic_write_json, sha256_file
from .cache import CachedRootBank, CachedVisualContext, cached_batch, check_cache_dataset, chunked_wan
from .dataset import LiberoDataset

MODES = ("M00", "M10", "M01", "M11")


def _seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def _atomic_bytes(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            tmp.unlink(missing_ok=True)
            raise
    return tmp


def _atomic_save(path, payload):
    path = Path(path)
    tmp = _atomic_bytes(path, lambda stream: torch.save(payload, stream))
    side = path.with_suffix(path.suffix + ".sha256")
    side_tmp = None
    try:
        digest = sha256_file(tmp)
        side_tmp = _atomic_bytes(side, lambda stream: stream.write(f"{digest}\n".encode()))
        os.replace(tmp, path)
        os.replace(side_tmp, side)
    finally:
        tmp.unlink(missing_ok=True)
        if side_tmp is not None:
            side_tmp.unlink(missing_ok=True)
    return digest


def _load(path, device="cpu", *, require_sha=False):
    path = Path(path)
    side = path.with_suffix(path.suffix + ".sha256")
    if side.is_file():
        words = side.read_text(encoding="ascii").split()
        if not words or words[0] != sha256_file(path):
            raise ValueError(f"checkpoint sidecar mismatch: {path}")
    elif require_sha:
        raise ValueError(f"missing checkpoint sidecar: {side}")
    return torch.load(path, map_location=device, weights_only=False)


def _rng_state():
    out = {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate()}
    if torch.cuda.is_available():
        out["cuda"] = torch.cuda.get_rng_state()
    return out


def _restore_rng(blob):
    rng = blob["rng"]
    torch.set_rng_state(rng["torch"].cpu())
    np.random.set_state(rng["numpy"])
    random.setstate(rng["python"])
    if torch.cuda.is_available() and "cuda" in rng:
        value = rng["cuda"]
        if isinstance(value, (list, tuple)):  # older checkpoints saved all devices
            value = value[min(torch.cuda.current_device(), len(value) - 1)]
        torch.cuda.set_rng_state(value.cpu())


def _json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _manifest(ds, path, seed, steps, batch):
    if path and Path(path).exists():
        manifest = ds.load_batch_manifest(path)
        if (manifest["split"], manifest["global_batch"], manifest["seed"]) != (ds.split, batch, seed):
            raise ValueError("batch manifest split, batch size or seed mismatch")
        if len(manifest["draws"]) < steps:
            raise ValueError("batch manifest is shorter than --steps")
    else:
        manifest = ds.build_batch_manifest(seed, steps, batch)
        if path:
            ds.save_batch_manifest(path, manifest)
    for i, draw in enumerate(manifest["draws"][:steps]):
        rows = np.asarray(draw["rows"], dtype=np.int64)
        h = draw["horizon"]
        if (draw["step"] != i or h not in ds.pools or rows.shape != (batch,)
                or (rows < 0).any() or (rows >= len(ds.windows["split"])).any()
                or not (ds._pool_index[rows] == h).all()
                or len(set(ds.windows["parent_id"][rows])) != batch):
            raise ValueError(f"invalid batch manifest draw at step {i + 1}")
    return manifest


def _draw(manifest, index):
    pick = manifest["draws"][index]
    return pick["horizon"], np.asarray(pick["rows"], dtype=np.int64)


def _check_world_blob(ds, blob):
    dataset_sha = blob.get("dataset_sha256") or blob.get("meta", {}).get("dataset_sha256")
    if dataset_sha and dataset_sha != sha256_file(ds.folder / "manifest.json"):
        raise ValueError("world checkpoint belongs to a different LIBERO dataset")
    center = blob.get("workspace_center")
    if center is not None and not torch.equal(torch.as_tensor(center).cpu(), ds.center):
        raise ValueError("checkpoint training workspace center differs from the dataset")


def _world_state(blob):
    data = blob.get("state") or blob.get("model") or blob.get("world_state")
    if not data:
        raise ValueError("missing world state in checkpoint")
    return data


def _set_center(predictor, ds):
    with torch.no_grad():
        predictor.tokens.center_m[0].copy_(ds.center)


def _world(ds, device, ckpt=None, *, seed=71, visual_cached=False, roots_only=False, blob=None):
    from exwm_core.bridge.build import Chain
    from exwm_joint.foundation import restore, state

    if blob is None and ckpt:
        blob = _load(ckpt)
    if blob is not None:
        _check_world_blob(ds, blob)
        meta = blob.get("meta", {})
        seed = meta.get("world_seed", meta.get("seed", seed))
    w = Chain(seed, fit_view=True)
    if blob is not None:
        data = _world_state(blob)
        restore(w, {key: data[key] for key in state(w)})
    # Use the same train-fold coordinate frame in online training and cache construction.
    w.center = tuple(ds.center.tolist())
    old = w.formation.config
    cfg = replace(old, d293_workspace_world_m=w.center)
    for module in w.formation.modules():
        if getattr(module, "config", None) is old:
            module.config = cfg
    _set_center(w.predictor, ds)
    if not roots_only:
        w.formation.to(device)
        w.compiler.to(device)
        _orig_compiler_fwd = w.compiler.forward

        def _strict_fp32_compiler(*args, **kwargs):
            prev_tf32 = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = False
            try:
                with torch.autocast(device_type=device.type, enabled=False):
                    return _orig_compiler_fwd(*args, **kwargs)
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32

        w.compiler.forward = _strict_fp32_compiler
        for name, module in w.encoder.named_children():
            if name == "visual" and visual_cached:
                for child, submodule in module.named_children():
                    if child not in ("dino", "wan"):
                        submodule.to(device)
            else:
                module.to(device)
        wan = w.encoder.visual.wan
        if wan is not None:
            wan.forward = partial(chunked_wan, wan.forward)
    w.predictor.to(device)
    return w.eval().requires_grad_(False)


def _cached_predictor(ds, device, ckpt, blob=None):
    """Restore the native GC0 predictor without allocating frozen vision weights."""
    from exwm_core.bridge.manifest import verify_model
    from exwm_core.model.predictor_v9 import Predictor, PredictorConfig, Run

    verify_model()
    blob = _load(ckpt) if blob is None else blob
    _check_world_blob(ds, blob)
    predictor = Predictor(PredictorConfig(
        run=Run.GC0, width=192, heads=6, layers=3, ffn=384, action_width=64, code_seed=7101,
    ))
    tensors = {k.removeprefix("predictor."): v for k, v in _world_state(blob).items()
               if k.startswith("predictor.")}
    predictor.load_state_dict(tensors, strict=True)
    _set_center(predictor, ds)
    meta = blob.get("meta", {})
    return SimpleNamespace(predictor=predictor.to(device).eval().requires_grad_(False),
                           seed=meta.get("world_seed", meta.get("seed", 71)))


def _root_bank(ds, device, path, *, geometry=None, dynamics_blob=None):
    if not path:
        return None
    bank = CachedRootBank(path, device)
    check_cache_dataset(bank, ds)
    digest = sha256_file(geometry) if geometry else None
    previous = (dynamics_blob or {}).get("meta", {}).get("geometry_sha256")
    cache_geometry = bank.manifest["geometry_ckpt_sha256"]
    if any(x is not None and x != cache_geometry for x in (digest, previous)):
        raise ValueError("root cache, geometry and dynamics do not share a geometry checkpoint")
    return bank


def _configure_precision(precision):
    tf32 = precision in ("tf32", "bf16")
    torch.set_float32_matmul_precision("high" if tf32 else "highest")
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32


def _fp32(device):
    return torch.autocast(device_type=device.type, enabled=False)


@contextmanager
def _neural_amp(device, precision, modules):
    """Whitelist learned kernels; leave physics and all reductions in FP32.

    Return FP32 activations at module boundaries. In particular, tensors
    consumed by SO(3), the contact head and compiler never become BF16.
    """
    if precision != "bf16":
        yield
        return
    if device.type != "cuda" or not torch.cuda.is_bf16_supported():
        raise ValueError("BF16 needs a CUDA device with BF16 support")

    def fp32_output(value):
        if torch.is_tensor(value):
            return value.float() if value.is_floating_point() else value
        if isinstance(value, tuple):
            return tuple(fp32_output(v) for v in value)
        return value

    def mixed(forward):
        @wraps(forward)
        def run(*args, **kwargs):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                value = forward(*args, **kwargs)
            return fp32_output(value)
        return run

    allowed = (torch.nn.Linear, torch.nn.Conv2d, torch.nn.MultiheadAttention)
    seen = set()
    with ExitStack() as stack:
        for parent in modules:
            for module in parent.modules():
                if module not in seen and isinstance(module, allowed):
                    seen.add(module)
                    stack.enter_context(patch.object(module, "forward", mixed(module.forward)))
        yield


class CompileTrial:
    """Keep the original module, including parameter keys and optimizer identity."""
    def __init__(self, module, enabled, emit):
        self.emit = emit
        self.patch = None
        self.status = "compiled" if enabled else "eager"
        self.reason = None
        if enabled:
            try:
                # Compile the bound forward only; do not register an OptimizedModule
                # under the model and thereby change its checkpoint keys.
                fn = torch.compile(module.forward)
                patched = patch.object(module, "forward", fn)
                patched.start()
                self.patch = patched
            except Exception as exc:
                self.fallback(exc)

    def close(self):
        if self.patch is not None:
            self.patch.stop()
            self.patch = None

    def fallback(self, exc):
        self.close()
        self.status = "fallback_eager"
        self.reason = f"{type(exc).__name__}: {exc}"
        self.emit({"compile": self.status, "reason": self.reason})

    def run(self, call):
        if self.patch is None:
            return call()
        rng = _rng_state()
        try:
            return call()
        except Exception as exc:
            self.fallback(exc)
        # The traceback can retain failed compilation/backward activations.
        # Retry after Python releases the exception and its locals.
        _restore_rng({"rng": rng})
        return call()


class TaskTable:
    """Encode unique manifest instructions once and index them by task_id."""
    def __init__(self, ds, text_dir, device):
        from exwm_core.model.instruction import FrozenText
        from exwm_joint.task import TaskWords, encode_task

        if not text_dir:
            raise ValueError("joint training and evaluation require --text-dir")
        self.cls = TaskWords
        self.captions = tuple(task["instruction"] for task in ds.manifest["tasks"])
        unique = list(dict.fromkeys(self.captions))
        lookup = {word: i for i, word in enumerate(unique)}
        precision = torch.get_float32_matmul_precision()
        matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
        cudnn_tf32 = torch.backends.cudnn.allow_tf32
        try:
            _configure_precision("fp32")
            with torch.no_grad(), torch.autocast("cpu", enabled=False):
                words = encode_task(FrozenText.from_local(text_dir), unique)
        finally:
            torch.set_float32_matmul_precision(precision)
            torch.backends.cuda.matmul.allow_tf32 = matmul_tf32
            torch.backends.cudnn.allow_tf32 = cudnn_tf32
        order = [lookup[word] for word in self.captions]
        self.values = words.values[order].to(device=device, dtype=torch.float32)
        self.valid = words.valid[order].to(device)
        if self.values.shape[-1] != 512:
            raise ValueError(f"expected pinned 512-wide text embeddings, got {self.values.shape[-1]}")
        digest = hashlib.sha256()
        digest.update(json.dumps(self.captions, ensure_ascii=False).encode())
        digest.update(self.values.cpu().numpy().tobytes())
        digest.update(self.valid.cpu().numpy().tobytes())
        self.sha256 = digest.hexdigest()

    def gather(self, ds, rows):
        tasks = ds.windows["task_idx"][rows]
        index = torch.as_tensor(tasks, device=self.values.device, dtype=torch.long)
        return self.cls(self.values.index_select(0, index), self.valid.index_select(0, index),
                        tuple(self.captions[i] for i in tasks))


def _geometry_modules(w):
    return w.formation, w.compiler, w.encoder.visual.fusion, w.encoder.visual.local


def _prepare_geometry(w):
    w.eval().requires_grad_(False)
    for module in _geometry_modules(w):
        module.requires_grad_(True)


def _prepare_dynamics(w):
    w.eval().requires_grad_(False)
    w.predictor.requires_grad_(True).train()


def _make_joint(w, ds, device, mode, words, seed):
    from exwm_joint.model import Config, Joint

    w.predictor.eval().requires_grad_(False)
    _seed(seed)
    net = Joint(w.predictor, Config(mode, text_width=words.values.shape[-1])).to(device)
    net.calibrate(*ds.scale())
    net.train()
    net.physics.eval()
    return net


def _adamw(params, fused):
    return torch.optim.AdamW(params, lr=3e-4, weight_decay=0.01, fused=fused)


def _geometry_terms(w, ds, h, rows, device, visual=None, *, latent=False):
    from exwm_core.model.predictor import StepRoot
    from exwm_core.model.predictor_v9 import Run
    from exwm_joint.foundation import geometry
    from exwm_joint.loss import signed_targets

    r = ds.records(h, rows).to(device)
    window = ds.bank.window(ds.windows["root_frame_idx"][rows], device)
    if visual is not None:
        visual.anchors = ds.get_window_frame_ids(rows)
    with _fp32(device), visual if visual is not None else nullcontext():
        value = w.encode(window)
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            root = StepRoot.compile(value.latent, w.compiler, r.observed)
            root = ds.bank.calibrate(root)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        targets = signed_targets(root, r, Run.GC0)
        # The native D293 benchmark always has five bodies. LIBERO replay
        # can contain fewer free bodies and marks the others unavailable.
        if (targets.boundary.position.valid[:, 0, 0, :16].all(-1).sum(1) == 5).all():
            loss = geometry(root, targets)
        else:
            loss = _libero_geometry(root, targets)
        terms = {"geometry": loss}
    return (terms, root.latent.values.detach()) if latent else terms


def _libero_geometry(root, targets):
    """Use the native geometry weights and reductions with variable body counts."""
    from torch.nn import functional as F
    from exwm_joint.loss import reduce_root

    boundary = targets.boundary
    terms = []
    for name, pred, scale in (
        ("position", root.state.origin_ref, .05),
        ("rotation", root.state.rotation_ref_from_body, .2),
        ("velocity", root.state.velocity_ref, .1),
        ("omega", root.state.omega_ref, 1.),
    ):
        label = getattr(boundary, name)
        value, valid = label.values[:, 0, 0, :16], label.valid[:, 0, 0, :16]
        while valid.ndim < value.ndim:
            valid = valid.unsqueeze(-1)
        error = F.smooth_l1_loss(pred[:, :16] / scale, value.masked_fill(~valid, 0) / scale,
                                 reduction="none")
        terms.append(reduce_root(error, valid))
    occupied = boundary.position.valid[:, 0, 0, :16].all(-1)
    slots = F.binary_cross_entropy_with_logits(root.snapshot.fixed.existence_logits[:, :16],
                                               occupied.float())
    return terms[0] + .2 * (sum(terms[1:]) + slots)


def _batch(w, bank, ds, h, rows, device, *, with_history):
    if bank is not None:
        return cached_batch(bank, ds, h, rows, with_history=with_history)
    return ds.batch(w, h, rows, device, with_history=with_history)


def _dynamics_terms(w, ds, h, rows, device, bank=None):
    from exwm_core.model.predictor_v9 import Run
    from exwm_joint.foundation import dynamics
    from exwm_joint.loss import signed_targets

    with _fp32(device):
        root, _, r, teachers = _batch(w, bank, ds, h, rows, device, with_history=False)
        return dynamics(w.predictor, root, r, signed_targets(root, r, Run.GC0), teachers)


def _joint_loss(net, root, past, r, future, lang, arm_scale, device):
    from exwm_joint.loss import joint_loss

    with _fp32(device):
        p = net(root, language=lang, history=past)
        loss, terms = joint_loss(p.proposal, r, future, arm_scale)
    return {"loss": loss, **terms}


def _joint_terms(w, net, words, ds, h, rows, device, bank=None):
    with _fp32(device):
        root, past, r, future = _batch(w, bank, ds, h, rows, device, with_history=True)
    return _joint_loss(net, root, past, r, future, words.gather(ds, rows), net.arm_scale, device)


def _total(terms):
    return terms["loss"] if "loss" in terms else sum(terms.values())


def _numbers(terms):
    return dict(zip(terms, torch.stack([v.detach().float() for v in terms.values()]).tolist(), strict=True))


def _update(call, opt, params, device, compiler=None):
    def backward():
        opt.zero_grad(set_to_none=True)
        terms = call()
        loss = _total(terms)
        if not torch.isfinite(loss).item():
            raise FloatingPointError("nonfinite training loss")
        loss.backward()
        with _fp32(device):
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        return loss.detach(), terms, norm

    result = compiler.run(backward) if compiler is not None else backward()
    with _fp32(device):
        opt.step()
    return result


def _visual_bank(a, ds, w, device):
    if not a.visual_cache:
        return None
    cache = CachedVisualContext(a.visual_cache, world=w, device=device)
    check_cache_dataset(cache, ds)
    return cache


def _install_head(net, blob):
    if blob.get("kind") != "joint" or blob["config"] != asdict(net.cfg):
        raise ValueError("joint checkpoint kind or configuration mismatch")
    if "arm_scale" in blob and not torch.equal(blob["arm_scale"].cpu(), blob["state"]["arm_scale"].cpu()):
        raise ValueError("joint checkpoint has inconsistent arm scale")
    net.load_state_dict(blob["state"], strict=True)
    if not (torch.isfinite(net.arm_scale).all() and (net.arm_scale > 0).all()):
        raise ValueError("invalid saved arm scale")


def _emit(event):
    print(json.dumps(event, ensure_ascii=False, allow_nan=False), flush=True)


def _training_stage(a, ds, device, stage):
    from exwm_joint.foundation import state

    if ds.split != "train":
        raise ValueError("training requires the train fold; use eval_fast to score the val fold")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    _configure_precision(a.precision)
    if a.fused_adamw and device.type != "cuda":
        raise ValueError("--fused-adamw requires CUDA")
    _seed(a.seed)
    manifest_path = Path(a.batch_manifest) if a.batch_manifest else out / "batch_manifest.json"
    manifest = _manifest(ds, manifest_path, a.seed, a.steps, a.batch_size)
    val = LiberoDataset(ds.folder, split="val", lag=ds.lag, verify_sha=False) if a.val_every else None
    resume = _load(a.resume, require_sha=True) if a.resume else None
    geom_sha = sha256_file(a.geometry) if a.geometry else None
    dyn_sha = sha256_file(a.dynamics) if a.dynamics else None
    dataset_sha = sha256_file(ds.folder / "manifest.json")
    bank = visual = words = net = None

    if stage == "geometry":
        w = _world(ds, device, seed=a.seed, visual_cached=bool(a.visual_cache), blob=resume)
        _prepare_geometry(w)
        visual = _visual_bank(a, ds, w, device)
        target = w
        run = partial(_geometry_terms, w, device=device, visual=visual)
        amp = (w.encoder.visual.local, w.encoder.visual.fusion)
        compile_module = w.encoder.visual.fusion
    elif stage == "dynamics":
        bank = _root_bank(ds, device, a.root_cache, geometry=a.geometry, dynamics_blob=resume)
        w = _world(ds, device, a.geometry, roots_only=bank is not None, blob=resume)
        _prepare_dynamics(w)
        target = w.predictor
        run = partial(_dynamics_terms, w, device=device, bank=bank)
        amp = (w.predictor.blocks,)
        compile_module = w.predictor
    else:
        dyn = _load(a.dynamics)
        bank = _root_bank(ds, device, a.root_cache, geometry=a.geometry, dynamics_blob=dyn)
        w = (_cached_predictor(ds, device, a.dynamics, dyn) if bank is not None
             else _world(ds, device, blob=dyn))
        if hasattr(w, "requires_grad_"):
            w.eval().requires_grad_(False)
        words = TaskTable(ds, a.text_dir, device)
        net = target = _make_joint(w, ds, device, a.mode, words, a.seed)
        run = partial(_joint_terms, w, net, words, device=device, bank=bank)
        amp = (net.blocks, net.to_z, net.text, net.time, net.action_embed, net.read, net.drive, net.physics.blocks)
        compile_module = net

    params = [p for p in target.parameters() if p.requires_grad]
    opt = _adamw(params, a.fused_adamw)
    meta = {
        "seed": a.seed, "world_seed": getattr(w, "seed", a.seed),
        "dataset_sha256": dataset_sha, "split": ds.split, "lag": ds.lag,
        "precision": a.precision, "fused_adamw": a.fused_adamw, "compile": a.compile,
        "steps": a.steps, "batch_size": a.batch_size, "batch_manifest_sha256": _json_digest(manifest),
        "geometry_sha256": geom_sha or (bank.manifest["geometry_ckpt_sha256"] if bank else None)
        or ((resume or {}).get("meta", {}).get("geometry_sha256") if stage == "dynamics" else None),
        "dynamics_sha256": dyn_sha,
        "root_cache_sha256": bank.manifest["roots_sha256"] if bank else None,
        "visual_cache_hashes": visual.manifest["files"] if visual else None,
        "text_sha256": words.sha256 if words else None,
    }
    start = 0
    if resume is not None:
        if resume.get("kind") != stage or resume.get("meta") != meta:
            raise ValueError("cannot resume with a different stage, dataset, sampling plan or training configuration")
        if net is not None:
            _install_head(net, resume)
        opt.load_state_dict(resume["optimizer"])
        start = int(resume["step"])
        _restore_rng(resume)
    limit = a.steps if a.stop_at is None else a.stop_at
    if not 0 <= start < limit <= a.steps:
        raise ValueError("expected checkpoint step < --stop-at <= --steps")

    log_path = out / "train_log.json"
    logs, events = [], []
    if start and log_path.exists():
        previous = json.loads(log_path.read_text(encoding="utf-8"))
        logs = [row for row in previous["logs"] if row["step"] <= start]
        events = previous.get("events", [])

    def emit(event):
        events.append(event)
        _emit(event)

    def write_log():
        atomic_write_json(log_path, {"stage": stage, "mode": a.mode if net else None,
                                     "logs": logs, "events": events})

    with _neural_amp(device, a.precision, amp):
        compiler = CompileTrial(compile_module, a.compile, emit)
        if resume is not None and resume.get("compile_status") == "fallback_eager":
            compiler.close()
            compiler.status = "fallback_eager"
        try:
            for index in range(start, limit):
                h, rows = _draw(manifest, index)
                loss, terms, norm = _update(lambda: run(ds, h, rows), opt, params, device, compiler)
                step = index + 1
                row = {"step": step, "horizon": h, "loss": loss.item(), "grad_norm": norm.item(),
                       f"train_{stage}": _numbers(terms) if stage != "geometry" else loss.item()}
                if stage != "geometry":
                    row.update(row[f"train_{stage}"])
                if val is not None and (step % a.val_every == 0 or step == limit):
                    training = target.training
                    target.eval()
                    try:
                        with torch.no_grad():
                            results = []
                            for horizon, offset in ((2, 3), (8, 0)):
                                count = min(a.batch_size, len(val.groups[horizon]))
                                if not count:
                                    raise ValueError(f"validation fold has no H{horizon} roots")
                                _, take = val.draw(a.seed, offset, count)
                                results.append(_numbers(compiler.run(lambda: run(val, horizon, take))))
                            agg = {k: (results[0][k] + results[1][k]) / 2 for k in results[0]}
                        row[f"val_{stage}"] = agg["geometry"] if stage == "geometry" else agg
                    finally:
                        target.train(training)
                        if net is not None:
                            net.physics.eval()
                logs.append(row)
                if step == 1 or step % a.log_every == 0 or step == limit or f"val_{stage}" in row:
                    _emit(row)
                if step % a.save_every == 0 or step == limit:
                    payload = {
                        "kind": stage, "step": step, "state": net.state_dict() if net else state(w),
                        "optimizer": opt.state_dict(), "rng": _rng_state(), "meta": meta,
                        "dataset_sha256": dataset_sha, "batch_manifest": str(manifest_path.resolve()),
                        "last_train": row, "compile_status": compiler.status,
                    }
                    if net is None:
                        payload.update(calibration=ds.manifest["calibration"], workspace_center=ds.center)
                    else:
                        payload.update(config=asdict(net.cfg), arm_scale=net.arm_scale)
                    name = a.mode if net else stage
                    digest = _atomic_save(out / f"{name}_{step}.pt", payload)
                    emit({"step": step, "checkpoint_sha256": digest})
                    write_log()
        finally:
            compiler.close()
    return logs


def train_geometry(a, ds, device):
    return _training_stage(a, ds, device, "geometry")


def train_dynamics(a, ds, device):
    return _training_stage(a, ds, device, "dynamics")


def train_joint(a, ds, device):
    return _training_stage(a, ds, device, "joint")


def _gpu_list(value):
    gpus = [gpu.strip() for gpu in value.split(",") if gpu.strip()]
    if not gpus or len(gpus) != len(set(gpus)):
        raise ValueError("provide a nonempty list of distinct CUDA devices")
    return gpus


def matrix(a):
    gpus = _gpu_list(a.gpus)
    out = Path(a.out)
    manifest = a.batch_manifest or str(out / "batch_manifest.json")
    ds = LiberoDataset(a.dataset, split=a.split)
    _manifest(ds, manifest, a.seed, a.steps, a.batch_size)
    pending, workers, codes = iter(MODES), {}, {}
    try:
        while len(codes) < len(MODES):
            for gpu in gpus:
                if gpu in workers:
                    continue
                mode = next(pending, None)
                if mode is None:
                    break
                dest = out / mode
                dest.mkdir(parents=True, exist_ok=True)
                cmd = [sys.executable, "-u", "-m", "exwm_tcc.train_fast", "--stage", "joint",
                       "--out", str(dest), "--mode", mode, "--batch-manifest", manifest,
                       "--device", "cuda"]
                for key in ("dataset", "geometry", "dynamics", "text_dir", "root_cache", "precision",
                            "seed", "steps", "batch_size", "split", "save_every", "val_every", "log_every", "stop_at"):
                    value = getattr(a, key)
                    if value is not None:
                        cmd.extend(("--" + key.replace("_", "-"), str(value)))
                for key in ("compile", "fused_adamw"):
                    if getattr(a, key):
                        cmd.append("--" + key.replace("_", "-"))
                if a.resume:
                    # Each worker must resume its own head, never another arm's optimizer.
                    source = Path(a.resume) / mode
                    candidates = list(source.glob(f"{mode}_*.pt"))
                    if not candidates:
                        raise ValueError(f"no checkpoint to resume in {source}")
                    cmd.extend(("--resume", str(max(candidates, key=lambda p: int(p.stem.split("_")[-1])))))
                env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu}
                with (dest / "train.log").open("ab" if a.resume else "wb") as log:
                    proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
                workers[gpu] = mode, proc
            for gpu, (mode, proc) in list(workers.items()):
                code = proc.poll()
                if code is not None:
                    codes[mode] = code
                    del workers[gpu]
            if workers:
                time.sleep(0.2)
    finally:
        for _, proc in workers.values():
            if proc.poll() is None:
                proc.terminate()
        for _, proc in workers.values():
            proc.wait()
    result = {"modes": MODES, "returncodes": codes, "batch_manifest": manifest}
    atomic_write_json(out / "matrix_report.json", result)
    if any(codes.values()):
        raise RuntimeError(f"joint matrix failed: {codes}; see {out}/<mode>/train.log")
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("geometry", "dynamics", "joint", "joint-matrix"), required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--geometry")
    p.add_argument("--dynamics")
    p.add_argument("--root-cache")
    p.add_argument("--visual-cache")
    p.add_argument("--mode", choices=MODES, default="M00")
    p.add_argument("--batch-manifest")
    p.add_argument("--text-dir")
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--val-every", type=int, default=100, help="0 disables validation")
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--resume", help="checkpoint; for joint-matrix, directory containing the four mode folders")
    p.add_argument("--stop-at", type=int)
    p.add_argument("--seed", type=int, default=71)
    p.add_argument("--precision", choices=("fp32", "tf32", "bf16"), default="fp32")
    p.add_argument("--fused-adamw", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--gpus", default="0", help="CUDA worker list for joint-matrix")
    p.add_argument("--split", choices=("train",), default="train")
    return p


def main():
    p = parser()
    a = p.parse_args()
    if min(a.steps, a.batch_size, a.save_every, a.log_every) <= 0 or min(a.val_every, a.seed) < 0:
        p.error("invalid training count or seed")
    if a.stop_at is not None and not 0 < a.stop_at <= a.steps:
        p.error("--stop-at must be in 1..--steps")
    if a.stage == "dynamics" and not (a.geometry or a.resume):
        p.error("dynamics requires --geometry or --resume")
    if a.stage.startswith("joint") and not (a.dynamics and a.text_dir):
        p.error("joint stages require --dynamics and --text-dir")
    if a.stage == "joint-matrix":
        _emit(matrix(a))
        return
    if a.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA is not available on the selected device")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device)
    ds = LiberoDataset(a.dataset, split=a.split, lag=2)
    entries = {"geometry": train_geometry, "dynamics": train_dynamics, "joint": train_joint}
    logs = entries[a.stage](a, ds, device)
    _emit({"stage": a.stage, "step": logs[-1]["step"]})


if __name__ == "__main__":
    main()
