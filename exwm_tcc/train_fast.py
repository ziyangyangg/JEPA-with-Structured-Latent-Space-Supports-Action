"""Train EX-WM LIBERO geometry, dynamics and the four paired action heads."""
from __future__ import annotations

import argparse
from collections import OrderedDict
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import asdict, fields, is_dataclass, replace
from functools import partial, wraps
import hashlib
import json
import math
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
from .dataset import LiberoDataset, records_to

MODES = ("M00", "M10", "M01", "M11")
VARIANTS = ("main", "no_contact", "no_goal_gradient")
_TRAIN_DEFAULTS = {
    "variant": "main", "short_period": 4, "lr_schedule": "constant",
    "warmup_frac": .05, "min_lr": 3e-5, "base_lr": 3e-4, "weight_decay": .01,
    "allow_repeat_parents": False,
    "switch_oversample": 1.0,
    "dyn_entity_fix": {"mode": "none", "inactive_bias": -6.0, "self_bias": 0.0, "exist_thresh": .15},
    "joint_entity_fix": {"mode": "none", "exist_thresh": .15, "keep_topk": 3},
    "dyn_decorr_weight": 0.0, "geom_overlap_weight": 0.0, "geom_mass_weight": 0.0,
    "geom_target_entity_mass": .25, "hist_drop_prob": 0.0, "hist_drop_mode": "dup_root",
    "root_noise_std": 0.0, "jaw_loss_weight": 1.0, "switch_jaw_weight": 0.0,
    "ema_decay": 0.0, "exec_prefix_k": 0, "exec_prefix_weight": 1.0,
}


def _canonical_state(state):
    def name(key):
        return ".".join(part for part in key.split(".") if part != "_orig_mod")

    if not any("_orig_mod" in key.split(".") for key in state):
        return state
    tensors = OrderedDict((name(key), value) for key, value in state.items())
    if len(tensors) != len(state):
        raise ValueError("duplicate checkpoint tensor keys after removing compile prefixes")
    if hasattr(state, "_metadata"):
        # Wrapped module metadata takes precedence over its enclosing wrapper.
        tensors._metadata = OrderedDict((name(key), value) for key, value in state._metadata.items())
    return tensors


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
    blob = torch.load(path, map_location=device, weights_only=False)
    for key in ("state", "model", "world_state"):
        if isinstance(blob.get(key), dict):
            blob[key] = _canonical_state(blob[key])
    return blob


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


def _manifest(ds, path, seed, steps, batch, short_period=4, *, allow_repeat_parents=None,
              switch_oversample=1.0):
    if short_period < 1:
        raise ValueError("short period must be positive")
    if path and Path(path).exists():
        manifest = ds.load_batch_manifest(path)
        if (manifest["split"], manifest["global_batch"], manifest["seed"],
                manifest.get("short_period", 4)) != (ds.split, batch, seed, short_period):
            raise ValueError("batch manifest split, batch size, seed or short period mismatch")
        recorded = manifest.get("allow_repeat_parents", False)
        if not isinstance(recorded, bool) or (allow_repeat_parents is not None and recorded != allow_repeat_parents):
            raise ValueError("batch manifest parent sampling policy mismatch")
        allow_repeat_parents = recorded  # Replay callers can infer it from the original manifest.
        if len(manifest["draws"]) < steps:
            raise ValueError("batch manifest is shorter than --steps")
        if float(manifest.get("switch_oversample", 1.0)) != float(switch_oversample):
            raise ValueError("batch manifest switch oversampling policy mismatch")
    else:
        manifest = ds.build_batch_manifest(seed, steps, batch, short_period,
                                           allow_repeat_parents=bool(allow_repeat_parents),
                                           switch_oversample=switch_oversample)
        if path:
            ds.save_batch_manifest(path, manifest)
    for i, draw in enumerate(manifest["draws"][:steps]):
        rows = np.asarray(draw["rows"], dtype=np.int64)
        h = draw["horizon"]
        expected_horizon = 2 if (i + 1) % short_period == 0 else 8
        if (draw["step"] != i or h != expected_horizon or h not in ds.pools or rows.shape != (batch,)
                or (rows < 0).any() or (rows >= len(ds.windows["split"])).any()
                or not (ds._pool_index[rows] == h).all()):
            raise ValueError(f"invalid batch manifest draw at step {i + 1}")
        if allow_repeat_parents:
            distinct = min(batch, len(ds.pools[h]))
            valid = np.unique(rows[:distinct]).size == distinct
        else:
            valid = len(set(ds.windows["parent_id"][rows])) == batch
        if not valid:
            raise ValueError(f"invalid batch manifest sampling at step {i + 1}")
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
    return _canonical_state(data)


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
    digest = sha256_file(geometry) if geometry else None
    previous = (dynamics_blob or {}).get("meta", {}).get("geometry_sha256")
    cache_geometry = bank.manifest["geometry_ckpt_sha256"]
    if any(x is not None and x != cache_geometry for x in (digest, previous)):
        raise ValueError("root cache, geometry and dynamics do not share a geometry checkpoint")
    bank.bind(ds, with_history=False)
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


@contextmanager
def _compile_submodules(predictor=None, net=None, *, eager_forwards=None,
                        compile_joint_blocks=True):
    """Compile known tensor-only forwards without wrapping registered modules."""
    modules = [] if predictor is None else [
        (f"predictor.blocks.{i}", module) for i, module in enumerate(predictor.blocks)
    ]
    if net is not None:
        if compile_joint_blocks:
            modules.extend((f"joint.blocks.{i}", module) for i, module in enumerate(net.blocks))
        modules.extend((f"joint.{name}", getattr(net, name))
                       for name in ("to_z", "text", "time", "read", "drive"))
    with ExitStack() as stack:
        for _, module in modules:
            if eager_forwards is not None:
                eager_forwards.append((module, module.forward))
            forward = torch.compile(module.forward, mode="default", dynamic=False, fullgraph=True)
            stack.enter_context(patch.object(module, "forward", forward))
        yield tuple(name for name, _ in modules)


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


def _make_joint(w, ds, device, mode, words, seed, variant="main"):
    from exwm_joint.model import Config, Joint

    w.predictor.eval().requires_grad_(False)
    _seed(seed)
    net = Joint(w.predictor, Config(mode, text_width=words.values.shape[-1], variant=variant)).to(device)
    net.calibrate(*ds.scale())
    net.train()
    net.physics.eval()
    return net


def _adamw(params, fused, lr=_TRAIN_DEFAULTS["base_lr"], weight_decay=_TRAIN_DEFAULTS["weight_decay"]):
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, fused=fused)


def _set_step_lr(opt, plan, step):
    base_lr = lr = plan.get("base_lr", _TRAIN_DEFAULTS["base_lr"])
    if plan.get("lr_schedule", "constant") == "cosine":
        steps = plan["steps"]
        warmup = min(int(steps * plan["warmup_frac"]), steps - 1)
        if step <= warmup:
            lr *= step / warmup
        elif steps > 1:
            first_decay_step = max(warmup, 1)
            phase = (step - first_decay_step) / (steps - first_decay_step)
            lr = plan["min_lr"] + (base_lr - plan["min_lr"]) * (1 + math.cos(math.pi * phase)) / 2
    for group in opt.param_groups:
        group["lr"] = lr
    return lr


def _resume_plan(meta):
    # Runtime compilation preserves storage and optimizer parameter identity.
    progress = {"compile_submodules", "lr", "command_supervision_ticks_seen", "command_supervision_ticks_total"}
    optional = {"fd_data_sha256", "fd_weight", "fd_batch_size", "fd_every", "fd_axes", "fd_scale_m",
                "fd_objects_weight", "fd_contact_weight", "fd_only_contact_same", "init_dynamics_sha256",
                "fd_batch", "fd_start_step"}
    return {**_TRAIN_DEFAULTS, **{key: value for key, value in meta.items()
                                if key not in progress and (key not in optional or value is not None)}}


def _geometry_terms(w, ds, h, rows, device, visual=None, *, latent=False,
                    geom_overlap_weight=0.0, geom_mass_weight=0.0,
                    geom_target_entity_mass=.25):
    from exwm_core.model.predictor import StepRoot
    from exwm_core.model.predictor_v9 import Run
    from exwm_joint.foundation import geometry
    from exwm_joint.loss import signed_targets

    r = records_to(ds.records(h, rows), device)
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
        if geom_overlap_weight > 0 or geom_mass_weight > 0:
            from .entity_fix import geometry_entity_decorr_loss
            penalties = geometry_entity_decorr_loss(
                value.aux, root, overlap_w=geom_overlap_weight,
                mass_w=geom_mass_weight, target_entity_mass=geom_target_entity_mass)
            terms.update(penalties)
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


def _dynamics_terms(w, ds, h, rows, device, bank=None, *, dyn_entity_fix="none",
                    dyn_inactive_bias=-6.0, dyn_self_bias=0.0, dyn_exist_thresh=.15,
                    dyn_decorr_weight=0.0):
    from exwm_core.model.predictor_v9 import Run
    from exwm_joint.foundation import dynamics
    from .entity_fix import patch_dynamics_entity_attn
    from exwm_joint.loss import signed_targets

    with _fp32(device):
        root, _, r, teachers = _batch(w, bank, ds, h, rows, device, with_history=False)
        captured = {}
        forward = w.predictor.forward
        def capture(*args, **kwargs):
            captured["prediction"] = forward(*args, **kwargs)
            return captured["prediction"]
        with patch_dynamics_entity_attn(w.predictor, mode=dyn_entity_fix,
                                        inactive_bias=dyn_inactive_bias,
                                        self_bias=dyn_self_bias,
                                        exist_thresh=dyn_exist_thresh), patch.object(w.predictor, "forward", capture):
            terms = dynamics(w.predictor, root, r, signed_targets(root, r, Run.GC0), teachers)
        if dyn_decorr_weight > 0 and "prediction" in captured:
            from .entity_fix import dynamics_entity_decorr_loss
            penalty = dynamics_entity_decorr_loss(captured["prediction"].states[2::6],
                                                   root.snapshot.fixed.existence_logits)
            terms["entity_decorr"] = penalty * dyn_decorr_weight
        return terms


def _joint_loss(net, root, past, r, future, lang, arm_scale, device):
    from exwm_joint.loss import joint_loss

    with _fp32(device):
        proposal = net(root, language=lang, history=past).proposal
        loss, terms = joint_loss(proposal, r, future, arm_scale, variant=net.cfg.variant)
    return {"loss": loss, **terms}, proposal


def _blend_root_rows(old, new, mask, keys=None):
    """Select rows recursively from two immutable StepRoots without breaking dataclass invariants."""
    if torch.is_tensor(old) and torch.is_tensor(new) and old.shape == new.shape and old.ndim and old.shape[0] == len(mask):
        view = mask.reshape((len(mask),) + (1,) * (old.ndim - 1))
        return torch.where(view, new, old)
    if is_dataclass(old) and is_dataclass(new) and type(old) is type(new):
        values = {}
        for field in fields(old):
            a, b = getattr(old, field.name), getattr(new, field.name)
            values[field.name] = keys if field.name == "keys" and keys is not None else _blend_root_rows(a, b, mask)
        return replace(old, **values)
    if isinstance(old, tuple) and isinstance(new, tuple) and len(old) == len(new) == len(mask):
        return tuple(b if bool(mask[i]) else a for i, (a, b) in enumerate(zip(old, new, strict=True)))
    return old


def _cold_start_history(root, past, probability, mode):
    if not past or probability <= 0:
        return past, None
    n = len(root.latent.values)
    drop = torch.rand(n, device=root.latent.values.device) < probability
    if mode == "mixed":
        empty = torch.rand(n, device=drop.device) < .5
    else:
        empty = torch.full((n,), mode == "empty", device=drop.device, dtype=torch.bool)
    dup = drop & ~empty
    if not dup.any():
        return past, drop & empty
    current_keys = root.snapshot.keys
    old_keys = list(past[0].snapshot.keys)
    for i, key in enumerate(current_keys):
        if bool(dup[i]):
            try:
                prefix, frame = key.root.rsplit("@", 1)
                prior = f"{prefix}@{int(frame) - 2}"
            except (ValueError, TypeError):
                prior = key.root
            old_keys[i] = replace(key, root=prior)
    new_snapshot = replace(root.snapshot, keys=tuple(old_keys))
    duplicate = replace(root, snapshot=new_snapshot)
    merged = _blend_root_rows(past[0], duplicate, dup, tuple(old_keys))
    return (merged, *past[1:]), drop & empty


def _noise_root(root, std):
    if std <= 0:
        return root
    from exwm_core.model.latent_physics import so3_exp
    state = root.state
    origin = (state.origin_ref + torch.randn_like(state.origin_ref) * std).clamp(-2.0, 2.0)
    velocity = (state.velocity_ref + torch.randn_like(state.velocity_ref) * std).clamp(-5.0, 5.0)
    rotation = so3_exp(torch.randn_like(state.omega_ref) * std) @ state.rotation_ref_from_body
    values = root.latent.values.clone()
    values[:, 8:27, 18:] += torch.randn_like(values[:, 8:27, 18:]) * std
    noisy = replace(root, latent=replace(root.latent, values=values),
                    state=replace(state, origin_ref=origin, velocity_ref=velocity,
                                  rotation_ref_from_body=rotation))
    # Rebuild every explicit representation column from the perturbed physical state.
    return replace(noisy, latent=replace(noisy.latent, values=noisy.canonical()))


def _joint_terms(w, net, words, ds, h, rows, device, bank=None, *,
                 joint_entity_fix=None, joint_exist_thresh=None, joint_keep_topk=None,
                 dyn_entity_fix=None, dyn_inactive_bias=None, dyn_self_bias=None, dyn_exist_thresh=None,
                 jaw_loss_weight=1.0, switch_jaw_weight=0.0,
                 exec_prefix_k=0, exec_prefix_weight=1.0,
                 hist_drop_prob=0.0, hist_drop_mode="dup_root", root_noise_std=0.0):
    from .entity_fix import patch_joint_entity_attn, patch_dynamics_entity_attn
    fix_cfg = getattr(net, "_joint_entity_fix", {})
    joint_entity_fix = fix_cfg.get("mode", "none") if joint_entity_fix is None else joint_entity_fix
    joint_exist_thresh = fix_cfg.get("exist_thresh", .15) if joint_exist_thresh is None else joint_exist_thresh
    joint_keep_topk = fix_cfg.get("keep_topk", 3) if joint_keep_topk is None else joint_keep_topk
    dyn_cfg = getattr(net, "_dyn_entity_fix", {})
    dyn_entity_fix = dyn_cfg.get("mode", "none") if dyn_entity_fix is None else dyn_entity_fix
    dyn_inactive_bias = dyn_cfg.get("inactive_bias", -6.0) if dyn_inactive_bias is None else dyn_inactive_bias
    dyn_self_bias = dyn_cfg.get("self_bias", 0.0) if dyn_self_bias is None else dyn_self_bias
    dyn_exist_thresh = dyn_cfg.get("exist_thresh", .15) if dyn_exist_thresh is None else dyn_exist_thresh
    if ds.split != "train":
        hist_drop_prob = 0.0
        root_noise_std = 0.0
    with _fp32(device):
        root, past, r, future = _batch(w, bank, ds, h, rows, device, with_history=True)
    if root_noise_std > 0:
        root = _noise_root(root, root_noise_std)
        past = tuple(_noise_root(item, root_noise_std) for item in past)
    past, empty_rows = _cold_start_history(root, past, hist_drop_prob, hist_drop_mode)
    net._history_empty_mask = empty_rows
    try:
        with patch_dynamics_entity_attn(net.physics, mode=dyn_entity_fix,
                                       inactive_bias=dyn_inactive_bias, self_bias=dyn_self_bias,
                                       exist_thresh=dyn_exist_thresh), \
             patch_joint_entity_attn(net, mode=joint_entity_fix, exist_thresh=joint_exist_thresh,
                                     keep_topk=joint_keep_topk, history_empty_mask=empty_rows):
            terms, proposal = _joint_loss(net, root, past, r, future, words.gather(ds, rows), net.arm_scale, device)
    finally:
        net._history_empty_mask = None
    if jaw_loss_weight != 1.0:
        terms["loss"] = terms["loss"] + (jaw_loss_weight - 1.0) * terms["jaw"]
    if switch_jaw_weight > 0:
        u = r.query.u[:, 0, :, 6]
        previous = torch.cat((root.state.controller[:, 37:38], u[:, :-1]), 1)
        observed = torch.cat((root.state.controller_observed[:, 37:38],
                              torch.ones_like(u[:, 1:], dtype=torch.bool)), 1)
        switch = (u != previous) & observed
        per = torch.nn.functional.binary_cross_entropy_with_logits(
            proposal.close_logit[:, :h], (u > 0).float(), reduction="none")
        extra = (per * switch[:, :h]).sum() / switch[:, :h].sum().clamp_min(1)
        terms["loss"] = terms["loss"] + switch_jaw_weight * extra
        terms["switch_jaw"] = extra
    if exec_prefix_k > 0 and exec_prefix_weight > 1:
        k = min(exec_prefix_k, h)
        u = r.query.u[:, 0, :k]
        arm = torch.nn.functional.smooth_l1_loss(proposal.arm[:, :k] / net.arm_scale,
                                                 u[..., :6] / net.arm_scale)
        jaw = torch.nn.functional.binary_cross_entropy_with_logits(
            proposal.close_logit[:, :k], (u[..., 6] > 0).float())
        prefix = arm + jaw
        terms["loss"] = terms["loss"] + (exec_prefix_weight - 1.0) * prefix
        terms["exec_prefix"] = prefix
    return terms


@torch.no_grad()
def _full_h8_validation(w, net, words, val, device, bank):
    from exwm_joint.evaluate import average
    from exwm_joint.loss import joint_loss

    rows = val.pools[8]
    if not len(rows):
        raise ValueError("validation fold has no H8 roots")
    saved_empty_mask = getattr(net, "_history_empty_mask", None)
    net._history_empty_mask = None
    losses, scores = [], {}
    for start in range(0, len(rows), 64):
        take = rows[start:start + 64]
        with _fp32(device):
            root, past, records, future = _batch(w, bank, val, 8, take, device, with_history=True)
            from .entity_fix import patch_joint_entity_attn, patch_dynamics_entity_attn
            with patch_dynamics_entity_attn(net.physics, **getattr(net, "_dyn_entity_fix", {"mode": "none"})), \
                 patch_joint_entity_attn(net, **getattr(net, "_joint_entity_fix", {"mode": "none"})):
                proposal = net.generate(root, words.gather(val, take), past)
            loss, _ = joint_loss(proposal, records, future, net.arm_scale, variant=net.cfg.variant)
            # Batched translation/jaw subset of exwm_joint.compare.measure. Keep
            # its per-window switch mask and skip unsupported windows in average().
            u, commands = records.query.u[:, 0], proposal.commands[:, :8]
            trans = (commands[..., :3] - u[..., :3]).norm(dim=-1).mean(1)
            jaw_error = (commands[..., 6] != u[..., 6]).float()
            state = proposal.goal.root.state
            previous = torch.cat((state.controller[:, 37:38], u[:, :-1, 6]), 1)
            observed = torch.cat((state.controller_observed[:, 37:38],
                                  torch.ones_like(u[:, 1:, 6], dtype=torch.bool)), 1)
            switch = (previous != u[..., 6]) & observed
            count = switch.sum(1)
            jaw = jaw_error.masked_fill(~switch, 0).sum(1) / count.clamp_min(1)
        losses.append(loss)
        metrics = torch.stack((trans, jaw, count.to(jaw.dtype)), dim=1).tolist()
        for row, key, (tr, sw, n) in zip(take, records.observed, metrics, strict=True):
            scores[key.parent, int(row)] = {"trans_l2": tr, "sw_jaw": sw if n else None}
    loss_sum = math.fsum(min(64, len(rows) - start) * loss for start, loss in
                         zip(range(0, len(rows), 64), torch.stack(losses).tolist(), strict=True))
    net._history_empty_mask = saved_empty_mask
    return {"val_h8_loss": loss_sum / len(rows),
            **{f"val_h8_{name}": entry["mean"] for name, entry in average(scores).items()}}


def _total(terms):
    if "loss" in terms:
        return terms["loss"]
    # fd_cos is a detached diagnostic, never an optimization objective.
    return sum(value for name, value in terms.items() if name not in ("fd_cos", "fd_loss_raw"))


def _numbers(terms):
    return dict(zip(terms, torch.stack([v.detach().float() for v in terms.values()]).tolist(), strict=True))


@contextmanager
def _ema_weights(module, shadow):
    if not shadow:
        yield
        return
    originals = {}
    try:
        with torch.no_grad():
            for name, parameter in module.named_parameters():
                if name in shadow:
                    originals[name] = parameter.detach().clone()
                    parameter.copy_(shadow[name])
        yield
    finally:
        with torch.no_grad():
            for name, parameter in module.named_parameters():
                if name in originals:
                    parameter.copy_(originals[name])


class _FDTrainingData:
    """Verified fold-specific FD pairs with roots bound once to model slots."""
    def __init__(self, folder, ds, bank, device, split):
        from .fd_data import legal_windows, load_fd, model_slots

        if bank is None:
            raise ValueError("FD supervision requires --root-cache")
        self.data, self.sha256 = load_fd(folder, ds)
        self.rows = np.flatnonzero(self.data["split"] == split)
        if not len(self.rows):
            raise ValueError(f"FD dataset has no {'train' if split == 0 else 'val'} pairs")
        bank.bind(ds, with_history=False)
        self.device, self.bank = device, bank
        legal = legal_windows(ds.manifest, ds.frames, ds.windows)
        self.slots = model_slots(ds, bank, self.data["root_frame_idx"][self.rows], device, legal)


def _fd_loss(world, fd, batch_size, axes_count, step, rng, *, scale_m, objects_weight,
             contact_weight, only_contact_same):
    from .fd_data import paired_delta

    # Step-based sampling reproduces the train pairs on retries and after resume.
    selected = rng.choice(len(fd.rows), size=batch_size, replace=len(fd.rows) < batch_size)
    chosen = fd.rows[selected]
    axes = np.stack([np.sort(rng.choice(7, size=axes_count, replace=False)) for _ in range(batch_size)])
    data = fd.data
    root = fd.bank.gather_root(data["root_frame_idx"][chosen])
    plus = torch.as_tensor(data["u_plus"][chosen[:, None], axes], device=fd.device)
    minus = torch.as_tensor(data["u_minus"][chosen[:, None], axes], device=fd.device)
    target = torch.as_tensor(data["pos_plus"][chosen[:, None], axes] - data["pos_minus"][chosen[:, None], axes],
                             device=fd.device, dtype=torch.float32)
    slots = fd.slots[selected]
    valid = torch.as_tensor(data["slot_valid"][chosen] & (slots >= 0), device=fd.device)[:, None, :, None]
    weights = torch.ones((len(chosen), 1, 8, 1), device=fd.device, dtype=torch.float32)
    weights[:, :, :5] *= objects_weight
    weights *= torch.where(torch.as_tensor(data["contact_active"][chosen], device=fd.device)[:, None, None, None],
                           contact_weight, 1.0)
    valid_axes = torch.ones((len(chosen), axes_count, 1, 1), device=fd.device, dtype=torch.bool)
    if only_contact_same:
        valid_axes &= torch.as_tensor(data["contact_same"][chosen[:, None], axes][..., None, None], device=fd.device)
    mask = valid & valid_axes
    slot_idx = torch.as_tensor(slots.clip(min=0), device=fd.device)
    delta = paired_delta(world.predictor, root, plus, minus, slot_idx)
    err = torch.nn.functional.smooth_l1_loss(delta, target, beta=scale_m, reduction="none") / scale_m
    weighted = weights * mask
    loss = (err * weighted).sum() / (3 * weighted.sum()).clamp_min(1)
    cosine = torch.nn.functional.cosine_similarity(delta.detach().masked_fill(~mask, 0).flatten(1),
                                                   target.masked_fill(~mask, 0).flatten(1), dim=-1)
    return loss, cosine.mean()


@torch.no_grad()
def _fd_validation(world, fd, batch_size, device, eager_forwards, fix_cfg):
    from .entity_fix import patch_dynamics_entity_attn
    from .fd_data import paired_delta

    pred, target, valid = [], [], []
    with ExitStack() as stack:
        for module, forward in eager_forwards:
            stack.enter_context(patch.object(module, "forward", forward))
        stack.enter_context(patch_dynamics_entity_attn(world.predictor, **fix_cfg))
        for start in range(0, len(fd.rows), batch_size):
            selected = np.arange(start, min(start + batch_size, len(fd.rows)))
            chosen = fd.rows[selected]
            roots = fd.bank.gather_root(fd.data["root_frame_idx"][chosen])
            plus = torch.as_tensor(fd.data["u_plus"][chosen], device=device)
            minus = torch.as_tensor(fd.data["u_minus"][chosen], device=device)
            slots = fd.slots[selected]
            slot_idx = torch.as_tensor(slots.clip(min=0), device=device)
            pred.append(paired_delta(world.predictor, roots, plus, minus, slot_idx).cpu().numpy())
            target.append(fd.data["pos_plus"][chosen] - fd.data["pos_minus"][chosen])
            valid.append(fd.data["slot_valid"][chosen] & (slots >= 0))
    p, y, v = np.concatenate(pred), np.concatenate(target), np.concatenate(valid)
    mask = np.broadcast_to(v[:, None, :, None], p.shape)
    delta_l2 = np.linalg.norm(np.where(mask, p-y, 0).reshape(len(p), 7, -1), axis=-1).mean() * 1000
    p0, y0 = np.where(mask, p, 0).reshape(len(p), 7, -1), np.where(mask, y, 0).reshape(len(p), 7, -1)
    pn, yn = np.linalg.norm(p0, axis=-1), np.linalg.norm(y0, axis=-1)
    use = yn > .0005
    cos = np.sum(p0 * y0, axis=-1) / np.maximum(pn * yn, 1e-30)
    return {"val_fd_l2_mm": float(delta_l2),
            "val_fd_cos_sim": float(np.clip(cos[use], -1, 1).mean()) if use.any() else None}


def _update(call, opt, params, device, compiler=None):
    def backward():
        opt.zero_grad(set_to_none=True)
        terms = call()
        loss = _total(terms)
        utils = torch.nn.utils
        if hasattr(utils, "get_total_norm") and hasattr(utils, "clip_grads_with_norm_"):
            loss.backward()
            with _fp32(device):
                norm = utils.get_total_norm([p.grad for p in params if p.grad is not None])
                if not (torch.isfinite(loss) & torch.isfinite(norm)).item():
                    raise FloatingPointError("nonfinite training loss or gradient norm")
                utils.clip_grads_with_norm_(params, 1.0, norm)
        else:
            if not torch.isfinite(loss).item():
                raise FloatingPointError("nonfinite training loss")
            loss.backward()
            with _fp32(device):
                norm = utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        return loss.detach(), terms, norm

    result = compiler.run(backward) if compiler is not None else backward()
    with _fp32(device):
        opt.step()
    return result


def _visual_bank(a, ds, w, device):
    if not a.visual_cache:
        return None
    cache = CachedVisualContext(a.visual_cache, world=w, device=device,
                                preload=getattr(a, "preload_visual_cache", None))
    check_cache_dataset(cache, ds)
    return cache


def _install_head(net, blob):
    cfg = {"variant": "main", **blob["config"]}
    if (blob.get("kind") != "joint" or cfg != asdict(net.cfg)
            or blob.get("meta", {}).get("variant", cfg["variant"]) != cfg["variant"]):
        raise ValueError("joint checkpoint kind or configuration mismatch")
    state = _canonical_state(blob["state"])
    if "arm_scale" in blob and not torch.equal(blob["arm_scale"].cpu(), state["arm_scale"].cpu()):
        raise ValueError("joint checkpoint has inconsistent arm scale")
    net.load_state_dict(state, strict=True)
    if not (torch.isfinite(net.arm_scale).all() and (net.arm_scale > 0).all()):
        raise ValueError("invalid saved arm scale")


def _emit(event):
    print(json.dumps(event, ensure_ascii=False, allow_nan=False), flush=True)


def _training_stage(a, ds, device, stage):
    from exwm_joint.foundation import state

    stage_started = time.perf_counter()
    if ds.split != "train":
        raise ValueError("training requires the train fold; use eval_fast to score the val fold")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    _configure_precision(a.precision)
    if a.fused_adamw and device.type != "cuda":
        raise ValueError("--fused-adamw requires CUDA")
    _seed(a.seed)
    manifest_path = Path(a.batch_manifest) if a.batch_manifest else out / "batch_manifest.json"
    manifest = _manifest(ds, manifest_path, a.seed, a.steps, a.batch_size, a.short_period,
                         allow_repeat_parents=a.allow_repeat_parents,
                         switch_oversample=a.switch_oversample)
    val = (LiberoDataset(ds.folder, split="val", lag=ds.lag, verify_sha=False)
           if a.val_every or a.val_full_h8 else None)
    resume = _load(a.resume, require_sha=True) if a.resume else None
    init_dynamics = _load(a.init_dynamics, require_sha=True) if getattr(a, "init_dynamics", None) else None
    if init_dynamics is not None and (stage != "dynamics" or resume is not None or init_dynamics.get("kind") != "dynamics"):
        raise ValueError("--init-dynamics requires dynamics stage and cannot be combined with --resume")
    geom_sha = sha256_file(a.geometry) if a.geometry else None
    if (init_dynamics is not None and geom_sha is not None
            and init_dynamics.get("meta", {}).get("geometry_sha256") != geom_sha):
        raise ValueError("--init-dynamics and --geometry must share the original geometry checkpoint")
    dyn_sha = sha256_file(a.dynamics) if a.dynamics else None
    dataset_sha = sha256_file(ds.folder / "manifest.json")
    bank = visual = words = net = None

    if stage == "geometry":
        w = _world(ds, device, seed=a.seed, visual_cached=bool(a.visual_cache), blob=resume)
        _prepare_geometry(w)
        visual = _visual_bank(a, ds, w, device)
        target = w
        run = partial(_geometry_terms, w, device=device, visual=visual,
                      geom_overlap_weight=a.geom_overlap_weight,
                      geom_mass_weight=a.geom_mass_weight,
                      geom_target_entity_mass=a.geom_target_entity_mass)
        amp = (w.encoder.visual.local, w.encoder.visual.fusion)
        compile_module = w.encoder.visual.fusion
    elif stage == "dynamics":
        source = resume or init_dynamics
        bank = _root_bank(ds, device, a.root_cache, geometry=a.geometry, dynamics_blob=source)
        w = _world(ds, device, a.geometry, roots_only=bank is not None, blob=source)
        _prepare_dynamics(w)
        target = w.predictor
        run = partial(_dynamics_terms, w, device=device, bank=bank,
                      dyn_entity_fix=a.dyn_entity_fix or "none",
                      dyn_inactive_bias=-6.0 if a.dyn_inactive_bias is None else a.dyn_inactive_bias,
                      dyn_self_bias=0.0 if a.dyn_self_bias is None else a.dyn_self_bias,
                      dyn_exist_thresh=.15 if a.dyn_exist_thresh is None else a.dyn_exist_thresh,
                      dyn_decorr_weight=a.dyn_decorr_weight)
        amp = (w.predictor.blocks,)
        compile_module = w.predictor
    else:
        dyn = _load(a.dynamics)
        saved_dyn_fix = dyn.get("meta", {}).get("dyn_entity_fix", {})
        if a.dyn_entity_fix is None:
            a.dyn_entity_fix = saved_dyn_fix.get("mode", "none")
        if a.dyn_inactive_bias is None:
            a.dyn_inactive_bias = saved_dyn_fix.get("inactive_bias", -6.0)
        if a.dyn_self_bias is None:
            a.dyn_self_bias = saved_dyn_fix.get("self_bias", 0.0)
        if a.dyn_exist_thresh is None:
            a.dyn_exist_thresh = saved_dyn_fix.get("exist_thresh", .15)
        bank = _root_bank(ds, device, a.root_cache, geometry=a.geometry, dynamics_blob=dyn)
        w = (_cached_predictor(ds, device, a.dynamics, dyn) if bank is not None
             else _world(ds, device, blob=dyn))
        if hasattr(w, "requires_grad_"):
            w.eval().requires_grad_(False)
        words = TaskTable(ds, a.text_dir, device)
        net = target = _make_joint(w, ds, device, a.mode, words, a.seed, a.variant)
        net._joint_entity_fix = {"mode": a.joint_entity_fix, "exist_thresh": a.joint_exist_thresh,
                                 "keep_topk": a.joint_keep_topk}
        net._dyn_entity_fix = {"mode": a.dyn_entity_fix or "none",
                               "inactive_bias": -6.0 if a.dyn_inactive_bias is None else a.dyn_inactive_bias,
                               "self_bias": 0.0 if a.dyn_self_bias is None else a.dyn_self_bias,
                               "exist_thresh": .15 if a.dyn_exist_thresh is None else a.dyn_exist_thresh}
        run = partial(_joint_terms, w, net, words, device=device, bank=bank,
                      joint_entity_fix=a.joint_entity_fix, joint_exist_thresh=a.joint_exist_thresh,
                      joint_keep_topk=a.joint_keep_topk,
                      dyn_entity_fix=a.dyn_entity_fix, dyn_inactive_bias=a.dyn_inactive_bias,
                      dyn_self_bias=a.dyn_self_bias, dyn_exist_thresh=a.dyn_exist_thresh,
                      jaw_loss_weight=a.jaw_loss_weight,
                      switch_jaw_weight=a.switch_jaw_weight, exec_prefix_k=a.exec_prefix_k,
                      exec_prefix_weight=a.exec_prefix_weight,
                      hist_drop_prob=a.hist_drop_prob, hist_drop_mode=a.hist_drop_mode,
                      root_noise_std=a.root_noise_std)
        amp = (net.blocks, net.to_z, net.text, net.time, net.action_embed, net.read, net.drive, net.physics.blocks)
        compile_module = net

    if bank is not None:
        for fold in (ds, val):
            if fold is not None:
                bank.bind(fold, with_history=net is not None)

    params = [p for p in target.parameters() if p.requires_grad]
    ema_shadow = ({name: parameter.detach().clone() for name, parameter in target.named_parameters()
                   if parameter.requires_grad} if stage == "joint" and a.ema_decay > 0 else {})
    opt = _adamw(params, a.fused_adamw, a.lr, a.weight_decay)
    fd = fd_val = None
    if stage == "dynamics" and a.fd_data:
        fd = _FDTrainingData(a.fd_data, ds, bank, device, 0)
        if val is not None:
            fd_val = _FDTrainingData(a.fd_data, val, bank, device, 1)
    dyn_meta_cfg = {"mode": a.dyn_entity_fix or "none",
                    "inactive_bias": -6.0 if a.dyn_inactive_bias is None else a.dyn_inactive_bias,
                    "self_bias": 0.0 if a.dyn_self_bias is None else a.dyn_self_bias,
                    "exist_thresh": .15 if a.dyn_exist_thresh is None else a.dyn_exist_thresh}
    joint_meta_cfg = {"mode": a.joint_entity_fix, "exist_thresh": a.joint_exist_thresh,
                      "keep_topk": a.joint_keep_topk}
    meta = {
        "seed": a.seed, "world_seed": getattr(w, "seed", a.seed),
        "dataset_sha256": dataset_sha, "split": ds.split, "lag": ds.lag,
        "precision": a.precision, "fused_adamw": a.fused_adamw, "compile": a.compile,
        "steps": a.steps, "batch_size": a.batch_size, "batch_manifest_sha256": _json_digest(manifest),
        "variant": a.variant, "short_period": a.short_period, "compile_submodules": a.compile_submodules,
        "base_lr": a.lr, "weight_decay": a.weight_decay, "allow_repeat_parents": a.allow_repeat_parents,
        "lr_schedule": a.lr_schedule, "warmup_frac": a.warmup_frac if a.lr_schedule == "cosine" else .05,
        "min_lr": a.min_lr if a.lr_schedule == "cosine" else 3e-5,
        "geometry_sha256": geom_sha or (bank.manifest["geometry_ckpt_sha256"] if bank else None)
        or ((resume or init_dynamics or {}).get("meta", {}).get("geometry_sha256") if stage == "dynamics" else None),
        "dynamics_sha256": dyn_sha,
        "root_cache_sha256": bank.manifest["roots_sha256"] if bank else None,
        "visual_cache_hashes": visual.manifest["files"] if visual else None,
        "text_sha256": words.sha256 if words else None,
        "switch_oversample": a.switch_oversample,
        "dyn_entity_fix": dyn_meta_cfg,
        "joint_entity_fix": joint_meta_cfg,
        "dyn_decorr_weight": a.dyn_decorr_weight,
        "geom_overlap_weight": a.geom_overlap_weight, "geom_mass_weight": a.geom_mass_weight,
        "geom_target_entity_mass": a.geom_target_entity_mass,
        "hist_drop_prob": a.hist_drop_prob, "hist_drop_mode": a.hist_drop_mode,
        "root_noise_std": a.root_noise_std,
        "jaw_loss_weight": a.jaw_loss_weight, "switch_jaw_weight": a.switch_jaw_weight,
        "ema_decay": a.ema_decay, "exec_prefix_k": a.exec_prefix_k,
        "exec_prefix_weight": a.exec_prefix_weight,
    }
    meta.update(fd_data_sha256=fd.sha256 if fd is not None else None,
                fd_weight=a.fd_weight, fd_batch_size=a.fd_batch_size, fd_every=a.fd_every,
                fd_axes=a.fd_axes, fd_scale_m=a.fd_scale_m,
                fd_objects_weight=a.fd_objects_weight, fd_contact_weight=a.fd_contact_weight,
                fd_only_contact_same=a.fd_only_contact_same)
    init_sha = (sha256_file(a.init_dynamics) if init_dynamics
                else (resume or {}).get("meta", {}).get("init_dynamics_sha256"))
    if init_sha is not None:
        meta["init_dynamics_sha256"] = init_sha
    start = 0
    if resume is not None:
        if resume.get("kind") != stage or _resume_plan(resume["meta"]) != _resume_plan(meta):
            raise ValueError("cannot resume with a different stage, dataset, sampling plan or training configuration")
        if net is not None:
            _install_head(net, resume)
            if ema_shadow:
                saved_ema = resume.get("ema_state")
                if saved_ema is not None:
                    ema_shadow.update({key: value.to(device) for key, value in saved_ema.items()})
                else:
                    ema_shadow.update({name: parameter.detach().clone() for name, parameter
                                       in target.named_parameters() if name in ema_shadow})
        opt.load_state_dict(resume["optimizer"])
        start = int(resume["step"])
        _restore_rng(resume)
    elif init_dynamics is not None:
        # _world restored only the dynamics weights; deliberately keep a fresh optimizer and step counter.
        start = 0
    limit = a.steps if a.stop_at is None else a.stop_at
    if not 0 <= start < limit <= a.steps:
        raise ValueError("expected checkpoint step < --stop-at <= --steps")

    command_ticks = np.cumsum(
        [0] + [a.batch_size * draw["horizon"] if net is not None else 0 for draw in manifest["draws"][:a.steps]]
    )

    def metadata(step, lr):
        return {**meta, "lr": lr, "command_supervision_ticks_total": int(command_ticks[-1]),
                "command_supervision_ticks_seen": int(command_ticks[step])}

    log_path = out / "train_log.json"
    logs, events = [], []
    if start and log_path.exists():
        previous = json.loads(log_path.read_text(encoding="utf-8"))
        logs = [row for row in previous["logs"] if row["step"] <= start]
        events = previous.get("events", [])

    def emit(event):
        events.append(event)
        _emit(event)

    def write_log(step, lr):
        atomic_write_json(log_path, {"stage": stage, "mode": a.mode if net else None,
                                     "meta": metadata(step, lr), "logs": logs, "events": events})

    previous_timing = resume.get("last_train", {}) if resume else {}
    train_elapsed_s = previous_timing.get("train_elapsed_s", 0.0)
    total_offset_s = previous_timing.get("total_elapsed_s", 0.0)
    compile_warmup_s = previous_timing.get("compile_warmup_s", 0.0)
    timing_start_step = previous_timing.get("timing_start_step", start + 1)
    eager_forwards = []
    targeted = (_compile_submodules(w.predictor, net, eager_forwards=eager_forwards,
                                    compile_joint_blocks=(a.joint_entity_fix == "none"))
                if a.compile_submodules else nullcontext(()))
    if device.type == "cuda":
        torch.cuda.synchronize(device)  # Drain setup work before the first training segment.
    segment_started = time.perf_counter()
    warmed_horizons = set()
    fd_rng = np.random.default_rng(a.seed + 17001)
    if fd is not None and start:
        for prior_step in range(1, start + 1):
            if prior_step % a.fd_every == 0:
                fd_rng.choice(len(fd.rows), size=a.fd_batch_size, replace=len(fd.rows) < a.fd_batch_size)
                for _ in range(a.fd_batch_size):
                    fd_rng.choice(7, size=a.fd_axes, replace=False)

    def finish_segment():
        nonlocal train_elapsed_s
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - segment_started
        train_elapsed_s += elapsed
        return elapsed

    with _neural_amp(device, a.precision, amp), targeted as compiled_modules:
        compiler = CompileTrial(compile_module, a.compile, emit)
        if a.compile and resume is not None and resume.get("compile_status") == "fallback_eager":
            compiler.close()
            compiler.status = "fallback_eager"
        try:
            for index in range(start, limit):
                step = index + 1
                h = manifest["draws"][index]["horizon"]
                warmup_step = (bool(compiled_modules) or compiler.patch is not None) and h not in warmed_horizons
                if warmup_step and index != start:
                    finish_segment()
                    segment_started = time.perf_counter()
                _, rows = _draw(manifest, index)
                lr = _set_step_lr(opt, meta, step)
                def train_call():
                    terms = run(ds, h, rows)
                    if fd is not None and a.fd_weight > 0 and step % a.fd_every == 0:
                        from .entity_fix import patch_dynamics_entity_attn
                        with ExitStack() as fd_stack:
                            for module, forward in eager_forwards:
                                fd_stack.enter_context(patch.object(module, "forward", forward))
                            fd_stack.enter_context(patch_dynamics_entity_attn(
                                w.predictor, mode=dyn_meta_cfg["mode"],
                                inactive_bias=dyn_meta_cfg["inactive_bias"], self_bias=dyn_meta_cfg["self_bias"],
                                exist_thresh=dyn_meta_cfg["exist_thresh"]))
                            fd_raw, fd_cos = _fd_loss(w, fd, a.fd_batch_size, a.fd_axes, step,
                                fd_rng, scale_m=a.fd_scale_m,
                                objects_weight=a.fd_objects_weight, contact_weight=a.fd_contact_weight,
                                only_contact_same=a.fd_only_contact_same)
                        terms = {**terms, "fd_loss_raw": fd_raw.detach(), "fd_loss": fd_raw * a.fd_weight,
                                 "fd_cos": fd_cos.detach()}
                    return terms
                loss, terms, norm = _update(train_call, opt, params, device, compiler)
                if ema_shadow:
                    with torch.no_grad():
                        for name, parameter in target.named_parameters():
                            if name in ema_shadow:
                                ema_shadow[name].mul_(a.ema_decay).add_(parameter.detach(), alpha=1-a.ema_decay)
                log_step = step == 1 or step % a.log_every == 0 or step == limit
                val_step = bool(a.val_every and (step % a.val_every == 0 or step == limit))
                full_h8_step = a.val_full_h8 and (val_step or step == limit)
                save_step = step % a.save_every == 0 or step == limit
                timing_boundary = log_step or val_step or full_h8_step or save_step or warmup_step
                if timing_boundary:
                    elapsed = finish_segment()
                    if warmup_step:
                        # This is elapsed setup/first-update time for each compiled
                        # horizon, including the update itself, not compile-only time.
                        compile_warmup_s += elapsed
                        warmed_horizons.add(h)
                row = {"step": step, "horizon": h, "lr": lr,
                       "command_supervision_ticks_seen": int(command_ticks[step])}
                if log_step:
                    metrics = torch.stack([loss.float(), norm.detach().float(),
                                           *(value.detach().float() for value in terms.values())]).tolist()
                    row.update(loss=metrics[0], grad_norm=metrics[1])
                    row[f"train_{stage}"] = (metrics[0] if stage == "geometry"
                                            else dict(zip(terms, metrics[2:], strict=True)))
                    if stage != "geometry":
                        row.update(row[f"train_{stage}"])
                del loss, terms, norm
                if val_step or full_h8_step:
                    training = target.training
                    target.eval()
                    try:
                        with ExitStack() as stack:
                            for module, forward in eager_forwards:
                                stack.enter_context(patch.object(module, "forward", forward))
                            if val_step:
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
                                if fd_val is not None:
                                    row.update(_fd_validation(w, fd_val, a.batch_size, device,
                                                              eager_forwards, dyn_meta_cfg))
                            if full_h8_step:
                                row.update(_full_h8_validation(w, net, words, val, device, bank))
                                if ema_shadow:
                                    with _ema_weights(net, ema_shadow):
                                        row.update({"ema_" + key: value for key, value in
                                                    _full_h8_validation(w, net, words, val, device, bank).items()})
                    finally:
                        target.train(training)
                        if net is not None:
                            net.physics.eval()
                if timing_boundary:
                    row.update(train_elapsed_s=train_elapsed_s,
                               total_elapsed_s=total_offset_s + time.perf_counter() - stage_started,
                               compile_warmup_s=compile_warmup_s, timing_start_step=timing_start_step)
                if log_step or val_step or full_h8_step:
                    logs.append(row)
                    _emit(row)
                if save_step:
                    payload = {
                        "kind": stage, "step": step,
                        "state": _canonical_state(net.state_dict() if net else state(w)),
                        "optimizer": opt.state_dict(), "rng": _rng_state(), "meta": metadata(step, lr),
                        "dataset_sha256": dataset_sha, "batch_manifest": str(manifest_path.resolve()),
                        "last_train": row, "compile_status": "compiled_submodules" if compiled_modules else compiler.status,
                    }
                    if net is None:
                        payload.update(calibration=ds.manifest["calibration"], workspace_center=ds.center)
                    else:
                        payload.update(config=asdict(net.cfg), arm_scale=net.arm_scale)
                    name = a.mode if net else stage
                    digest = _atomic_save(out / f"{name}_{step}.pt", payload)
                    emit({"step": step, "checkpoint_sha256": digest})
                    if ema_shadow:
                        raw_state = payload["state"]
                        ema_state = OrderedDict((key, value.clone() if torch.is_tensor(value) else value)
                                                for key, value in raw_state.items())
                        for key, value in ema_shadow.items():
                            ema_state[key] = value.detach().clone()
                        ema_payload = {**payload, "state": ema_state, "raw_state": raw_state,
                                       "ema_state": {key: value.detach().clone() for key, value in ema_shadow.items()},
                                       "meta": {**payload["meta"], "weights": "ema"}}
                        ema_digest = _atomic_save(out / f"{name}_{step}_ema.pt", ema_payload)
                        emit({"step": step, "ema_checkpoint_sha256": ema_digest})
                if save_step or full_h8_step:
                    write_log(step, lr)
                if timing_boundary:
                    segment_started = time.perf_counter()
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
    if not gpus:
        raise ValueError("provide a nonempty list of CUDA devices")
    return gpus


def matrix(a):
    gpus = _gpu_list(a.gpus)
    out = Path(a.out)
    manifest = a.batch_manifest or str(out / "batch_manifest.json")
    ds = LiberoDataset(a.dataset, split=a.split)
    _manifest(ds, manifest, a.seed, a.steps, a.batch_size, a.short_period,
              allow_repeat_parents=a.allow_repeat_parents,
              switch_oversample=a.switch_oversample)
    modes = ("M10", "M11") if a.variant == "no_goal_gradient" else MODES
    pending, workers, codes = iter(modes), {}, {}
    try:
        while len(codes) < len(modes):
            for slot, gpu in enumerate(gpus):
                if slot in workers:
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
                            "seed", "steps", "batch_size", "split", "save_every", "val_every", "log_every",
                            "stop_at", "variant", "lr", "weight_decay", "lr_schedule", "warmup_frac",
                            "min_lr", "short_period", "dyn_entity_fix", "dyn_inactive_bias", "dyn_self_bias",
                            "dyn_exist_thresh", "dyn_decorr_weight", "geom_overlap_weight", "geom_mass_weight",
                            "geom_target_entity_mass", "joint_entity_fix", "joint_exist_thresh", "joint_keep_topk",
                            "hist_drop_prob", "hist_drop_mode", "root_noise_std", "switch_oversample",
                            "jaw_loss_weight", "switch_jaw_weight", "ema_decay", "exec_prefix_k",
                            "exec_prefix_weight"):
                    value = getattr(a, key)
                    if value is not None:
                        cmd.extend(("--" + key.replace("_", "-"), str(value)))
                for key in ("compile", "compile_submodules", "fused_adamw", "allow_repeat_parents", "val_full_h8"):
                    if getattr(a, key):
                        cmd.append("--" + key.replace("_", "-"))
                if a.resume:
                    # Each worker must resume its own head, never another arm's optimizer.
                    source = Path(a.resume) / mode
                    candidates = list(source.glob(f"{mode}_*.pt"))
                    if not candidates:
                        raise ValueError(f"no checkpoint to resume in {source}")
                    cmd.extend(("--resume", str(max(candidates, key=lambda p: int(p.stem.split("_")[-1])))))
                env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
                with (dest / "train.log").open("ab" if a.resume else "wb") as log:
                    proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
                workers[slot] = mode, proc
            for slot, (mode, proc) in list(workers.items()):
                code = proc.poll()
                if code is not None:
                    codes[mode] = code
                    del workers[slot]
            if workers:
                time.sleep(0.2)
    finally:
        for _, proc in workers.values():
            if proc.poll() is None:
                proc.terminate()
        for _, proc in workers.values():
            proc.wait()
    result = {"modes": modes, "returncodes": codes, "batch_manifest": manifest}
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
    p.add_argument("--preload-visual-cache", action=argparse.BooleanOptionalAction, default=None,
                   help="preload visual features to RAM (default: automatically for caches up to 1 GiB)")
    p.add_argument("--mode", choices=MODES, default="M00")
    p.add_argument("--variant", choices=VARIANTS, default="main")
    p.add_argument("--lr", type=float, default=_TRAIN_DEFAULTS["base_lr"])
    p.add_argument("--weight-decay", type=float, default=_TRAIN_DEFAULTS["weight_decay"])
    p.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant")
    p.add_argument("--warmup-frac", type=float, default=.05)
    p.add_argument("--min-lr", type=float, default=3e-5)
    p.add_argument("--dyn-entity-fix", choices=("none", "exist_soft", "exist_hard"), default=None)
    p.add_argument("--dyn-inactive-bias", type=float, default=None)
    p.add_argument("--dyn-self-bias", type=float, default=None)
    p.add_argument("--dyn-exist-thresh", type=float, default=None)
    p.add_argument("--dyn-decorr-weight", type=float, default=0.0)
    p.add_argument("--geom-overlap-weight", type=float, default=0.0)
    p.add_argument("--geom-mass-weight", type=float, default=0.0)
    p.add_argument("--geom-target-entity-mass", type=float, default=.25)
    p.add_argument("--joint-entity-fix", choices=("none", "exist_mask"), default="none")
    p.add_argument("--joint-exist-thresh", type=float, default=.15)
    p.add_argument("--joint-keep-topk", type=int, default=3)
    p.add_argument("--hist-drop-prob", type=float, default=0.0)
    p.add_argument("--hist-drop-mode", choices=("dup_root", "empty", "mixed"), default="dup_root")
    p.add_argument("--root-noise-std", type=float, default=0.0)
    p.add_argument("--switch-oversample", type=float, default=1.0)
    p.add_argument("--jaw-loss-weight", type=float, default=1.0)
    p.add_argument("--switch-jaw-weight", type=float, default=0.0)
    p.add_argument("--ema-decay", type=float, default=0.0)
    p.add_argument("--exec-prefix-k", type=int, default=0)
    p.add_argument("--exec-prefix-weight", type=float, default=1.0)
    p.add_argument("--short-period", type=int, default=4, help="draw H2 every N steps; draw H8 otherwise")
    p.add_argument("--batch-manifest")
    p.add_argument("--text-dir")
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--allow-repeat-parents", action="store_true",
                   help="sample windows instead of distinct mother groups; replace only after exhausting the pool")
    p.add_argument("--val-every", type=int, default=100, help="validation interval; 0 disables periodic validation")
    p.add_argument("--val-full-h8", action="store_true",
                   help="also score all validation H8 windows at each validation point and the final step (joint only)")
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--resume", help="checkpoint; for joint-matrix, directory containing the four mode folders")
    p.add_argument("--init-dynamics", help="initialize dynamics weights with a fresh optimizer and step counter")
    p.add_argument("--fd-data", type=Path, help="finite-difference pair directory (dynamics stage only)")
    p.add_argument("--fd-weight", type=float, default=0.0)
    p.add_argument("--fd-batch-size", type=int, default=4)
    p.add_argument("--fd-every", type=int, default=1)
    p.add_argument("--fd-axes", type=int, default=7)
    p.add_argument("--fd-scale-m", type=float, default=.01)
    p.add_argument("--fd-objects-weight", type=float, default=1.0)
    p.add_argument("--fd-contact-weight", type=float, default=1.0)
    p.add_argument("--fd-only-contact-same", action="store_true")
    p.add_argument("--stop-at", type=int)
    p.add_argument("--seed", type=int, default=71)
    p.add_argument("--precision", choices=("fp32", "tf32", "bf16"), default="fp32")
    p.add_argument("--fused-adamw", action="store_true")
    compile_group = p.add_mutually_exclusive_group()
    compile_group.add_argument("--compile", action="store_true", help="legacy coarse compilation")
    compile_group.add_argument("--compile-submodules", action="store_true",
                               help="compile the tensor blocks for dynamics or joint training")
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--gpus", default="0", help="CUDA worker list for joint-matrix; repeats share a GPU")
    p.add_argument("--split", choices=("train",), default="train")
    return p


def main():
    p = parser()
    a = p.parse_args()
    if min(a.steps, a.batch_size, a.save_every, a.log_every) <= 0 or min(a.val_every, a.seed) < 0:
        p.error("invalid training count or seed")
    if a.short_period < 1:
        p.error("--short-period must be positive")
    nonnegative = (a.dyn_decorr_weight, a.geom_overlap_weight, a.geom_mass_weight,
                  a.switch_jaw_weight, a.root_noise_std, a.ema_decay)
    if (not all(math.isfinite(x) and x >= 0 for x in nonnegative)
            or not 0 <= a.hist_drop_prob <= 1 or a.joint_keep_topk < 0
            or a.exec_prefix_k < 0 or not math.isfinite(a.exec_prefix_weight) or a.exec_prefix_weight < 1
            or a.ema_decay >= 1 or not math.isfinite(a.switch_oversample) or a.switch_oversample < 1
            or not math.isfinite(a.jaw_loss_weight) or a.jaw_loss_weight < 0
            or not 0 <= a.joint_exist_thresh <= 1
            or (a.dyn_exist_thresh is not None and not 0 <= a.dyn_exist_thresh <= 1)
            or (a.dyn_inactive_bias is not None and not math.isfinite(a.dyn_inactive_bias))
            or (a.dyn_self_bias is not None and not math.isfinite(a.dyn_self_bias))
            or not 0 <= a.geom_target_entity_mass <= 1):
        p.error("invalid entity, cold-start, switch, EMA or prefix configuration")
    if not (math.isfinite(a.lr) and a.lr >= 0 and math.isfinite(a.weight_decay) and a.weight_decay >= 0):
        p.error("--lr and --weight-decay must be finite and nonnegative")
    if a.lr_schedule == "cosine" and not (0 <= a.warmup_frac < 1 and 0 <= a.min_lr <= a.lr):
        p.error(f"cosine needs 0 <= --warmup-frac < 1 and 0 <= --min-lr <= {a.lr}")
    if a.val_full_h8 and not a.stage.startswith("joint"):
        p.error("--val-full-h8 applies to joint stages")
    if a.variant != "main" and not a.stage.startswith("joint"):
        p.error("--variant applies to joint stages")
    if a.stage == "joint" and a.variant == "no_goal_gradient" and a.mode not in ("M10", "M11"):
        p.error("no_goal_gradient requires M10 or M11")
    if a.compile_submodules and a.stage == "geometry":
        p.error("--compile-submodules applies to dynamics and joint stages")
    if a.stop_at is not None and not 0 < a.stop_at <= a.steps:
        p.error("--stop-at must be in 1..--steps")
    if a.stage == "dynamics" and not (a.geometry or a.resume):
        if not a.init_dynamics:
            p.error("dynamics requires --geometry, --resume or --init-dynamics")
    if (not math.isfinite(a.fd_weight) or a.fd_weight < 0 or a.fd_batch_size < 1 or a.fd_every < 1
            or not 1 <= a.fd_axes <= 7 or not math.isfinite(a.fd_scale_m) or a.fd_scale_m <= 0
            or not math.isfinite(a.fd_objects_weight) or a.fd_objects_weight < 0
            or not math.isfinite(a.fd_contact_weight) or a.fd_contact_weight < 0):
        p.error("invalid FD configuration")
    if a.fd_weight > 0 and (a.fd_data is None or not a.root_cache):
        p.error("--fd-weight > 0 requires --fd-data and --root-cache")
    if a.fd_data is not None and not a.root_cache:
        p.error("--fd-data requires --root-cache for H0 model-slot binding")
    if a.fd_data and a.stage != "dynamics":
        p.error("--fd-data applies only to dynamics")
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
