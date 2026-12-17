"""Frozen visual and root caches for the EX-WM TCC adapter.

The cache format deliberately contains tensors and JSON metadata only.  No
pickle of an upstream EX-WM object is written; roots are reconstructed from
the public dataclasses at load time.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from contextlib import ExitStack
from dataclasses import fields, replace
from functools import lru_cache
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import torch

from . import atomic_write_json, sha256_file
from .dataset import LiberoDataset


@lru_cache(maxsize=1)
def _ref_imports():
    from exwm_core.bridge.build import Chain
    from exwm_core.bridge.routes import observed
    from exwm_core.model.decoder import RootSnapshot, SampleKey
    from exwm_core.model.latent_formation import DynamicState, RootConditions, StructuredLatent
    from exwm_core.model.predictor import StepRoot
    from exwm_joint.data import FutureTeacher
    return Chain, observed, RootSnapshot, SampleKey, DynamicState, RootConditions, StructuredLatent, StepRoot, FutureTeacher


def _sha(path: Path) -> str:
    return sha256_file(path)


def _dataset_sha(folder: Path) -> str:
    p = folder / "manifest.json"
    return _sha(p)


def _atomic_torch(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(value, tmp)
    os.replace(tmp, path)


def _device(gpu: int | str | None = None) -> torch.device:
    if torch.cuda.is_available():
        return torch.device(f"cuda:{gpu if gpu is not None else 0}")
    return torch.device("cpu")


def chunked_wan(forward, frames, *, modality, frame_valid, point_valid=None):
    """Bound frozen VAE activation memory independently of observation batch size."""
    size = frames.shape[:3]
    flat = frames.flatten(0, 2)
    masks = frame_valid.reshape(-1)
    points = None if point_valid is None else point_valid.flatten(0, 2)
    chunks = []
    for start in range(0, len(flat), 16):
        sl = slice(start, start + 16)
        chunks.append(forward(
            flat[sl, None, None], modality=modality, frame_valid=masks[sl, None, None],
            point_valid=None if points is None else points[sl, None, None],
        )[:, 0, 0])
    return torch.cat(chunks).unflatten(0, size)


def check_cache_dataset(cache, ds):
    if cache.manifest["dataset_manifest_sha256"] != _dataset_sha(ds.folder):
        raise ValueError("cache and dataset manifest do not match")


def build_visual_cache(dataset_dir, out_dir, *, gpus=(4,), batch_size=64, dtype="float16", seed=71):
    """Encode each RGB frame exactly once and write a hash-addressed cache."""
    from .train_fast import _configure_precision

    _configure_precision("fp32")
    if batch_size < 1:
        raise ValueError("batch size must be positive")
    folder, out = Path(dataset_dir).resolve(), Path(out_dir).resolve()
    ds = LiberoDataset(folder, split="train", verify_sha=True, preload_rgb=False)
    rgb = np.load(folder / "rgb.npy", mmap_mode="r")
    n = int(rgb.shape[0])
    if rgb.ndim != 5 or rgb.shape[1:3] != (2, 3):
        raise ValueError(f"rgb.npy must be [N,2,3,H,W], got {rgb.shape}")
    Chain, _, *_ = _ref_imports()
    dev = _device((tuple(gpus) or (0,))[0])
    torch.manual_seed(seed)
    world = Chain(seed, fit_view=True).to(dev).eval()
    np_dtype = np.float16 if dtype in ("float16", "fp16") else np.float32
    # Probe dimensions with one frame, then use memory mapped output arrays.
    with torch.no_grad():
        x = torch.from_numpy(rgb[:1].copy()).to(dev)
        x = x[:, None]
        dino = world.encoder.visual.dino(x)
        wan = world.encoder.visual.wan(x, modality="rgb", frame_valid=torch.ones((1, 1, 2), dtype=torch.bool, device=dev))
    dpath, wpath = out / "dino.npy", out / "wan_rgb.npy"
    out.mkdir(parents=True, exist_ok=True)
    dm = np.lib.format.open_memmap(dpath, mode="w+", dtype=np_dtype, shape=(n, 2, *dino.shape[3:]))
    wm = np.lib.format.open_memmap(wpath, mode="w+", dtype=np_dtype, shape=(n, 2, *wan.shape[3:]))
    for start in range(0, n, max(1, int(batch_size))):
        ids = np.arange(start, min(start + int(batch_size), n))
        frames = torch.from_numpy(np.ascontiguousarray(rgb[ids])).to(dev)[:, None]
        valid = torch.ones((len(ids), 1, 2), dtype=torch.bool, device=dev)
        with torch.no_grad():
            a = world.encoder.visual.dino(frames).squeeze(1).detach().cpu().numpy()
            b = chunked_wan(world.encoder.visual.wan, frames, modality="rgb",
                            frame_valid=valid).squeeze(1).detach().cpu().numpy()
        dm[ids] = a.astype(np_dtype, copy=False); wm[ids] = b.astype(np_dtype, copy=False)
    dm.flush(); wm.flush()
    manifest = {"schema_version": "exwm-tcc-visual-v1", "dataset_manifest_sha256": _dataset_sha(folder),
                "dtype": str(np.dtype(np_dtype)), "n_frames": n,
                "files": {"dino.npy": _sha(dpath), "wan_rgb.npy": _sha(wpath)}}
    manifest["dino_sha256"], manifest["wan_sha256"] = manifest["files"]["dino.npy"], manifest["files"]["wan_rgb.npy"]
    atomic_write_json(out / "manifest.json", manifest)
    return manifest


class CachedVisualContext:
    """Temporarily replace only frozen DINO/Wan calls while retaining trainable paths."""
    def __init__(self, cache_dir, anchors_or_world=None, *, anchors=None, device="cpu",
                 preload_to_gpu=False, world=None):
        if hasattr(anchors_or_world, "encoder"):
            world = anchors_or_world
        elif anchors is None:
            anchors = anchors_or_world
        self.cache_dir = Path(cache_dir); self.anchors = anchors
        m = json.loads((self.cache_dir / "manifest.json").read_text())
        for name, digest in m.get("files", {}).items():
            if _sha(self.cache_dir / name) != digest: raise ValueError(f"visual cache hash mismatch: {name}")
        self.manifest = m
        self.device = torch.device(device)
        def load(name):
            array = np.load(self.cache_dir / name, mmap_mode=None if preload_to_gpu else "r")
            return torch.from_numpy(array).to(self.device) if preload_to_gpu else array
        self.dino, self.wan_rgb = load("dino.npy"), load("wan_rgb.npy")
        self._stack = None
        self._visual = getattr(getattr(world, "encoder", None), "visual", None)

    def _feature(self, table, rgb):
        if self.anchors is None: raise ValueError("CachedVisualContext requires anchors [B,4]")
        ids = torch.as_tensor(self.anchors, dtype=torch.long, device="cpu")
        if ids.ndim == 1: ids = ids[:, None]
        if ids.shape != rgb.shape[:2]: raise ValueError("anchor/time shape mismatch")
        if (ids < 0).any() or (ids >= len(table)).any(): raise ValueError("anchor out of cache bounds")
        if torch.is_tensor(table):
            values = table[ids.to(table.device)]
        else:
            values = torch.from_numpy(table[ids.numpy()])
        return values.to(device=rgb.device, dtype=torch.float32)

    def _dino(self, rgb):
        return self._feature(self.dino, rgb)

    def _wan(self, frames, *, modality, frame_valid, point_valid=None):
        if modality != "rgb" or point_valid is not None:
            raise ValueError("LIBERO visual cache contains RGB features only")
        return self._feature(self.wan_rgb, frames).masked_fill(
            ~frame_valid[..., None, None, None], 0
        )

    def __enter__(self):
        if self._visual is None: raise RuntimeError("bind() or world= is required before entering")
        if self._stack is not None: raise RuntimeError("visual cache context is already active")
        with ExitStack() as stack:
            stack.enter_context(patch.object(self._visual.dino, "forward", self._dino))
            stack.enter_context(patch.object(self._visual.wan, "forward", self._wan))
            self._stack = stack.pop_all()
        return self

    def bind(self, visual): self._visual = visual; return self
    def __exit__(self, *exc):
        self._stack.close()
        self._stack = None


def _key_dict(k):
    return {f.name: (list(getattr(k, f.name)) if isinstance(getattr(k, f.name), tuple) else getattr(k, f.name)) for f in fields(k)}


def _pack_root(root):
    return {"latent.values": root.latent.values.detach().cpu(), "rotation_ok": root.rotation_ok.detach().cpu(),
            **{f"state.{f.name}": getattr(root.state, f.name).detach().cpu() for f in fields(root.state)},
            **{f"fixed.{f.name}": getattr(root.snapshot.fixed, f.name).detach().cpu() for f in fields(root.snapshot.fixed) if torch.is_tensor(getattr(root.snapshot.fixed, f.name))},
            "keys": [_key_dict(k) for k in root.snapshot.keys],
            "reference_frame": root.latent.reference_frame, "interface": root.latent.interface,
            "fixed.reference_frame": root.snapshot.fixed.reference_frame, "fixed.interface": root.snapshot.fixed.interface}


def _unpack_roots(blob, indices, device, keys=None):
    _, _, RootSnapshot, SampleKey, DynamicState, RootConditions, StructuredLatent, StepRoot, _ = _ref_imports()
    index = torch.as_tensor(indices, dtype=torch.long, device=device)
    def t(name): return blob[name].index_select(0, index)
    latent = StructuredLatent(t("latent.values"), blob["reference_frame"], blob["interface"])
    state = DynamicState(*(t(f"state.{f.name}") for f in fields(DynamicState)))
    fixed_vals = {f.name: (t(f"fixed.{f.name}") if torch.is_tensor(blob.get(f"fixed.{f.name}")) else blob.get(f"fixed.{f.name}")) for f in fields(RootConditions)}
    # Dataclass field defaults are not exposed on the class; strings are metadata.
    fixed_vals.update(reference_frame=blob["fixed.reference_frame"], interface=blob["fixed.interface"])
    fixed = RootConditions(**fixed_vals)
    if keys is None:
        keys = tuple(SampleKey(**{k: tuple(v) if k == "view_ids" else v for k, v in blob["keys"][i].items()}) for i in indices)
    return StepRoot(latent, state, RootSnapshot(fixed, keys), t("rotation_ok"))


def build_root_cache(dataset_dir, geometry_ckpt_path, out_dir, *, visual_cache_dir=None, gpus=(4,), batch_size=32):
    """Encode all unique train/validation root frames with a frozen geometry world."""
    from .train_fast import _configure_precision, _world

    folder, out = Path(dataset_dir).resolve(), Path(out_dir).resolve(); out.mkdir(parents=True, exist_ok=True)
    ds = LiberoDataset(folder, split="train", verify_sha=True)
    _, observed, _, SampleKey, *_ = _ref_imports()
    dev = _device((tuple(gpus) or (0,))[0])
    _configure_precision("fp32")
    world = _world(ds, dev, geometry_ckpt_path, visual_cached=bool(visual_cache_dir))
    visual = None
    if visual_cache_dir:
        visual = CachedVisualContext(visual_cache_dir, world=world, device=dev)
        check_cache_dataset(visual, ds)
    ids = set()
    for split in ("train", "val"):
        x = LiberoDataset(folder, split=split, verify_sha=False)
        for h in (2, 8):
            rows = x.pools[h]
            w = x.windows
            for col in ("root_frame_idx", "prev_frame_idx"):
                if col in w: ids.update(int(i) for i in w[col][rows] if int(i) >= 0)
            for end in {2, h}:
                ids.update(map(int, w["post_frame_idx"][rows, end - 1]))
    frame_ids = np.array(sorted(ids), dtype=np.int64); chunks=[]
    if batch_size < 1 or not len(frame_ids) or frame_ids[0] < 0:
        raise ValueError("no legal root frames or invalid batch size")
    for start in range(0, len(frame_ids), batch_size):
        f = frame_ids[start:start+batch_size]
        keys = []
        for i in f:
            episode = ds.manifest["episodes"][int(ds.frames["episode_idx"][i])]
            keys.append(SampleKey(
                episode["parent_id"], 0, f'{episode["episode_uid"]}@{ds.frames["step_in_ep"][i]}',
                "observed", 0, "D293_OSC", "world", (0, 1), "LIBERO_Spatial_v1",
            ))
        with torch.no_grad(), ExitStack() as stack:
            if visual is not None:
                visual.anchors = f[:, None] + np.array([-16, -6, -2, 0])
                stack.enter_context(visual)
            _, root, _ = observed(world, ds.bank.window(f, dev), tuple(keys), decode=False)
            root = ds.bank.calibrate(root)
        chunks.append(_pack_root(root))
    if not chunks: raise ValueError("no legal root frames found")
    # Concatenate tensor fields; metadata is common for all rows.
    blob = {k: (torch.cat([c[k] for c in chunks], 0) if torch.is_tensor(chunks[0].get(k)) else chunks[0].get(k)) for k in chunks[0]}
    blob["keys"] = sum((c["keys"] for c in chunks), [])
    blob["frame_ids"] = frame_ids
    blob["schema"] = {"version": "exwm-tcc-root-v1", "fields": [k for k,v in blob.items() if torch.is_tensor(v)]}
    roots_path = out / "roots.pt"; _atomic_torch(roots_path, blob)
    manifest = {"schema_version": "exwm-tcc-root-v1", "geometry_ckpt_sha256": _sha(Path(geometry_ckpt_path)),
                "dataset_manifest_sha256": _dataset_sha(folder), "calibration_hash": hashlib.sha256(json.dumps(ds.manifest["calibration"], sort_keys=True).encode()).hexdigest(),
                "n_unique_frames": len(frame_ids), "dtype": str(blob["latent.values"].dtype),
                "visual_cache": None if visual is None else visual.manifest["files"],
                "roots_sha256": _sha(roots_path)}
    atomic_write_json(out / "manifest.json", manifest); return manifest


class CachedRootBank:
    def __init__(self, cache_dir, device="cuda"):
        self.cache_dir = Path(cache_dir); self.device = torch.device(device if device != "cuda" or torch.cuda.is_available() else "cpu")
        self.manifest = json.loads((self.cache_dir / "manifest.json").read_text())
        if _sha(self.cache_dir / "roots.pt") != self.manifest["roots_sha256"]: raise ValueError("root cache hash mismatch")
        self.blob = torch.load(self.cache_dir / "roots.pt", map_location="cpu", weights_only=False)
        self.frame_to_pos = {int(f): i for i, f in enumerate(self.blob["frame_ids"])}
        self.blob = {k: (v.to(self.device) if torch.is_tensor(v) else v) for k,v in self.blob.items()}

    def gather_root(self, frame_ids, keys=None):
        ids = [int(x) for x in torch.as_tensor(frame_ids).flatten().tolist()]
        try: pos = [self.frame_to_pos[x] for x in ids]
        except KeyError as e: raise KeyError(f"frame is absent from root cache: {e.args[0]}")
        if keys is not None:
            keys = tuple(keys)
            if len(keys) != len(pos):
                raise ValueError("key count does not match frame count")
            cached_keys = self.blob["keys"]
            for p_idx, req in zip(pos, keys, strict=True):
                ck = cached_keys[p_idx]
                if (
                    ck["parent"] != req.parent
                    or ck["root"] != req.root
                    or ck["interface"] != req.interface
                    or ck["reference_frame"] != req.reference_frame
                ):
                    raise ValueError(f"root cache key identity mismatch: cached={ck} requested={req}")
        return _unpack_roots(self.blob, pos, self.device, keys)

    def gather_future(self, dataset, h, k, records):
        from exwm_joint.data import FutureTeacher
        rows = np.asarray(k, dtype=np.int64); out={}
        cached_keys = self.blob["keys"]
        root_frames = dataset.windows["root_frame_idx"][rows]
        ep_ids = dataset.frames["episode_idx"]
        ticks = dataset.frames["step_in_ep"]
        for end in sorted({2, int(h)}):
            ids = dataset.windows["post_frame_idx"][rows, end-1]
            pos = [self.frame_to_pos[int(i)] for i in ids]
            for bi, (rf, pf, p_idx) in enumerate(zip(root_frames, ids, pos, strict=True)):
                if int(ep_ids[pf]) != int(ep_ids[rf]) or int(ticks[pf]) != int(ticks[rf]) + end:
                    raise ValueError(f"future endpoint frame mismatch at batch {bi}, end={end}")
                ck = cached_keys[p_idx]
                obs_k = records.observed[bi]
                expected_root = f"{obs_k.root.rsplit('@', 1)[0]}@{int(ticks[pf])}"
                if (
                    ck["parent"] != obs_k.parent
                    or ck["root"] != expected_root
                    or ck["interface"] != obs_k.interface
                    or ck["reference_frame"] != obs_k.reference_frame
                ):
                    raise ValueError(f"future teacher cache identity mismatch: cached={ck} expected_parent={obs_k.parent} expected_root={expected_root}")
            index = torch.tensor(pos, device=self.device)
            values = self.blob["latent.values"][:, :8].index_select(0, index)
            out[end] = FutureTeacher(records.keys[end-1], values)
        return out


def cached_batch(bank, ds, h, rows, *, with_history=True):
    rows = np.asarray(rows, dtype=np.int64)
    records = ds.records(h, rows).to(bank.device)
    frames = ds.windows["root_frame_idx"][rows]
    root = bank.gather_root(frames, records.observed)
    history = ()
    if with_history and ds.lag:
        prev = frames - ds.lag
        if ds.lag == 2 and "prev_frame_idx" in ds.windows:
            if not np.array_equal(prev, ds.windows["prev_frame_idx"][rows]):
                raise ValueError("lag=2 predecessor does not match the replay manifest")
        ticks = ds.frames["step_in_ep"]
        episodes = ds.frames["episode_idx"]
        if (prev < 0).any() or not (
            (episodes[prev] == episodes[frames]) & (ticks[prev] == ticks[frames] - ds.lag)
        ).all():
            raise ValueError("predecessor is outside the observation episode")
        keys = tuple(replace(key, root=f"{key.root.rsplit('@', 1)[0]}@{ticks[i]}")
                     for key, i in zip(records.observed, prev, strict=True))
        history = (bank.gather_root(prev, keys),)
    return root, history, records, bank.gather_future(ds, h, rows, records)


def verify_visual_cache_equivalence(dataset_dir, cache_dir, device="cuda", n_samples=16):
    from .train_fast import _configure_precision, _world

    ds = LiberoDataset(dataset_dir, split="train")
    rows = ds.pools[8]
    pick = np.random.default_rng(71).choice(rows, size=min(n_samples, len(rows)), replace=False)
    dev = torch.device(device)
    _configure_precision("fp32")
    world = _world(ds, dev)
    vc = CachedVisualContext(cache_dir, ds.get_window_frame_ids(pick), device=dev, world=world)
    check_cache_dataset(vc, ds)
    with torch.no_grad():
        x=ds.bank.window(ds.windows["root_frame_idx"][pick],dev); a=world.encode(x).latent.values
        with vc: b=world.encode(x).latent.values
    diff=(a-b).abs(); return {"max_abs":float(diff.max()), "relative":float(diff.max()/(a.abs().max()+1e-8)), "n_samples":len(pick)}


@torch.no_grad()
def verify_root_cache_equivalence(dataset_dir, geometry_ckpt_path, root_cache_dir, device="cuda",
                                  n_samples=16, *, dataset=None, world=None, bank=None, rows=None, horizon=8):
    from .train_fast import _configure_precision, _world

    ds = dataset or LiberoDataset(dataset_dir, split="train")
    rows = ds.pools[horizon][:n_samples] if rows is None else rows
    _configure_precision("fp32")
    world = world if world is not None else _world(ds, device, geometry_ckpt_path)
    bank = bank if bank is not None else CachedRootBank(root_cache_dir, device)
    check_cache_dataset(bank, ds)
    if bank.manifest["geometry_ckpt_sha256"] != _sha(Path(geometry_ckpt_path)):
        raise ValueError("root cache was built from a different geometry checkpoint")
    online, past, _, teachers = ds.batch(world, horizon, rows, device)
    cached, cached_past, _, cached_teachers = cached_batch(bank, ds, horizon, rows)

    def error(a, b):
        if a.dtype == torch.bool:
            return (a != b).float().max()
        return (a - b).abs().max()

    vals = []
    for a, b in zip((online, *past), (cached, *cached_past), strict=True):
        if a.snapshot.keys != b.snapshot.keys:
            raise ValueError("root cache sample identities differ")
        vals.extend((error(a.latent.values, b.latent.values), error(a.rotation_ok, b.rotation_ok)))
        for x, y in ((a.state, b.state), (a.snapshot.fixed, b.snapshot.fixed)):
            vals.extend(error(v, getattr(y, f.name)) for f in fields(x)
                        if torch.is_tensor(v := getattr(x, f.name)))
    teacher_error = float(torch.stack([error(t.values, cached_teachers[i].values)
                                       for i, t in teachers.items()]).max())
    err = max(teacher_error, float(torch.stack(vals).max()))
    if not np.isfinite(err): raise FloatingPointError("nonfinite root cache")
    return {"max_abs": err, "teacher_max_abs": teacher_error, "n_samples": len(rows)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Build a frozen LIBERO visual cache or a geometry-backed root cache.")
    p.add_argument("--dataset", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--geometry", help="build a root cache from this geometry checkpoint")
    p.add_argument("--visual-cache", help="optional input visual cache when building roots")
    p.add_argument("--batch-size", type=int)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    a = p.parse_args()
    if a.batch_size is not None and a.batch_size <= 0:
        p.error("--batch-size must be positive")
    if a.geometry:
        manifest = build_root_cache(a.dataset, a.geometry, a.out, visual_cache_dir=a.visual_cache,
                                    gpus=(a.gpu,), batch_size=a.batch_size or 32)
    else:
        if a.visual_cache:
            p.error("--visual-cache is an input only when --geometry is given")
        manifest = build_visual_cache(a.dataset, a.out, gpus=(a.gpu,),
                                      batch_size=a.batch_size or 64, dtype=a.dtype)
    print(json.dumps(manifest, indent=2))
