"""CPU-only LIBERO Spatial HDF5 replay into EX-WM physical records."""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import re
import shutil
import tempfile
import traceback
import xml.etree.ElementTree as ET
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

from . import SCHEMA_VERSION, atomic_write_json, sha256_file

DT_NS = 50_000_000
IMAGE_SIZE = 96


def _worker_init() -> None:
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"


def _txt(v) -> str:
    if isinstance(v, bytes):
        return v.decode("utf-8")
    return str(v)


def _read_catalog(paths: list[str]) -> tuple[list[dict], list[dict]]:
    episodes, tasks = [], {}
    for path in paths:
        with h5py.File(path, "r") as f:
            data = f["data"]
            info = json.loads(_txt(data.attrs.get("problem_info", "{}")))
            instruction = str(info.get("language_instruction", info.get("language", "")))
            task_uid = str(info.get("task_uid") or Path(path).stem.removesuffix("_demo"))
            tasks.setdefault(task_uid, {"task_uid": task_uid, "instruction": instruction, "source": str(Path(path).resolve())})
            for name in sorted(data.keys(), key=lambda s: int(re.search(r"(\d+)$", s).group(1)) if re.search(r"(\d+)$", s) else s):
                if not name.startswith("demo_"):
                    continue
                g = data[name]
                t = int(g["actions"].shape[0])
                if t < 20:
                    continue
                episodes.append({"path": str(Path(path).resolve()), "demo_name": name,
                                 "task_uid": task_uid, "instruction": instruction,
                                 "n_frames": t - 1, "model_file": _txt(g.attrs["model_file"])})
    return episodes, list(tasks.values())


def _patch_xml(xml: str, assets: str | None) -> str:
    root = ET.fromstring(xml)
    for parent in root.iter():
        for child in list(parent):
            if child.tag in {"texture", "material"}:
                parent.remove(child)
            elif child.tag == "geom" and child.get("group") == "1" and child.get("contype", "1") == "0" and child.get("conaffinity", "1") == "0":
                parent.remove(child)
    used = set()
    for geom in root.iter("geom"):
        geom.attrib.pop("material", None)
        mesh = geom.get("mesh")
        if mesh:
            used.add(mesh)
    for parent in root.iter():
        for child in list(parent):
            if child.tag == "mesh" and child.get("name") not in used:
                parent.remove(child)
            elif child.tag == "mesh" and child.get("file"):
                file = child.get("file", "").replace("\\", "/")
                marker = "robosuite/models/assets/"
                if marker in file and assets:
                    file = str(Path(assets) / file.split(marker, 1)[1])
                    child.set("file", file)
    return ET.tostring(root, encoding="unicode")


def _name(model, kind: int, idx: int) -> str:
    import mujoco

    return mujoco.mj_id2name(model, kind, int(idx)) or ""


def _replay_episode(spec: dict, assets: str | None, fn_thresh: float) -> dict:
    _worker_init()
    import mujoco

    with h5py.File(spec["path"], "r") as f:
        g = f["data"][spec["demo_name"]]
        actions = np.asarray(g["actions"], dtype=np.float32)
        states = np.asarray(g["states"], dtype=np.float64)
        obs = g["obs"]
        n = len(actions) - 1
        joint_err = float(np.max(np.abs(np.asarray(obs["joint_states"][:n]) - states[1:n + 1, 1:8])))
        gripper_err = float(np.max(np.abs(np.asarray(obs["gripper_states"][:n]) - states[1:n + 1, 8:10])))
        dt_err = float(np.max(np.abs(np.diff(states[:, 0]) - 0.05)))
        if joint_err > 1e-7 or gripper_err > 1e-7 or dt_err > 1e-5:
            raise ValueError(f"LIBERO state/observation clock alignment failed: joint={joint_err}, gripper={gripper_err}, dt={dt_err}")
        rgb = np.empty((n, 2, 3, IMAGE_SIZE, IMAGE_SIZE), np.uint8)
        for t in range(n):
            for vi, key in enumerate(("agentview_rgb", "eye_in_hand_rgb")):
                image = np.asarray(obs[key][t])[::-1]
                rgb[t, vi] = np.asarray(Image.fromarray(image).resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)).transpose(2, 0, 1)
        q = states[1:n + 1]
        model = mujoco.MjModel.from_xml_string(_patch_xml(spec["model_file"], assets))
        if q.shape[1] != 1 + model.nq + model.nv:
            raise ValueError(f"{spec['demo_name']}: expected state width=1+nq+nv={1+model.nq+model.nv}; got {q.shape[1]}")
        data = mujoco.MjData(model)
        site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripper0_grip_site")
        lf = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper0_leftfinger")
        rf = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper0_rightfinger")
        if min(site, lf, rf) < 0:
            raise ValueError("LIBERO XML is missing expected gripper site/body")
        free_bodies = []
        for j in range(model.njnt):
            if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                b = int(model.jnt_bodyid[j])
                if b not in [x[0] for x in free_bodies]:
                    free_bodies.append((b, _name(model, mujoco.mjtObj.mjOBJ_BODY, b)))
        free_bodies.sort(key=lambda x: x[1])
        priority = ("bowl", "plate", "ramekin", "cookie", "box", "mug", "can")
        if len(free_bodies) > 5:
            free_bodies.sort(key=lambda x: (min((priority.index(p) for p in priority if p in x[1].lower()), default=99), x[1]))
        chosen = free_bodies[:5]
        obj_bodyids = [x[0] for x in chosen]
        body_to_slot = {b: i for i, b in enumerate(obj_bodyids)}
        geom_body = model.geom_bodyid
        geom_names = [_name(model, mujoco.mjtObj.mjOBJ_GEOM, i).lower() for i in range(model.ngeom)]
        geom_roles = []
        for i, name in enumerate(geom_names):
            b = int(geom_body[i]); bn = _name(model, mujoco.mjtObj.mjOBJ_BODY, b).lower()
            if "leftfinger" in name or "leftfinger" in bn: role = "leftfinger"
            elif "rightfinger" in name or "rightfinger" in bn: role = "rightfinger"
            elif "hand" in name or "palm" in name or "gripper0" in bn: role = "hand"
            elif b in body_to_slot: role = f"object:{body_to_slot[b]}"
            elif "table" in name or "table" in bn: role = "table"
            else: role = "fixture"
            geom_roles.append(role)
        prop18 = np.zeros((n, 18), np.float32); tcp_pos = np.zeros((n, 3), np.float32)
        tcp_rot = np.zeros((n, 3, 3), np.float32); tcp_omega = np.zeros((n, 3), np.float32)
        finger_pos = np.zeros((n, 2, 3), np.float32)
        obj_pos = np.zeros((n, 5, 3), np.float32); obj_rot = np.zeros((n, 5, 3, 3), np.float32)
        obj_vel = np.zeros((n, 5, 3), np.float32); obj_omega = np.zeros((n, 5, 3), np.float32)
        obj_valid = np.zeros((n, 5), np.bool_)
        raw_l = np.zeros(n, np.float32); raw_r = np.zeros(n, np.float32); raw_plate = np.zeros(n, np.float32); raw_vt = np.zeros(n, np.float32)
        finger_hits = np.zeros((n, 2, 5), np.bool_); bilateral_obj = np.zeros((n, 5), np.bool_)
        rel_vt_obj = np.zeros((n, 5), np.float32)
        plate_contact = np.zeros(n, np.bool_)
        for i, state in enumerate(q):
            data.qpos[:] = state[1:1 + model.nq]; data.qvel[:] = state[1 + model.nq:1 + model.nq + model.nv]
            mujoco.mj_forward(model, data)
            R = data.site_xmat[site].reshape(3, 3); p = data.site_xpos[site]
            v6 = np.zeros(6); mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_SITE, site, v6, 0)
            tcp_pos[i] = p; tcp_rot[i] = R; tcp_omega[i] = v6[:3]
            finger_pos[i, 0] = data.xpos[lf]
            finger_pos[i, 1] = data.xpos[rf]
            prop18[i, :7] = data.qpos[:7]; prop18[i, 7:10] = p; prop18[i, 10:16] = R[:, :2].T.reshape(6); prop18[i, 16:18] = data.qpos[7:9]
            for slot, b in enumerate(obj_bodyids):
                obj_valid[i, slot] = True; obj_pos[i, slot] = data.xpos[b]; obj_rot[i, slot] = data.xmat[b].reshape(3, 3)
                v = np.zeros(6); mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, b, v, 0)
                obj_omega[i, slot] = v[:3]; obj_vel[i, slot] = v[3:]
            lf_v6 = np.zeros(6); mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, lf, lf_v6, 0)
            rf_v6 = np.zeros(6); mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, rf, rf_v6, 0)
            finger_v6 = (lf_v6, rf_v6)
            finger_bids = (lf, rf)
            for ci in range(data.ncon):
                c = data.contact[ci]; f6 = np.zeros(6); mujoco.mj_contactForce(model, data, ci, f6); fn = max(0.0, float(f6[0]))
                g1, g2 = int(c.geom1), int(c.geom2); r1, r2 = geom_roles[g1], geom_roles[g2]
                if r1.startswith("object:") and r2.startswith("object:"):
                    n1 = chosen[int(r1.split(":")[1])][1].lower()
                    n2 = chosen[int(r2.split(":")[1])][1].lower()
                    if (("bowl" in n1 and "plate" in n2 and "burner" not in n2) or
                        ("bowl" in n2 and "plate" in n1 and "burner" not in n1)):
                        raw_plate[i] = max(raw_plate[i], fn); plate_contact[i] |= fn > fn_thresh
                for side, role in enumerate(("leftfinger", "rightfinger")):
                    other = r2 if r1 == role else r1 if r2 == role else ""
                    if other.startswith("object:"):
                        slot = int(other.split(":")[1])
                        if side == 0: raw_l[i] = max(raw_l[i], fn)
                        else: raw_r[i] = max(raw_r[i], fn)
                        if fn > fn_thresh:
                            finger_hits[i, side, slot] = True
                            body = obj_bodyids[slot]
                            fbody = finger_bids[side]
                            cpos = np.asarray(c.pos, dtype=np.float64)
                            v_obj_pt = obj_vel[i, slot].astype(np.float64) + np.cross(obj_omega[i, slot].astype(np.float64), cpos - data.xpos[body])
                            fv = finger_v6[side]
                            v_fin_pt = fv[3:] + np.cross(fv[:3], cpos - data.xpos[fbody])
                            rel = v_obj_pt - v_fin_pt
                            normal = np.asarray(c.frame[:3], dtype=np.float64)
                            tangent = rel - np.dot(rel, normal) * normal
                            speed = float(np.linalg.norm(tangent))
                            rel_vt_obj[i, slot] = max(rel_vt_obj[i, slot], speed)
                            raw_vt[i] = max(raw_vt[i], speed)
            bilateral_obj[i] = finger_hits[i, 0] & finger_hits[i, 1]
        events = np.zeros((n, 6), np.bool_); event_valid = np.ones((n, 6), np.bool_)
        events[:, 0] = np.logical_xor(finger_hits[:, 0].any(1), finger_hits[:, 1].any(1))
        events[:, 1] = bilateral_obj.any(1)
        events[:, 3] = events[:, 1] & ~np.r_[events[1:, 1], False]
        events[:, 4] = False; event_valid[:, 4] = False
        events[:, 5] = plate_contact
        for i in range(n - 1):
            common = bilateral_obj[i] & bilateral_obj[i + 1]
            events[i, 2] = bool(np.any(common & (rel_vt_obj[i] > 0.02) & (rel_vt_obj[i + 1] > 0.02)))
        event_valid[-1, 2] = False; event_valid[-1, 3] = False
        return {"spec": spec, "rgb": rgb, "prop18": prop18, "actions": actions[1:n + 1].astype(np.float32),
                "tcp_pos": tcp_pos, "tcp_rot": tcp_rot, "tcp_omega": tcp_omega, "finger_pos": finger_pos,
                "obj_pos": obj_pos, "obj_rot": obj_rot, "obj_vel": obj_vel, "obj_omega": obj_omega, "obj_valid": obj_valid,
                "events": events, "event_valid": event_valid, "raw_fn_left": raw_l, "raw_fn_right": raw_r,
                "raw_fn_plate": raw_plate, "raw_rel_vt": raw_vt, "time_ns": np.rint(q[:, 0] * 1e9).astype(np.int64),
                "object_map": [name for _, name in chosen], "object_count": len(free_bodies),
                "clock_stats": {"joint_state_max_abs_error": joint_err, "gripper_state_max_abs_error": gripper_err, "max_abs_dt_error_s": dt_err}}


def build_dataset(hdf5: list[str], out: str, *, val_frac: float = .2, seed: int = 71,
                  workers: int = 1, fn_thresh: float = .05, robosuite_assets: str | None = None) -> dict:
    if not 0.0 < val_frac < 1.0 or workers < 1:
        raise ValueError("val-frac must be in (0,1) and workers positive")
    episodes, tasks = _read_catalog(hdf5)
    if not episodes: raise ValueError("No usable LIBERO demo episodes found")
    by_task: dict[str, list[dict]] = {}
    for ep in episodes: by_task.setdefault(ep["task_uid"], []).append(ep)
    rng = np.random.default_rng(seed); train, val = [], []; parent_split = {}
    for task in sorted(by_task):
        grouped = {}
        for ep in by_task[task]: grouped.setdefault(ep["demo_name"], []).append(ep)
        parents = sorted(grouped)
        nval = min(len(parents) - 1, max(1, int(round(len(parents) * val_frac)))) if len(parents) > 1 else 0
        perm = rng.permutation(len(parents)); v = set(perm[:nval].tolist())
        for i, name in enumerate(parents):
            fold = 1 if i in v else 0
            parent_split[(task, name)] = fold
            (val if fold else train).extend(grouped[name])
    split_map = {(e["task_uid"], e["demo_name"], e["path"]): parent_split[(e["task_uid"], e["demo_name"])] for e in episodes}
    ctx = cf.ProcessPoolExecutor(max_workers=workers, initializer=_worker_init)
    try:
        results = list(ctx.map(_replay_episode, episodes, [robosuite_assets] * len(episodes), [fn_thresh] * len(episodes), chunksize=1))
    finally: ctx.shutdown()
    total = sum(len(x["actions"]) for x in results)
    outp = Path(out); outp.mkdir(parents=True, exist_ok=True)
    rgb_path = outp / "rgb.npy"
    rgb_all = np.lib.format.open_memmap(rgb_path, mode="w+", dtype=np.uint8, shape=(total, 2, 3, IMAGE_SIZE, IMAGE_SIZE))
    names = ("prop18", "actions", "tcp_pos", "tcp_rot", "tcp_omega", "finger_pos", "obj_pos", "obj_rot", "obj_vel", "obj_omega", "obj_valid", "events", "event_valid", "raw_fn_left", "raw_fn_right", "raw_fn_plate", "raw_rel_vt", "episode_idx", "step_in_ep", "task_idx", "split", "time_ns")
    data = {k: [] for k in names}; task_index = {t["task_uid"]: i for i, t in enumerate(sorted(tasks, key=lambda x: x["task_uid"]))}
    parent_ids = []; episode_uids = []; instructions = []; episode_rows = []; object_maps = {}; cursor = 0
    parent_groups = {"train": [], "val": []}
    for ei, r in enumerate(results):
        spec = r["spec"]; n = len(r["actions"]); split = split_map[(spec["task_uid"], spec["demo_name"], spec["path"])]
        rgb_all[cursor:cursor+n] = r["rgb"]
        uid = f"{spec['task_uid']}::{Path(spec['path']).name}::{spec['demo_name']}"; parent = f"{spec['task_uid']}::{spec['demo_name']}"
        parent_ids.append(parent); episode_uids.append(uid); instructions.append(spec["instruction"]); episode_rows.append((cursor, n, ei, task_index[spec["task_uid"]], split, parent, uid))
        parent_groups["train" if split == 0 else "val"].append(parent)
        object_maps[uid] = {"selected": r["object_map"], "free_body_count": r["object_count"]}
        for key in names:
            if key == "episode_idx": arr = np.full(n, ei, np.int32)
            elif key == "step_in_ep": arr = np.arange(n, dtype=np.int32)
            elif key == "task_idx": arr = np.full(n, task_index[spec["task_uid"]], np.int32)
            elif key == "split": arr = np.full(n, split, np.uint8)
            else: arr = r[key]
            data[key].append(arr)
        cursor += n
    rgb_all.flush(); del rgb_all
    arrays = {k: np.concatenate(v, axis=0) for k, v in data.items()}
    nonbinary_gripper = int(np.count_nonzero(np.abs(np.abs(arrays["actions"][:, 6]) - 1) > 1e-6))
    if np.any(np.abs(arrays["actions"][:, :6]) > 1.0 + 1e-6) or np.any(np.abs(arrays["actions"][:, 6]) > 1.0 + 1e-6):
        raise ValueError("LIBERO OSC action components exceed the supported [-1,1] range")
    arrays["actions"][:, 6] = np.where(arrays["actions"][:, 6] >= 0, 1.0, -1.0)
    np.savez(outp / "frames.npz", **arrays)
    # Fit-only finger slide: local finger position = q * slope + offset.
    train_frames = arrays["split"] == 0
    q = arrays["prop18"][train_frames, 16:18].astype(np.float64)
    R = arrays["tcp_rot"][train_frames].astype(np.float64)
    local = np.einsum("bfi,bij->bfj", arrays["finger_pos"][train_frames].astype(np.float64) - arrays["tcp_pos"][train_frames, None].astype(np.float64), R)
    slopes = np.zeros((2, 3)); offsets = np.zeros((2, 3)); max_resid = 0.
    for side in range(2):
        X = np.column_stack((q[:, side], np.ones(len(q))))
        beta, _, rank, _ = np.linalg.lstsq(X, local[:, side], rcond=None)
        if rank != 2: raise ValueError("Finger calibration is unidentifiable on train fold")
        pred = X @ beta; max_resid = max(max_resid, float(np.max(np.abs(pred-local[:, side]))))
        slopes[side], offsets[side] = beta[0], beta[1]
    if max_resid >= 1e-5: raise ValueError(f"Finger calibration residual too high: {max_resid}")
    object_points = arrays["obj_pos"][train_frames][arrays["obj_valid"][train_frames]]
    center = np.concatenate((object_points, arrays["tcp_pos"][train_frames]), axis=0).mean(0).astype(np.float32)
    # Preserve episode fold boundaries. Pool convention mirrors Fit: H8 contains all complete long roots;
    # H2 contains only the remaining short-tail roots, while both require a lag=2 predecessor.
    win = {k: [] for k in ("root_frame_idx", "prev_frame_idx", "post_frame_idx", "parent_id", "episode_uid", "task_idx", "horizon_pool", "split")}
    for start, n, ei, ti, split, parent, uid in episode_rows:
        for f in range(18, n):
            h = 8 if f + 8 <= n - 1 else 2 if f + 2 <= n - 1 else 0
            if not h: continue
            post = np.full(8, -1, np.int64); post[:h] = start + f + np.arange(1, h + 1)
            win["root_frame_idx"].append(start + f); win["prev_frame_idx"].append(start + f - 2); win["post_frame_idx"].append(post)
            win["parent_id"].append(parent); win["episode_uid"].append(uid); win["task_idx"].append(ti); win["horizon_pool"].append(h); win["split"].append(split)
    winarr = {k: np.asarray(v, dtype=(np.int64 if k in ("root_frame_idx", "prev_frame_idx", "post_frame_idx") else np.int32 if k == "task_idx" else np.uint8 if k in ("horizon_pool", "split") else "U256")) for k,v in win.items()}
    np.savez(outp / "windows.npz", **winarr)
    trainset, valset = set(parent_groups["train"]), set(parent_groups["val"])
    if trainset & valset:
        raise AssertionError("Mother-group leakage across train/validation")
    train_eps = sorted(x[6] for x in episode_rows if x[4] == 0)
    val_eps = sorted(x[6] for x in episode_rows if x[4] == 1)
    manifest = {"schema_version": SCHEMA_VERSION, "created_by": f"exwm_tcc {__import__('exwm_tcc').__version__}",
                "config": {"val_frac": val_frac, "seed": seed, "workers": workers, "dt_ns": DT_NS, "fn_thresh_n": fn_thresh, "lag": 2, "rgb_convention": "opengl flipud then PIL BILINEAR 96x96 CHW uint8"},
                "tasks": sorted(tasks, key=lambda x: x["task_uid"]), "episodes": [{"episode_uid": x[6], "parent_id": x[5], "task_idx": x[3], "split": x[4], "frames": x[1]} for x in episode_rows],
                "sources": [{"path": str(Path(p).resolve()), "sha256": sha256_file(p), "bytes": Path(p).stat().st_size} for p in sorted(set(hdf5))],
                "train_episode_ids": train_eps, "val_episode_ids": val_eps,
                "train_parent_ids": sorted(trainset), "val_parent_ids": sorted(valset),
                "split_assertions": {"parent_intersection_empty": not bool(trainset & valset), "parent_intersection_count": len(trainset & valset), "train_parent_count": len(trainset), "val_parent_count": len(valset)},
                "clock_alignment": {"dt_ns_expected": DT_NS, "state_obs_offset": 1, "aligned_state_frames": "states[f+1]", "transition_action": "actions[f+1]", "action_gripper_nonbinary_count": nonbinary_gripper, "max_joint_state_abs_error": max(x["clock_stats"]["joint_state_max_abs_error"] for x in results), "max_gripper_state_abs_error": max(x["clock_stats"]["gripper_state_max_abs_error"] for x in results), "max_abs_dt_error_s": max(x["clock_stats"]["max_abs_dt_error_s"] for x in results)},
                "calibration": {"slope": slopes.tolist(), "offset_m": offsets.tolist(), "max_abs_residual_m": max_resid, "fit_split": "train only", "workspace_center_m": center.tolist()},
                "object_selection": object_maps, "events": {"names": ["one_finger","bilateral","strict_slip","release","physical_empty_v1","plate_contact"], "positive_rate": ((arrays["events"] & arrays["event_valid"]).sum(0)/np.maximum(arrays["event_valid"].sum(0),1)).tolist(), "valid_count": arrays["event_valid"].sum(0).tolist(), "physical_empty_v1_valid": False, "contact_force_provenance": "reconstructed_boundary_mj_forward_qpos_qvel", "velocity_frame": "mjOBJ_XBODY_body_origin_world", "slip_velocity_definition": "contact_point_relative_tangential_speed_fn_gated", "release_definition": "global_bilateral_contact_loss_between_f_and_f_plus_1"},
                "files": {}}
    for p in (rgb_path, outp / "frames.npz", outp / "windows.npz"):
        manifest["files"][p.name] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
    atomic_write_json(outp / "manifest.json", manifest)
    return manifest


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hdf5", nargs="+", required=True); p.add_argument("--out", required=True)
    p.add_argument("--val-frac", type=float, default=.2); p.add_argument("--seed", type=int, default=71)
    p.add_argument("--workers", type=int, default=8); p.add_argument("--fn-thresh", type=float, default=.05)
    p.add_argument("--robosuite-assets", default=None)
    a = p.parse_args(argv)
    assets = a.robosuite_assets
    if assets is None:
        import importlib.util
        spec = importlib.util.find_spec("robosuite")
        if spec and spec.origin:
            assets = str(Path(spec.origin).parent / "models" / "assets")
    manifest = build_dataset(a.hdf5, a.out, val_frac=a.val_frac, seed=a.seed, workers=a.workers, fn_thresh=a.fn_thresh, robosuite_assets=assets)
    print(json.dumps({"frames": sum(e["frames"] for e in manifest["episodes"]), "train": len(manifest["train_episode_ids"]), "val": len(manifest["val_episode_ids"]), "out": str(Path(a.out).resolve())}, ensure_ascii=False))


if __name__ == "__main__":
    main()
