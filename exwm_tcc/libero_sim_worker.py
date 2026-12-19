"""LIBERO Spatial task simulation over JSON lines, run with .venv-libero.

Each request has a `cmd` and receives one reply with `ok`. Arrays use
`{b64, shape, dtype}` with contiguous C-order bytes.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import traceback

import numpy as np


NVME = Path(os.environ.get("EXWM_NVME") or ".")
LIBERO_SRC = NVME / "libero_src"
CAMERA_SIZE = 128
IMAGE_SIZE = 96
CONTROL_FREQ = 20
TASK_SUFFIX = "black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate"


def is_task0(name):
    return bool(re.fullmatch(r"pick_(?:up_)?the_(?:akita_)?" + TASK_SUFFIX, name))


def pack_array(value):
    a = np.ascontiguousarray(value)
    return {"b64": base64.b64encode(a).decode("ascii"), "shape": list(a.shape), "dtype": a.dtype.str}


def unpack_array(value, shape, dtype):
    expected = np.dtype(dtype)
    if value["shape"] != list(shape) or np.dtype(value["dtype"]) != expected:
        raise ValueError(f"Expected IPC array {shape} {expected}, got {value['shape']} {value['dtype']}")
    return np.frombuffer(base64.b64decode(value["b64"], validate=True), dtype=expected).reshape(shape)


def issued_action(action):
    a = np.array(action, dtype=np.float32, copy=True)
    if a.shape != (7,) or not np.isfinite(a).all():
        raise ValueError("Expected seven finite action components")
    np.clip(a[:6], -1.0, 1.0, out=a[:6])
    a[6] = 1.0 if a[6] >= 0.0 else -1.0
    return a


def _bddl_path(root, override, task_uid=None):
    if override is not None:
        return override.resolve(strict=True)
    folder = root / "bddl_files" / "libero_spatial"
    if task_uid:
        matches = sorted(p for p in folder.glob("*.bddl") if task_uid.lower() in p.stem.lower())
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ValueError(f"Task UID {task_uid!r} matches multiple BDDL files: {matches}")
        if not is_task0(task_uid):
            raise ValueError(f"No LIBERO Spatial BDDL matches task UID {task_uid!r} in {folder}; use --bddl-file")
    preferred = folder / f"pick_the_akita_{TASK_SUFFIX}.bddl"
    if preferred.is_file():
        return preferred
    matches = sorted(p for p in folder.glob("*.bddl") if is_task0(p.stem))
    if len(matches) != 1:
        raise ValueError(f"Expected one Task 0 BDDL in {folder}, found {matches}; use --bddl-file")
    return matches[0]


def _goal_objects(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _goal_objects(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _goal_objects(item)


def _upright(obs, *keys):
    for key in keys:
        if key in obs:
            image = np.asarray(obs[key], dtype=np.uint8)[::-1].copy()
            if image.shape != (CAMERA_SIZE, CAMERA_SIZE, 3):
                raise ValueError(f"Unexpected {key} shape: {image.shape}")
            return image
    raise KeyError(f"Observation is missing all of {keys}")


class _Video:
    def __init__(self, path, title):
        import cv2

        self.cv2, self.path, self.title = cv2, path, title
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".mp4", delete=False) as stream:
            self.temp_path = Path(stream.name)
        self.writer = cv2.VideoWriter(str(self.temp_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                      CONTROL_FREQ, (CAMERA_SIZE, CAMERA_SIZE))
        if not self.writer.isOpened():
            self.close(commit=False)
            raise RuntimeError(f"Cannot open MP4 writer for {path}")

    def frame(self, image, step, stage):
        cv = self.cv2
        frame = cv.cvtColor(image, cv.COLOR_RGB2BGR)
        for y, line in ((14, self.title), (28, f"step {step}  stage {stage}")):
            for color, width in (((0, 0, 0), 3), ((255, 255, 255), 1)):
                cv.putText(frame, line, (4, y), cv.FONT_HERSHEY_SIMPLEX, .37, color, width, cv.LINE_AA)
        self.writer.write(frame)

    def close(self, *, commit):
        try:
            self.writer.release()
            if commit:
                if not self.temp_path.stat().st_size:
                    raise RuntimeError(f"Empty MP4 for {self.path}")
                self.temp_path.replace(self.path)
        finally:
            self.temp_path.unlink(missing_ok=True)


class Simulator:
    def __init__(self, root, bddl):
        import mujoco
        from PIL import Image
        from robosuite import macros
        from libero.libero import get_libero_path
        from libero.libero.envs import OffScreenRenderEnv

        if Path(get_libero_path("benchmark_root")).resolve() != root:
            raise RuntimeError("LIBERO was imported from a different checkout")
        macros.IMAGE_CONVENTION = "opengl"
        self.mj, self.image = mujoco, Image
        self.agentview = self.video = None
        self.env = OffScreenRenderEnv(
            bddl_file_name=str(bddl), camera_heights=CAMERA_SIZE, camera_widths=CAMERA_SIZE,
            control_freq=CONTROL_FREQ, camera_names=["agentview", "robot0_eye_in_hand"],
            ignore_done=True, reward_shaping=True,
        )

    def _bind_model(self):
        sim = self.env.sim
        self.model = getattr(sim.model, "_model", sim.model)
        self.data = getattr(sim.data, "_data", sim.data)
        mj = self.mj
        self.site = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_SITE, "gripper0_grip_site")

        def body_id(name):
            return mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, name)

        self.left = body_id("gripper0_leftfinger")
        self.right = body_id("gripper0_rightfinger")
        goal = self.env.env.parsed_problem.get("goal_state", ())
        names = set(_goal_objects(goal))

        def goal_body(pattern, fallback=None):
            objects = {name.removesuffix("_main") + "_main" for name in names
                       if re.fullmatch(pattern + r"_\d+(?:_main)?", name)}
            if not objects and fallback:
                objects.add(fallback)
            if len(objects) != 1:
                raise ValueError(f"Cannot identify a single {pattern} body from BDDL goal {goal!r}")
            return body_id(objects.pop())

        self.bowl = goal_body(r"(?:akita_)?black_bowl")
        self.plate = goal_body("plate", "plate_1_main")
        if min(self.site, self.left, self.right, self.bowl, self.plate) < 0:
            raise ValueError("MuJoCo model is missing a task goal body or a gripper site/body")

    def _observation(self, obs, return_vis):
        agent = _upright(obs, "agentview_image", "agentview_rgb")
        wrist = _upright(obs, "robot0_eye_in_hand_image", "robot0_eye_in_hand_rgb", "eye_in_hand_rgb")
        self.agentview = agent
        image = self.image
        rgb = np.stack([np.asarray(image.fromarray(view).resize(
            (IMAGE_SIZE, IMAGE_SIZE), image.Resampling.BILINEAR)).transpose(2, 0, 1)
            for view in (agent, wrist)])

        data = self.data
        tcp = data.site_xpos[self.site]
        rotation = data.site_xmat[self.site].reshape(3, 3)
        prop = np.empty(18, dtype=np.float32)
        prop[:7], prop[7:10] = data.qpos[:7], tcp
        prop[10:16], prop[16:18] = rotation[:, :2].T.reshape(6), data.qpos[7:9]
        bowl, plate = data.xpos[self.bowl], data.xpos[self.plate]
        hit_fingers = set()
        body_ids = self.model.geom_bodyid
        for i in range(data.ncon):
            contact = data.contact[i]
            if min(contact.geom1, contact.geom2) < 0:
                continue
            first, second = body_ids[contact.geom1], body_ids[contact.geom2]
            if first == self.bowl:
                hit_fingers.add(second)
            elif second == self.bowl:
                hit_fingers.add(first)
        result = {"rgb": pack_array(rgb), "prop18": pack_array(prop), "metrics": {
            "tcp_pos": tcp.tolist(), "bowl_pos": bowl.tolist(), "plate_pos": plate.tolist(),
            "tcp_to_bowl_m": float(np.linalg.norm(tcp - bowl)),
            "bowl_to_plate_xy_m": float(np.linalg.norm(bowl[:2] - plate[:2])),
            "bilateral_bowl_contact": self.left in hit_fingers and self.right in hit_fingers,
            "success": bool(self.env.check_success()),
        }}
        if return_vis:
            result.update(agentview=pack_array(agent), wrist=pack_array(wrist))
        return result

    def reset(self, init_state, return_vis=False, seed=0):
        self.agentview = None
        state = np.asarray(init_state, dtype=np.float64)
        if state.ndim != 1 or not np.isfinite(state).all():
            raise ValueError("Expected a flat finite initial state including simulator time")
        self.env.seed(seed)
        self.env.reset()
        sim = self.env.sim
        expected = sim.get_state().flatten().shape
        if state.shape != expected:
            raise ValueError(f"HDF5 initial state has shape {state.shape}; environment expects {expected}")
        setter = getattr(self.env, "set_init_state", None)
        obs = None
        if setter is not None:
            try:
                obs = setter(state)
            except (ValueError, AssertionError, TypeError, IndexError) as exc:
                print(f"LIBERO set_init_state fallback: {exc}", file=sys.stderr)
        if not isinstance(obs, dict):
            sim.set_state_from_flattened(state)
            sim.forward()
            obs = self.env.env._get_observations(force_update=True)
        self._bind_model()
        return self._observation(obs, return_vis)

    def step(self, action, return_vis=False):
        if self.agentview is None:
            raise RuntimeError("Reset the environment before stepping")
        obs, reward, done, _ = self.env.step(issued_action(action))
        return {**self._observation(obs, return_vis), "reward": float(reward), "done": bool(done)}

    def video_start(self, path, mode, demo):
        if self.video is not None or self.agentview is None:
            raise RuntimeError("Video requires a reset environment and no open MP4")
        self.video = _Video(Path(path), f"{mode}  {demo}")

    def video_frame(self, step, stage):
        self.video.frame(self.agentview, step, stage)

    def video_end(self, commit=True):
        if self.video is not None:
            video, self.video = self.video, None
            video.close(commit=commit)

    def close(self):
        try:
            self.video_end(commit=False)
        finally:
            try:
                self.env.close()
            except Exception as exc:
                print(f"LIBERO cleanup: {exc}", file=sys.stderr)


def _serve(sim, bddl, protocol_out):
    commands = {name: getattr(sim, name) for name in
                ("reset", "step", "video_start", "video_frame", "video_end")}
    for line in sys.stdin:
        close = False
        try:
            request = json.loads(line)
            cmd = request.pop("cmd")
            close = cmd == "close"
            if close:
                result = {}
            elif cmd == "describe":
                result = {"bddl_file": str(bddl), "control_freq": CONTROL_FREQ}
            else:
                result = commands[cmd](**request) or {}
            reply = json.dumps({"ok": True, **result}, separators=(",", ":"), allow_nan=False)
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            reply = json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        print(reply, file=protocol_out, flush=True)
        if close:
            return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--libero-src", type=Path, default=LIBERO_SRC)
    parser.add_argument("--bddl-file", type=Path)
    parser.add_argument("--task-uid")
    args = parser.parse_args()

    # Keep native stdout writes (for example, EGL diagnostics) off the wire too.
    sys.stdout.flush()
    fd = sys.stdout.fileno()
    with os.fdopen(os.dup(fd), "w", encoding="utf-8", newline="\n") as protocol_out:
        os.dup2(sys.stderr.fileno(), fd)
        sys.stdout = sys.stderr
        source = args.libero_src.resolve()
        root = source / "libero" / "libero"
        if not (root / "envs" / "env_wrapper.py").is_file():
            raise FileNotFoundError(f"LIBERO source checkout is incomplete at {root}")
        bddl = _bddl_path(root, args.bddl_file, args.task_uid)
        sys.path.insert(0, str(source))
        os.environ["MUJOCO_GL"] = "egl"
        with tempfile.TemporaryDirectory(prefix="exwm-libero-") as config:
            # LIBERO otherwise reads a prompt from stdin if config.yaml is absent.
            os.environ["LIBERO_CONFIG_PATH"] = config
            paths = {"benchmark_root": root, "bddl_files": root / "bddl_files",
                     "assets": root / "assets", "init_states": root / "init_files",
                     "datasets": root.parent / "datasets"}
            (Path(config) / "config.yaml").write_text(
                json.dumps({key: str(path) for key, path in paths.items()}), encoding="utf-8")
            sim = Simulator(root, bddl)
            try:
                _serve(sim, bddl, protocol_out)
            finally:
                sim.close()


if __name__ == "__main__":
    main()
