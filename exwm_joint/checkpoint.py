"""Strict V9 world import and compact, non-overwriting joint-head checkpoints."""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

import torch

from exwm_core.bridge.build import Chain
from exwm_core.bridge.manifest import (
    CONFIG,
    DINO,
    WAN,
    checked,
    publish,
    require,
    sha,
    verify_model,
)
from exwm_core.model.predictor_supervision import D293_EVENTS, L3_EVENTS

from .data import PINS
from .model import Config, Joint


def code_id():
    """Hash the public training code, data pins, task and bridge implementation. Used to reject incompatible resumes."""
    root = Path(__file__).resolve().parent
    files = (
        sorted(root.glob("*.py"))
        + [root / "pins.json", root / "task.json", root / "fit_files.json"]
        + sorted((root.parent / "exwm_core/bridge").glob("*.py"))
    )
    return hashlib.sha256(
        "".join(f"{f.name} {sha(f)}\n" for f in files).encode()
    ).hexdigest()


def read(path):
    """Verify a checkpoint against its adjacent SHA-256 file before loading a CPU tensor dictionary and returning its digest."""
    path = Path(path)
    digest = Path(str(path) + ".sha256").read_text().split()[0]
    checked(path, digest)
    return torch.load(path, map_location="cpu", mmap=True, weights_only=True), digest


def validate_recipe(payload):
    """Require a non-diagnostic GC1 release, its update history and the signed model, clock and event schema."""
    require(
        payload["kind"] == "world"
        and payload["version"] == 1
        and payload["diagnostic"] is False,
        "requires released world.pt",
    )
    r = payload["recipe"]
    h = payload["history"]
    require(
        int(h["actual_updates"]) >= 24576
        and h["evidence"]
        and h["audit"]
        and h["teacher_sha256"],
        "missing release provenance",
    )
    require(
        r["model"] == verify_model()
        and r["dino"] == DINO
        and r["wan"] == WAN
        and r["wan_config"] == CONFIG
        and r["fold"] == PINS["fold"]
        and r["clock_ns"] == 50000000
        and r["wan_mode"] == "W3"
        and r["latent"] == [32, 96]
        and r["predictor"] == "GC1"
        and r["policy"] is None
        and r["dino_layers"] == [9, 12]
        and r["events"]["d293"] == list(D293_EVENTS)
        and r["events"]["l3"] == list(L3_EVENTS),
        "world schema mismatch",
    )
    return r


def load_world(path, device="cpu", bank=None):
    """Restore the frozen GC1 Chain and verify its training calibration. Return the model and content digest."""
    payload, digest = read(path)
    recipe = validate_recipe(payload)
    if bank is not None:
        cal = recipe["finger"]
        require(
            torch.equal(cal["slope"], bank.tool.slope)
            and torch.equal(cal["offset"], bank.tool.offset_m)
            and frozenset(cal["parents"]) == bank.tool.parents,
            "finger calibration drift",
        )
    net = Chain(recipe["seed"], packaged=recipe)
    source = payload["state"]
    for key, value in net.state_dict().items():
        require(
            source[key].dtype == value.dtype and source[key].shape == value.shape, key
        )
    net.load_state_dict(source, strict=True)
    from exwm_core.model.predictor_data import D293FingerCalibration

    cal = recipe["finger"]
    net.joint_calibration = D293FingerCalibration(
        cal["slope"].to(device), cal["offset"].to(device), frozenset(cal["parents"])
    )
    return net.requires_grad_(False).eval().to(device), digest


def head_state(net):
    """Return head weights and calibration buffers, omitting the separately versioned physical predictor."""
    return {k: v for k, v in net.state_dict().items() if not k.startswith("physics.")}


def save(path, net, optimizer, step, meta):
    """Atomically publish one joint checkpoint and its SHA-256 without overwriting existing results."""
    path = Path(path)
    require(
        step > 0
        and meta["config"]["mode"] == net.cfg.mode
        and not any(p.requires_grad for p in net.physics.parameters()),
        "unsafe checkpoint",
    )
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        torch.save(
            {
                "version": 1,
                "kind": "joint_query",
                "step": step,
                "meta": meta,
                "head": head_state(net),
                "optimizer": optimizer.state_dict(),
            },
            tmp,
        )
        digest = sha(tmp)
        os.link(tmp, path)
        publish(str(path) + ".sha256", f"{digest}  {path.name}\n".encode())
        return digest
    finally:
        tmp.unlink(missing_ok=True)


def install(net, payload, meta):
    """Check experiment metadata, tensor shapes, scale positivity and dtype before applying a saved head to a joint model."""
    from dataclasses import asdict

    require(
        payload["version"] == 1
        and payload["kind"] == "joint_query"
        and payload["step"] > 0
        and payload["meta"] == meta
        and meta["config"] == asdict(net.cfg)
        and meta["code"] == code_id(),
        "checkpoint experiment differs",
    )
    expected = head_state(net)
    state = payload["head"]
    require(expected.keys() == state.keys(), "incomplete or foreign head state")
    for k, v in expected.items():
        require(
            v.shape == state[k].shape
            and v.dtype == state[k].dtype
            and torch.isfinite(state[k]).all(),
            f"invalid {k}",
        )
    require((state["arm_scale"] > 0).all(), "invalid scale")
    net.load_state_dict({**net.state_dict(), **state}, strict=True)


def load_joint(physics, world_digest, head_path):
    """Use with the frozen predictor returned by load_world and matching digest."""
    payload, _ = read(head_path)
    meta = payload["meta"]
    require(world_digest == meta["world"], "different world weights")
    net = Joint(physics, Config(**meta["config"])).to(next(physics.parameters()).device)
    install(net, payload, meta)
    return net.requires_grad_(False).eval(), meta
