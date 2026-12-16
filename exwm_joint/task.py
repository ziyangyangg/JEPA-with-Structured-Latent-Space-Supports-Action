"""Preserve the task string as provenance. Only frozen contextual embeddings enter attention."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from exwm_core.model.decoder import InstructionTokens

TASK = json.loads(Path(__file__).with_name("task.json").read_text())


@dataclass(frozen=True)
class TaskWords(InstructionTokens):
    """Masked text features [B,T,E], Boolean valid [B,T] and B unmodified captions for provenance."""

    captions: tuple[str, ...]


def encode_task(encoder, strings):
    """Encode a nonempty sequence of B strings and return TaskWords with the original captions."""
    if (
        isinstance(strings, str)
        or not strings
        or not all(isinstance(s, str) and s.strip() for s in strings)
    ):
        raise ValueError("one nonempty string per observation")
    x = encoder.encode(strings)
    return TaskWords(x.values, x.valid, tuple(strings))


def verify_text(folder):
    """Verify each pinned local FLAN file. Raise before inference on a missing or changed asset."""
    for name, digest in TASK["text"]["files"].items():
        with (Path(folder) / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"changed text asset: {name}")


def require_task(text):
    """Check that the single-task D293 training instruction matches the pinned BDDL text exactly."""
    if text != TASK["instruction"]:
        raise ValueError("D293 training prompt must match the pinned BDDL instruction")
