"""Read-only inference with the same observation compiler and calibration as training."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from exwm_core.bridge.manifest import require
from exwm_core.bridge.routes import move, observed
from exwm_core.model.instruction import FrozenText

from .checkpoint import load_joint, load_world
from .model import Joint
from .task import TaskWords, encode_task, verify_text
from .train import text_digest


@dataclass(frozen=True)
class Session:
    """Frozen policy, its parent world, text encoder and checkpoint metadata. All tensors share a model device after encoding."""

    world: torch.nn.Module
    net: Joint
    text: FrozenText
    meta: dict

    @classmethod
    def load(cls, world_path, head_path, text_dir, device="cpu", *, foundation=False):
        """Load the exact parent and head, verify the tokenizer and recompute the training instruction embedding digest."""
        if foundation:
            from .foundation import load_foundation

            world, digest = load_foundation(world_path, device)
        else:
            world, digest = load_world(world_path, device)
        joint, meta = load_joint(world.predictor, digest, head_path)
        verify_text(text_dir)
        session = cls(world, joint, FrozenText.from_local(text_dir), meta)
        require(
            text_digest(session.words([meta["instruction"]])) == meta["embedding"],
            "text embedding differs from the training environment",
        )
        return session

    @property
    def device(self):
        """Read the policy parameter device so generated text and observations can be colocated."""
        return next(self.net.parameters()).device

    @torch.no_grad()
    def words(self, strings):
        """Turn B strings into TaskWords [B,T,E] and a valid mask [B,T] on the model device."""
        x = encode_task(self.text, strings)
        return TaskWords(
            x.values.float().to(self.device), x.valid.to(self.device), x.captions
        )

    @torch.no_grad()
    def observe(self, window, keys):
        """Only a current or earlier D293 window, with raw episode@tick keys."""
        _, root, _ = observed(self.world, move(window, self.device), keys, decode=False)
        return self.world.joint_calibration.apply(root)

    def check_history(self, root, words, history):
        """Verify the number and age of past roots against the saved lag. Command-only queries need no extra history."""
        lag = self.meta["lag"]
        if words is not None:
            from .model import history_times

            times = history_times(root, history)
            require(
                len(times) == int(lag != 0)
                and (not lag or (times[0] == -0.05 * lag).all()),
                "inference history differs from fit",
            )

    @torch.no_grad()
    def predict(self, root, *, words=None, query=None, history=()):
        """Return a Prediction from a root, optional words, optional CommandBatch and the approved earlier roots."""
        self.check_history(root, words, history)
        return self.net(root, language=words, query=query, history=history)

    @torch.no_grad()
    def action_only(self, root, words, history=()):
        """Return normalized [B,H,7] candidate actions after checking the saved history protocol."""
        self.check_history(root, words, history)
        return self.net.action_only(root, words, history)
