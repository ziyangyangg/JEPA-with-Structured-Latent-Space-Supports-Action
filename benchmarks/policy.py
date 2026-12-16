"""Language-conditioned policy callback for an external LIBERO or LIBERO-Plus evaluator.

The evaluator retains the simulator, observation calibration, resets and
trial budget. This adapter consumes only validated past and current roots.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from benchmarks.libero import TaskCase
from exwm_core.bridge.manifest import require
from exwm_core.model.predictor import StepRoot
from exwm_joint.inference import Session
from exwm_joint.task import TaskWords


@dataclass(frozen=True)
class TaskPolicy:
    """One instruction embedding bound to one evaluation episode. No success labels are inputs."""

    session: Session
    words: TaskWords

    @classmethod
    def for_case(cls, session: Session, case: TaskCase) -> TaskPolicy:
        """Encode the exact environment string to [1,T,E] once per reset. Discard IDs and suite names."""
        require(
            isinstance(case.instruction, str) and case.instruction.strip(),
            "Missing instruction",
        )
        return cls(session, session.words([case.instruction]))

    @torch.no_grad()
    def propose(self, root: StepRoot, history: tuple[StepRoot, ...]) -> torch.Tensor:
        """Return the native OSC proposal [8,7] on CPU. The caller enforces timing and execution limits."""
        require(len(root.snapshot.keys) == 1, "One episode per policy")
        actions = self.session.action_only(root, self.words, history)
        require(
            actions.shape == (1, 8, 7)
            and torch.isfinite(actions).all()
            and (actions.abs() <= 1).all()
            and (actions[..., 6].abs() == 1).all(),
            "Bad OSC prediction",
        )
        return actions[0].detach().cpu()
