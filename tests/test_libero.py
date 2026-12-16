"""No simulator or evaluation data is required for these adapter contracts."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from benchmarks.libero import (
    PLUS_SIZES,
    SUITES,
    TaskCase,
    catalog,
    check_episode,
    evaluation_tasks,
)
from benchmarks.policy import TaskPolicy


def test_clock_disambiguation():
    """A row shift must be visible even with correct image dimensions. A static pair stays ambiguous."""
    s = np.zeros((4, 10))
    s[:, 0] = np.arange(4) * 0.05
    s[:, 1] = [0, 1, 1, 2]
    q = np.vstack((s[1:, 1:10], s[-1:, 1:10]))
    images = np.zeros((4, 128, 128, 3), dtype=np.uint8)
    u = np.zeros((4, 7))
    u[:, 6] = 1
    ep = {
        "states": s,
        "actions": u,
        "obs": {
            "joint_states": q[:, :7],
            "gripper_states": q[:, 7:],
            "agentview_rgb": images,
            "eye_in_hand_rgb": images,
        },
    }
    r = check_episode(ep)
    assert (r["next_only"], r["ambiguous"], r["clock_bad"]) == (2, 1, 0)
    s[2, 0] = 0.4
    assert check_episode(ep)["clock_bad"] == 2
    u[2, 0] = np.nan
    with pytest.raises(ValueError):
        check_episode(ep)


class Suite:
    """Tiny implementation of the official benchmark task lookup contract."""

    def __init__(self, name, ids):
        """Keep synthetic IDs in native test order."""
        self.name, self.ids = name, ids

    def get_num_tasks(self):
        """Return the number of task definitions, independent of trials."""
        return len(self.ids)

    def get_task(self, i):
        """Return a task identity and a prompt, without loading any scene assets."""
        return SimpleNamespace(name=self.ids[i], language="place an object")


def test_standard_and_plus_do_not_mix():
    """Reject missing suites and swapped protocol versions before a policy is called."""
    standard = {
        s: Suite(s, [uid for name, uid in catalog() if name == s]) for s in SUITES
    }
    plus = {s: Suite(s, [str(i) for i in range(PLUS_SIZES[s])]) for s in SUITES}
    assert sum(t.trials for t in evaluation_tasks(standard, "libero40")) == 2000
    assert sum(t.trials for t in evaluation_tasks(plus, "plus_released")) == 10030
    with pytest.raises(ValueError):
        list(evaluation_tasks(standard, "plus_released"))
    plus[SUITES[0]].ids[0] = "1"
    with pytest.raises(ValueError):
        list(evaluation_tasks(plus, "plus_released"))


def test_only_language_enters_policy():
    """Two task IDs with the same text must pass the same tokens to the policy."""
    session = SimpleNamespace(
        words=tuple, action_only=lambda root, words, history: torch.ones(1, 8, 7)
    )
    root = SimpleNamespace(snapshot=SimpleNamespace(keys=("one",)))
    case = TaskCase(SUITES[0], 0, "unused", "move", 1)
    actor = TaskPolicy.for_case(session, case)
    assert actor.words == ("move",) and actor.propose(root, ()).shape == (8, 7)
    session.action_only = lambda *a: torch.zeros(1, 8, 7)
    with pytest.raises(ValueError):
        actor.propose(root, ())
