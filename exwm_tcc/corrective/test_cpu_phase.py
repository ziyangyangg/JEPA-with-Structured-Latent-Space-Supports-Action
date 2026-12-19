"""Focused Phase 1 CPU and no-leakage tests.

Set LIBERO_CPU_TEST_MVP and LIBERO_CPU_TEST_SRC to enable the simulator tests.
Those tests intentionally instantiate ControlEnv with both renderer flags off.
"""
from __future__ import annotations

import json
import os
import unittest
from pathlib import Path

import h5py
import numpy as np

from .collect_cpu import FAMILIES, _bddl, _run_one
from .expert_controller import ExpertParams
from .leak_guard import ValLeakGuard


MVP = os.environ.get("LIBERO_CPU_TEST_MVP")
LIBERO_SRC = os.environ.get("LIBERO_CPU_TEST_SRC")


@unittest.skipUnless(MVP, "set LIBERO_CPU_TEST_MVP to a prepared MVP dataset")
class LeakGuardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.guard = ValLeakGuard(Path(MVP))
        cls.manifest = cls.guard.manifest
        cls.source = cls.guard.source

    def test_rejects_each_val_parent_and_exact_or_perturbed_state(self):
        with h5py.File(self.source, "r") as h5:
            for parent in self.guard.val_parent_ids:
                demo = parent.rsplit("::", 1)[-1]
                state = np.asarray(h5["data"][demo]["states"][0], dtype=np.float64)
                with self.subTest(parent=parent), self.assertRaises(ValueError):
                    self.guard.check_candidate(parent, state)
                with self.subTest(parent=parent, exact=True), self.assertRaises(ValueError):
                    self.guard.check_candidate("unseen::exact", state)
                perturbed = state.copy(); perturbed[1] += 1e-6
                with self.subTest(parent=parent, near=True), self.assertRaises(ValueError):
                    self.guard.check_candidate("unseen::near", perturbed)

    def test_accepts_train_and_unseen_reset_state(self):
        train_parent = next(iter(sorted(self.guard.train_parent_ids)))
        with h5py.File(self.source, "r") as h5:
            train_state = np.asarray(h5["data"][train_parent.rsplit("::", 1)[-1]]["states"][0], dtype=np.float64)
        self.assertTrue(self.guard.check_candidate(train_parent, train_state)["ok"])
        random_state = train_state.copy(); random_state[1:] += np.linspace(.01, .03, len(random_state) - 1)
        self.assertTrue(self.guard.check_candidate("new_random::test", random_state)["ok"])


@unittest.skipUnless(MVP and LIBERO_SRC, "set LIBERO_CPU_TEST_MVP and LIBERO_CPU_TEST_SRC for CPU LIBERO integration")
class CpuEpisodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.guard = ValLeakGuard(Path(MVP))
        cls.source = cls.guard.source
        cls.task = cls.guard.manifest["tasks"][0]
        cls.bddl = _bddl(Path(LIBERO_SRC), cls.task)
        cls.train_parent = sorted(cls.guard.train_parent_ids)[0]
        with h5py.File(cls.source, "r") as h5:
            cls.train_state = np.asarray(h5["data"][cls.train_parent.rsplit("::", 1)[-1]]["states"][0], np.float64)

    def test_all_three_corrective_families_are_cpu_only_and_aligned(self):
        params = ExpertParams(max_steps=280).__dict__
        for i, family in enumerate(FAMILIES):
            spec = (i, family, "train_parent", self.train_parent, self.train_state,
                    {"libero_src": LIBERO_SRC, "bddl": str(self.bddl), "seed": 410 + i,
                     "params": params, "guard": self.guard})
            result = _run_one(spec)
            with self.subTest(family=family):
                self.assertTrue(result.get("accepted"), result.get("reason"))
                self.assertTrue(result["success"])
                actions = result["actions"]
                self.assertTrue(np.isfinite(actions).all())
                self.assertTrue(np.all(np.abs(actions[:, :6]) <= 1))
                self.assertTrue(np.isin(actions[:, 6], (-1., 1.)).all())
                self.assertLess(result["dt_err"], 1e-5)
                self.assertGreaterEqual(len(actions), 25)
                self.assertIn("success_step", result["diagnostics"])
                if family != "cold_start_idle": self.assertGreaterEqual(result["recovery_start_step"], 18)


if __name__ == "__main__":
    unittest.main()
