"""Simulator-free tests for the observation-only selector firewall."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from . import slowthink_eval, zero_priv
from .slowthink_eval import (
    Anomaly, AnomalyDetector, CandidateRanking, Predictions, ZeroPrivState,
    SlowThinker, _parser as slowthink_parser, build_candidate_bank, build_llm_payload,
)
from .zero_priv import (
    CANDIDATE_NAMES, assert_zero_privilege, post_external_selector, safe_output_path,
    validate_payload, validate_selection,
)


def _state(*, xyz=(0.0, .15, 1.0), gap=.04, closed=16, history_kind="still", steps=None):
    t = max(16, closed) if steps is None else steps
    positions = np.zeros((t + 1, 3), np.float32)
    positions[:] = xyz
    if history_kind == "healthy":
        positions[:, 0] = np.linspace(-.12, .12, t + 1, dtype=np.float32)
    elif history_kind == "oscillate":
        positions[:, 0] += np.tile(np.array([-.016, .016], np.float32), (t + 1 + 1) // 2)[:t + 1]
    props = np.zeros((t + 1, 18), np.float32)
    props[:, 7:10] = positions
    props[:, 16] = gap
    actions = np.zeros((t, 7), np.float32)
    actions[-closed:, 6] = 1.0
    return ZeroPrivState(props[-1], tuple(actions), tuple(props), object(), (), object(), object(), t)


def _payload():
    return {
        "step_t": 40, "policy_steps": 40, "trigger_reason": "stall_or_oscillation",
        "tcp_xyz": [0., .15, 1.], "finger_gap_m": .04, "closed_streak": 16,
        "recent_net_disp_m": .1, "recent_path_len_m": .1,
        "tcp_history_tail": [[0., .15, 1.]],
        "wm_candidates": [{"id": 5, "name": CANDIDATE_NAMES[5], "goal_gap_m": .2,
                           "p_bilateral": .1, "p_release": .8, "p_plate_contact": .2,
                           "pred_tcp_end": [0., .15, 1.1], "jaw_pattern": [-1] * 8}],
    }


def _ranking(state, policy):
    actions = build_candidate_bank(state, policy)
    n = len(CANDIDATE_NAMES)
    pred = Predictions(np.arange(n, dtype=np.float32), np.zeros((n, 6), np.float32),
                       np.zeros((n, 6), np.float32), np.tile(state.tcp_xyz, (n, 1)),
                       np.zeros((n, 3), np.float32), np.zeros(n, np.float32))
    return CandidateRanking(actions, pred, tuple(range(n)))


class ZeroPrivilegeTests(unittest.TestCase):
    def test_output_paths_allow_dedicated_results_and_protect_repository(self):
        with tempfile.TemporaryDirectory(prefix="selector-output-") as temp:
            external = Path(temp) / "runs" / "result.json"
            self.assertEqual(safe_output_path(external, output_dir=external.parent), external.resolve())
            with self.assertRaises(ValueError):
                safe_output_path(external.parent / "../result.json", output_dir=external.parent)
        package = Path(__file__).resolve().parents[1]
        repo = package.parent
        upstream = ("exwm_core", "exwm_joint", "configs", "tools", "tests", "examples")
        for protected in (
            *(repo / folder / "result.json" for folder in upstream),
            repo / "SHA256SUMS", repo / "exwm_tcc" / "README.md",
            repo / "exwm_tcc" / "reports" / "result.json",
            package / "README.md", package / "corrective" / "slowthink_eval.py",
            package / "reports" / "result.json",
        ):
            with self.subTest(path=protected), self.assertRaises(ValueError):
                safe_output_path(protected)

    def test_cli_uses_neutral_mode_and_generic_http_options(self):
        parser = slowthink_parser()
        args = parser.parse_args(["--mode", "M00", "--out", "result.json", "--slowthink-mode", "external_http"])
        self.assertEqual(args.slowthink_mode, "external_http")
        self.assertTrue(hasattr(args, "external_http_url"))
        self.assertTrue(hasattr(args, "external_http_timeout"))

    def test_cli_accepts_ood_only_cohort(self):
        argv = ["--mode", "M10", "--dataset", "merged", "--head", "head.pt",
                "--dynamics", "dynamics.pt", "--text-dir", "text",
                "--val-count", "0", "--train-count", "0", "--extra-init-states", "resets.npz"]
        with tempfile.TemporaryDirectory(prefix="selector-output-") as temp:
            argv += ["--out", str(Path(temp) / "result.json")]
            with patch.object(slowthink_eval.baseline, "FOLDS", {"val_10": ("val", 10)}), \
                 patch.object(Path, "read_text", side_effect=FileNotFoundError) as read:
                with self.assertRaises(FileNotFoundError):
                    slowthink_eval.main(argv)
                read.assert_called_once_with(encoding="utf-8")
                self.assertEqual(slowthink_eval.baseline.FOLDS, {})

    def test_candidate_bank_has_bounded_actions_and_binary_jaw(self):
        policy = np.tile(np.array([2, -2, 1.5, -1.5, .2, -.2, 0], np.float32), (8, 1))
        policy[4:, 6] = -0.2
        bank = build_candidate_bank(_state(), policy)
        self.assertEqual(bank.shape, (len(CANDIDATE_NAMES), 8, 7))
        self.assertTrue(np.isfinite(bank).all())
        self.assertLessEqual(np.abs(bank[:, :, :6]).max(), 1)
        self.assertEqual(set(bank[:, :, 6].ravel()), {-1.0, 1.0})
        np.testing.assert_array_equal(bank[0, :, :6], np.clip(policy[:, :6], -1, 1))
        with self.assertRaises(ValueError):
            build_candidate_bank(_state(), policy[:-1])

    def test_builds_real_request_from_observations_and_ranked_candidates(self):
        state = _state(gap=.004, closed=22, steps=40)
        ranking = _ranking(state, np.zeros((8, 7), np.float32))
        anomaly = Anomaly("empty_grasp", 40, 22, .1, .2)
        payload = build_llm_payload(state, anomaly, ranking)
        validate_payload(payload)
        self.assertEqual(payload["tcp_history_tail"], [prop[7:10].tolist() for prop in state.prop_hist[-6:]])
        self.assertEqual([item["id"] for item in payload["wm_candidates"]], [0, 5, 6, 7, 9])
        self.assertEqual(payload["wm_candidates"][1]["jaw_pattern"], ranking.actions[5, :, 6].tolist())

    def test_firewall_rejects_privileged_fields_even_when_nested_or_aliased(self):
        for key in ("bowl_pos", "plate_pos", "check_success", "success", "reward",
                    "metrics", "tcp_to_bowl_m", "bowlToPlateXyM"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                assert_zero_privilege({"outer": [{"candidate": {key: 1}}]})
        self.assertFalse(hasattr(_state(), "metrics"))

    def test_payload_and_selection_are_strictly_allowlisted(self):
        payload = _payload()
        validate_payload(payload)
        self.assertEqual(validate_selection(
            {"diagnosis": "Release and lift", "candidate_id": 5, "override_steps": 8}, {5}),
            ("Release and lift", 5, 8))
        payload["wm_candidates"][0]["check_success"] = True
        with self.assertRaises(ValueError):
            validate_payload(payload)
        with self.assertRaises(ValueError):
            validate_selection({"diagnosis": "x", "candidate_id": 6, "override_steps": 8}, {5})
        with self.assertRaises(ValueError):
            validate_selection({"diagnosis": "x", "candidate_id": 5, "override_steps": 8,
                                "extra": "unexpected"}, {5})

    def test_external_http_selector_sends_json_and_validates_response(self):
        response = MagicMock(status=200)
        response.read.return_value = json.dumps(
            {"diagnosis": "retract", "candidate_id": 5, "override_steps": 6}).encode()
        response.__enter__.return_value = response
        client = MagicMock()
        client.getresponse.return_value = response
        with patch.object(zero_priv.http.client, "HTTPConnection", return_value=client):
            result = post_external_selector("http://127.0.0.1:18765/select", _payload(), 2.0)
        self.assertEqual(result, ("retract", 5, 6))
        client.request.assert_called_once()
        request = client.request.call_args
        self.assertEqual(request.args[:2], ("POST", "/select"))
        self.assertEqual(json.loads(request.args[2])["trigger_reason"], "stall_or_oscillation")
        client.close.assert_called_once()

    def test_http_timeout_and_invalid_request_fall_back_to_world_model_action(self):
        state = _state()
        policy = np.zeros((8, 7), np.float32)
        ranking = _ranking(state, policy)
        args = SimpleNamespace(slowthink_mode="external_http", wm_cooldown=20,
                               llm_cooldown=28, max_wm_triggers=6,
                               max_llm_calls_per_ep=3, external_http_url="http://127.0.0.1/select",
                               external_http_timeout=.01)
        anomaly = Anomaly("stall_or_oscillation", 40, 16, .1, .1)
        for invalid in (False, True):
            with self.subTest(invalid=invalid):
                thinker = SlowThinker(args, 0)
                ranking.predictions.goal_gap_m[0] = np.nan if invalid else 0
                with patch.object(thinker.detector, "detect", return_value=anomaly), \
                     patch.object(slowthink_eval, "select_wm_candidate", return_value=ranking), \
                     patch.object(slowthink_eval, "post_external_selector", side_effect=TimeoutError) as post:
                    chosen = thinker.maybe_intervene(state, policy)
                event = thinker.triggers[0]
                self.assertEqual(thinker.llm_calls, int(not invalid))
                self.assertEqual(post.call_count, int(not invalid))
                self.assertTrue(event["llm_fallback"])
                self.assertEqual(event["llm_called"], not invalid)
                self.assertEqual(event["llm_fallback_reason"],
                                 "request:ValueError" if invalid else "selector:TimeoutError")
                np.testing.assert_array_equal(chosen, ranking.actions[0])

    def test_anomaly_thresholds_and_healthy_progress(self):
        detector = AnomalyDetector(0)
        self.assertIsNone(detector.detect(_state(gap=.0047, closed=22, steps=39)))
        self.assertEqual(detector.detect(_state(gap=.0047, closed=22, steps=40)).reason, "empty_grasp")
        self.assertEqual(detector.detect(_state(gap=.01, closed=36, steps=40)).reason, "hover_place_stall")
        self.assertEqual(detector.detect(_state(xyz=(.4, .15, 1.0))).reason, "workspace_drift")
        self.assertEqual(detector.detect(_state(gap=.04, history_kind="oscillate", steps=40)).reason,
                         "stall_or_oscillation")
        self.assertIsNone(detector.detect(_state(gap=.04, history_kind="healthy", steps=40)))


if __name__ == "__main__":
    unittest.main()
