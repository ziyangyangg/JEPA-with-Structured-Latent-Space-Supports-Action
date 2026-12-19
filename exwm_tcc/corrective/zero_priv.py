from __future__ import annotations

import http.client
import json
import math
from pathlib import Path
import re
from urllib.parse import urlsplit

CANDIDATE_NAMES = (
    "policy_raw", "policy_nudge_px", "policy_nudge_nx", "policy_nudge_py",
    "policy_nudge_ny", "retract_open", "retract_open_toward_bowl_zone",
    "retract_open_shift_x_neg", "retract_open_shift_x_pos", "retract_open_shift_y_neg",
    "lower_and_release", "open_dwell_lift", "shift_plate_zone_and_lower",
    "close_and_lift", "descend_open_probe",
)
REASONS = ("empty_grasp", "hover_place_stall", "workspace_drift", "stall_or_oscillation")
FORBIDDEN_KEYS = frozenset({
    "bowl_pos", "plate_pos", "tcp_to_bowl_m", "bowl_to_plate_xy_m",
    "bilateral_bowl_contact", "success", "check_success", "reward", "metrics",
})


def _key_form(key: str) -> str:
    return re.sub(r"[^a-z0-9]", "", key.lower())


_FORBIDDEN_FORMS = {_key_form(key) for key in FORBIDDEN_KEYS}


def assert_zero_privilege(payload: object) -> None:
    """Reject simulator-only fields anywhere in nested JSON-like data."""
    if isinstance(payload, dict):
        for key, value in payload.items():
            if not isinstance(key, str) or _key_form(key) in _FORBIDDEN_FORMS:
                raise ValueError(f"Forbidden observation payload key: {key!r}")
            assert_zero_privilege(value)
    elif isinstance(payload, (list, tuple)):
        for item in payload:
            assert_zero_privilege(item)


def _number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _xyz(value) -> bool:
    return isinstance(value, list) and len(value) == 3 and all(_number(x) for x in value)


def validate_payload(payload: dict) -> None:
    """Validate the versioned-by-shape observation and candidate selector contract."""
    assert_zero_privilege(payload)
    counters = ("step_t", "policy_steps", "closed_streak")
    distances = ("finger_gap_m", "recent_net_disp_m", "recent_path_len_m")
    keys = {*counters, *distances, "trigger_reason", "tcp_xyz", "tcp_history_tail", "wm_candidates"}
    if not isinstance(payload, dict) or set(payload) != keys:
        raise ValueError("Invalid selector payload fields")
    tail, table = payload["tcp_history_tail"], payload["wm_candidates"]
    if (any(type(payload[k]) is not int or payload[k] < 0 for k in counters)
            or any(not _number(payload[k]) for k in distances)
            or payload["trigger_reason"] not in REASONS or not _xyz(payload["tcp_xyz"])
            or not isinstance(tail, list) or not 1 <= len(tail) <= 6 or not all(map(_xyz, tail))
            or not isinstance(table, list) or not 1 <= len(table) <= 8):
        raise ValueError("Invalid selector telemetry")
    ids = set()
    probs = ("p_bilateral", "p_release", "p_plate_contact")
    for row in table:
        if not isinstance(row, dict) or set(row) != {
            "id", "name", "goal_gap_m", *probs, "pred_tcp_end", "jaw_pattern",
        }:
            raise ValueError("Invalid selector candidate fields")
        i, jaw = row["id"], row["jaw_pattern"]
        if (type(i) is not int or not 0 <= i < len(CANDIDATE_NAMES) or i in ids
                or row["name"] != CANDIDATE_NAMES[i] or not _number(row["goal_gap_m"])
                or any(not _number(row[k]) or not 0 <= row[k] <= 1 for k in probs)
                or not _xyz(row["pred_tcp_end"]) or not isinstance(jaw, list) or len(jaw) != 8
                or any(type(j) is not int or j not in (-1, 1) for j in jaw)):
            raise ValueError("Invalid selector candidate values")
        ids.add(i)


def validate_selection(result: dict, allowed_ids) -> tuple[str, int, int]:
    assert_zero_privilege(result)
    if not isinstance(result, dict) or set(result) != {"diagnosis", "candidate_id", "override_steps"}:
        raise ValueError("Invalid selector response fields")
    diagnosis, candidate_id, steps = (result[k] for k in ("diagnosis", "candidate_id", "override_steps"))
    if (not isinstance(diagnosis, str) or not 0 < len(diagnosis.strip()) <= 500
            or type(candidate_id) is not int or not 0 <= candidate_id < len(CANDIDATE_NAMES)
            or candidate_id not in allowed_ids or type(steps) is not int or not 4 <= steps <= 8):
        raise ValueError("Invalid selector choice")
    return diagnosis, candidate_id, steps


def post_external_selector(url: str, payload: dict, timeout: float) -> tuple[str, int, int]:
    """Send only allowlisted observations to a generic HTTP JSON selector."""
    validate_payload(payload)
    target = urlsplit(url)
    if (target.scheme not in ("http", "https") or not target.hostname
            or target.username is not None or target.password is not None or target.fragment):
        raise ValueError("Expected an HTTP(S) selector URL")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Expected a positive finite timeout")
    connection = http.client.HTTPConnection if target.scheme == "http" else http.client.HTTPSConnection
    client = connection(target.hostname, target.port, timeout=timeout)
    try:
        path = target.path or "/"
        if target.query:
            path += "?" + target.query
        client.request("POST", path, json.dumps(payload, allow_nan=False).encode("utf-8"),
                       {"Content-Type": "application/json"})
        with client.getresponse() as response:
            if response.status != 200:
                raise ValueError(f"Selector returned HTTP {response.status}")
            data = response.read(16_385)
        if len(data) > 16_384:
            raise ValueError("Selector response exceeded 16 KiB")
        result = json.loads(data)
    finally:
        client.close()
    return validate_selection(result, {item["id"] for item in payload["wm_candidates"]})


def safe_output_path(path: Path, *, output_dir: Path | None = None) -> Path:
    """Keep result writes in a dedicated directory away from repository source."""
    package = Path(__file__).resolve().parents[1]
    repo = package.parent
    protected = {
        package.name.casefold(), "exwm_tcc", "exwm_core", "exwm_joint", "configs",
        "tools", "tests", "examples", "sha256sums", "readme.md", "reports", ".git",
    }
    path = Path(path)
    target = path.resolve()
    allowed = (Path(output_dir) if output_dir is not None else path.parent).resolve()
    for candidate in (path.absolute(), target, allowed):
        if candidate == repo or candidate in repo.parents:
            raise ValueError(f"Choose a dedicated output directory: {candidate}")
        if candidate.is_relative_to(repo):
            parts = candidate.relative_to(repo).parts
            if parts[0].casefold() in protected:
                raise ValueError(f"Result path overlaps a protected repository path: {candidate}")
    if not target.is_relative_to(allowed):
        raise ValueError(f"Result path is outside the output directory: {target}")
    return target
