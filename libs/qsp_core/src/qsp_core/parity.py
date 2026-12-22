"""Automatic Shadow-Journal vs. Replay(online) Parity Checker (M11.10, Gate G20, E37).

Compares weights recorded at ``as_of = t`` in the local Forward Paper Shadow Journal against weights
recomputed from a frozen ``replay(online)`` snapshot at identical ``as_of = t`` (target ``max_diff <= 1e-12``),
flagging silent vendor back-adjustments/revisions explicitly.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime
from typing import Any


def _normalize_iso_utc(raw: Any) -> str | None:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return dt.astimezone(UTC).isoformat().replace("+00:00", "Z")
    except ValueError:
        return s


def check_replay_parity(
    shadow_entry: dict[str, Any],
    replay_weights: dict[str, float],
    *,
    tol: float = 1e-12,
    vendor_revisions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compare shadow-journal weights against frozen replay weights within ``tol``."""
    raw_sw = shadow_entry.get("weights") or {}
    raw_rw = replay_weights or {}
    non_finite: list[str] = []
    sw: dict[str, float] = {}
    rw: dict[str, float] = {}
    for k, v in raw_sw.items():
        fv = float(v)
        if not math.isfinite(fv):
            non_finite.append(f"shadow:{k}")
        else:
            sw[str(k)] = fv
    for k, v in raw_rw.items():
        fv = float(v)
        if not math.isfinite(fv):
            non_finite.append(f"replay:{k}")
        else:
            rw[str(k)] = fv

    keys = sorted(set(sw) | set(rw))
    diffs: dict[str, float] = {}
    max_diff = 0.0
    for k in keys:
        d = abs(sw.get(k, 0.0) - rw.get(k, 0.0))
        diffs[k] = d
        if d > max_diff:
            max_diff = d
    revs = list(vendor_revisions or [])
    if non_finite:
        passed = False
        status = "non_finite_weight"
    elif max_diff <= float(tol):
        passed = True
        status = "exact_parity"
    elif revs:
        passed = False
        status = "vendor_revision_detected"
    else:
        passed = False
        status = "parity_mismatch"
    return {
        "as_of": _normalize_iso_utc(shadow_entry.get("as_of")),
        "snapshot_hash": shadow_entry.get("snapshot_hash"),
        "tol": float(tol),
        "max_abs_diff": max_diff,
        "passed": passed,
        "status": status,
        "non_finite": non_finite,
        "symbol_diffs": {k: v for k, v in diffs.items() if v > 0.0},
        "vendor_revisions": revs,
    }
