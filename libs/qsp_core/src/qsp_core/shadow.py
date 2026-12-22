"""Local append-only SHA-256 hash-chained Forward Paper Shadow Journal (M11.7, Gate G17, E34).

Records daily ``[online]`` target weights alongside snapshot hash & Merkle root with L1 weight drift and a
causal CUSUM drift alarm. Zero broker connectivity; stored strictly locally under gitignored ``.qsp/shadow/``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

GENESIS_HASH = "0" * 64
log = logging.getLogger("qsp.shadow")


def _canonical_json(obj: dict[str, Any]) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _entry_digest(entry: dict[str, Any]) -> str:
    body = {k: v for k, v in entry.items() if k != "entry_sha256"}
    return hashlib.sha256(_canonical_json(body).encode("utf-8")).hexdigest()


def l1_weight_drift(prev_w: dict[str, float], cur_w: dict[str, float]) -> float:
    """Compute exact L1 turnover/drift ``sum_i |w_t,i - w_{t-1,i}|``."""
    keys = set(prev_w) | set(cur_w)
    return float(sum(abs(float(cur_w.get(k, 0.0)) - float(prev_w.get(k, 0.0))) for k in keys))


class ShadowJournal:
    def __init__(self, root_dir: Path | str = ".qsp/shadow") -> None:
        self.root = Path(root_dir)
        self.path = self.root / "journal.jsonl"

    def entries(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        raw_lines = self.path.read_bytes().splitlines()
        while raw_lines and (not raw_lines[-1].strip() or set(raw_lines[-1]) <= {0}):
            log.warning("shadow journal: ignoring trailing empty/NUL crash bytes")
            raw_lines.pop()
        out: list[dict[str, Any]] = []
        for line in raw_lines:
            s = line.decode("utf-8").strip()
            if s:
                out.append(json.loads(s))
        return out

    def record(
        self,
        *,
        as_of: str,
        data_mode: str,
        snapshot_hash: str,
        merkle_root: str,
        weights: dict[str, float],
        source_module: str = "allocator",
        cusum_drift_ref: float = 0.05,
        cusum_threshold: float = 0.25,
    ) -> dict[str, Any]:
        """Append one hash-chained shadow-journal record with L1 drift & causal CUSUM update."""
        prev_entries = self.entries()
        prev = prev_entries[-1] if prev_entries else None
        prev_hash = str(prev["entry_sha256"]) if prev else GENESIS_HASH
        prev_weights = {str(k): float(v) for k, v in (prev.get("weights") or {}).items()} if prev else {}
        for k, v in weights.items():
            fv = float(v)
            if not math.isfinite(fv):
                raise ValueError(f"non-finite shadow weight for {k!r}: {v!r}")
        norm_weights = {str(k): round(float(v), 12) for k, v in sorted(weights.items())}

        drift = l1_weight_drift(prev_weights, norm_weights) if prev else 0.0
        prev_cusum = float(prev.get("cusum_stat") or 0.0) if prev else 0.0
        cusum_stat = max(0.0, prev_cusum + (drift - float(cusum_drift_ref))) if prev else 0.0
        cusum_alarm = bool(cusum_stat >= float(cusum_threshold))

        entry: dict[str, Any] = {
            "seq": (int(prev["seq"]) + 1) if prev else 1,
            "recorded_at": datetime.now(UTC).isoformat(),
            "as_of": str(as_of),
            "data_mode": str(data_mode),
            "source_module": str(source_module),
            "snapshot_hash": str(snapshot_hash),
            "merkle_root": str(merkle_root),
            "weights": norm_weights,
            "l1_drift": round(drift, 12),
            "cusum_stat": round(cusum_stat, 12),
            "cusum_threshold": float(cusum_threshold),
            "cusum_alarm": cusum_alarm,
            "prev_sha256": prev_hash,
        }
        entry["entry_sha256"] = _entry_digest(entry)

        self.root.mkdir(parents=True, exist_ok=True)
        merged = [*prev_entries, entry]
        tmp = self.path.with_suffix(f".jsonl.{uuid.uuid4().hex[:6]}.tmp")
        try:
            with tmp.open("w", encoding="utf-8") as fh:
                for item in merged:
                    fh.write(_canonical_json(item) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self.path)
        except BaseException:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            raise
        return entry

    def verify_and_status(self) -> dict[str, Any]:
        """Verify entire SHA-256 hash chain from genesis and summarize latest drift/CUSUM status."""
        items = self.entries()
        expected_prev = GENESIS_HASH
        intact = True
        broken_seq: int | None = None
        for idx, item in enumerate(items, start=1):
            if item.get("prev_sha256") != expected_prev:
                intact = False
                broken_seq = idx
                break
            digest = _entry_digest(item)
            if item.get("entry_sha256") != digest:
                intact = False
                broken_seq = idx
                break
            expected_prev = digest

        latest = items[-1] if items else None
        return {
            "journal_path": str(self.path),
            "entries": len(items),
            "chain_intact": intact,
            "broken_seq": broken_seq,
            "head_sha256": latest.get("entry_sha256") if latest else None,
            "latest": latest,
            "broker_connected": False,
            "note": "Local read-only forward paper shadow journal (zero broker execution).",
        }
