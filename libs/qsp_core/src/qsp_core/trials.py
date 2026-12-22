"""Trial registry: an append-only, hash-chained ledger of every parameter configuration a strategy evaluated.

The Deflated Sharpe Ratio needs two numbers that a researcher is tempted to forget: how many configurations were
tried (``N``) and how much their Sharpe ratios varied (``var_sr``). The platform records both itself. Each
evaluation of a configuration on a snapshot is one line; the configuration is identified by the SHA-256 of its
canonical parameters, so re-running the same grid does not inflate ``N``, while every new configuration does,
for good.

Each line carries the hash of the previous one. Editing or deleting a past line breaks the chain, and
:meth:`TrialLedger.verify` reports where.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import threading
import uuid
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

GENESIS = "0" * 64
_MODULE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
log = logging.getLogger("qsp.trials")


class LedgerCorrupted(Exception):
    pass


def config_id(params: dict[str, Any]) -> str:
    """Stable identity of a parameter configuration: SHA-256 of its canonical JSON (first 16 hex digits)."""
    canon = json.dumps(params, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canon.encode()).hexdigest()[:16]


def _line_hash(body: dict[str, Any]) -> str:
    canon = json.dumps(body, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canon.encode()).hexdigest()


class TrialLedger:
    """One JSON-lines file per module under ``root``."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[int, int, list[dict[str, Any]]]] = {}

    def path(self, module_id: str) -> Path:
        if not _MODULE_ID_RE.fullmatch(module_id):
            raise ValueError(f"invalid module_id for trial ledger path: {module_id!r}")
        return self.root / f"{module_id}.jsonl"

    def _entries_unlocked(self, module_id: str) -> list[dict[str, Any]]:
        p = self.path(module_id)
        if not p.exists():
            self._cache.pop(module_id, None)
            return []
        st = p.stat()
        sig = (st.st_mtime_ns, st.st_size)
        hit = self._cache.get(module_id)
        if hit is not None and (hit[0], hit[1]) == sig:
            return hit[2]
        raw_lines = p.read_bytes().splitlines()
        while raw_lines and (not raw_lines[-1].strip() or set(raw_lines[-1]) <= {0}):
            log.warning("%s: ignoring trailing empty/NUL crash bytes in trial ledger", module_id)
            raw_lines.pop()
        parsed = [json.loads(line.decode("utf-8")) for line in raw_lines if line.strip()]
        self._cache[module_id] = (sig[0], sig[1], parsed)
        return parsed

    def entries(self, module_id: str) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._entries_unlocked(module_id))

    def record(self, module_id: str, trials: Iterable[dict[str, Any]], context: dict[str, Any]) -> list[dict]:
        """Append one line per evaluated configuration. ``trials``: dicts with ``params`` and ``sharpe`` (per
        period), optional ``n_obs``; ``context``: run_id, snapshot_hash, data_mode."""
        with self._lock:
            existing = self._entries_unlocked(module_id)
            prev = existing[-1]["hash"] if existing else GENESIS
            seq = len(existing)
            now = datetime.now(UTC).isoformat()
            new = []
            for t in trials:
                body = {
                    "seq": seq,
                    "module_id": module_id,
                    "config_id": config_id(t["params"]),
                    "params": t["params"],
                    "sharpe": _num(t.get("sharpe")),
                    "n_obs": int(t.get("n_obs", 0)),
                    "run_id": context.get("run_id"),
                    "snapshot_hash": context.get("snapshot_hash"),
                    "data_mode": context.get("data_mode"),
                    "recorded_at": now,
                    "prev": prev,
                }
                body["hash"] = _line_hash(body)
                prev, seq = body["hash"], seq + 1
                new.append(body)
            p = self.path(module_id)
            merged = [*existing, *new]
            tmp = p.with_suffix(f".jsonl.{uuid.uuid4().hex[:6]}.tmp")
            try:
                with tmp.open("w", encoding="utf-8") as fh:
                    for body in merged:
                        fh.write(json.dumps(body, sort_keys=True) + "\n")
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp, p)
            except BaseException:
                if tmp.exists():
                    tmp.unlink(missing_ok=True)
                raise
            st = p.stat()
            self._cache[module_id] = (st.st_mtime_ns, st.st_size, merged)
            return new

    def verify(self, module_id: str) -> int:
        """Check the hash chain; returns the number of lines or raises :class:`LedgerCorrupted`."""
        prev = GENESIS
        with self._lock:
            entries = self._entries_unlocked(module_id)
        for i, e in enumerate(entries):
            body = {k: v for k, v in e.items() if k != "hash"}
            if e.get("seq") != i or e.get("prev") != prev or _line_hash(body) != e.get("hash"):
                raise LedgerCorrupted(f"{module_id}: trial ledger broken at line {i}")
            prev = e["hash"]
        return len(entries)

    def summary(self, module_id: str, declared: int = 1, origin: str | None = None) -> dict[str, Any]:
        """``n_trials`` = distinct configurations ever evaluated (at least the manifest declaration);
        ``var_sr`` = cross-sectional variance of their latest per-period Sharpe ratios, optionally restricted to
        one data origin (simulated and real data must not share a variance)."""
        with self._lock:
            entries = self._entries_unlocked(module_id)
        latest: dict[str, dict[str, Any]] = {}
        for e in entries:
            latest[e["config_id"]] = e
        same = [e for e in latest.values() if origin is None or e.get("data_mode") == origin]
        srs = np.array([e["sharpe"] for e in same if e.get("sharpe") is not None], dtype=float)
        var_sr = float(np.var(srs, ddof=1)) if srs.size >= 2 else None
        distinct = len(latest)
        return {
            "n_trials": max(int(declared), distinct),
            "distinct_configs": distinct,
            "declared": int(declared),
            "evaluations": len(entries),
            "var_sr": var_sr,
            "head": entries[-1]["hash"] if entries else GENESIS,
        }


def _num(v: Any) -> float | None:
    if v is None:
        return None
    f = float(v)
    return f if math.isfinite(f) else None
