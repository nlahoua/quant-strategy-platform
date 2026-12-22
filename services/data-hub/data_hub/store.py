"""Content-addressed Parquet store: partitions, ingest sessions, immutable snapshots, results.

Layout under ``root``::

    objects/<sha256>.parquet            immutable partitions (named by content hash)
    sessions/<id>.json                  open / closed ingest sessions
    heads/<mode>/<capability>.json      current partition set per data mode (replace: last session; append: all)
    snapshots/<root-hash>.json          snapshot manifests (Merkle root over partition hashes)
                                        hybrid snapshots overlay routed heads (online) on the simulated heads
    quarantine/<capability>/<id>.parquet
    results/<run_id>/{envelope.json,returns.parquet,signals.parquet}
    state.json                          mode, seed, active / replay snapshots
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import re
import tarfile
import tempfile
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from qsp_core.arrowio import content_hash
from qsp_core.contract import (
    CAPABILITY_KEYS,
    CAPABILITY_RTOL,
    PARTITIONED_CAPABILITIES,
    STRICT_LAG_CAPABILITIES,
)
from qsp_core.quality import canonical

log = logging.getLogger("qsp.store")

WRITE_MODES = ("replace", "append")
NATIVE_MODES = ("simulated", "online")  # modes a source ingests in; hybrid and replay are compositions
_OBJECT_NAME = re.compile(r"^objects/([0-9a-f]{64})\.parquet$")


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{uuid.uuid4().hex[:6]}.tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str), encoding="utf-8")
    os.replace(tmp, path)


def _read_json(path: Path, default: Any = None) -> Any:
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return default
    if not raw or not raw.strip(b"\x00 \t\r\n"):
        log.warning("ignoring empty/NUL-truncated JSON file %s", path)
        return default
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        log.warning("ignoring corrupt JSON file %s (%s)", path, exc)
        return default


def merkle_root(leaves: list[str]) -> str:
    """Binary Merkle root of hex digests (duplicating the last leaf on odd levels)."""
    level = [bytes.fromhex(x) for x in leaves] or [hashlib.sha256(b"").digest()]
    while len(level) > 1:
        if len(level) % 2:
            level.append(level[-1])
        level = [hashlib.sha256(level[i] + level[i + 1]).digest() for i in range(0, len(level), 2)]
    return level[0].hex()


class SnapshotError(RuntimeError):
    pass


def connect() -> duckdb.DuckDBPyConnection:
    """One in-memory DuckDB connection per query: thread-safe and bounded (container memory limit)."""
    return duckdb.connect(config={"memory_limit": os.environ.get("QSP_DUCKDB_MEMORY", "512MB"), "threads": 2})


def iso_utc(v: Any) -> Any:
    return v.isoformat() + "Z" if isinstance(v, datetime) else v


class Store:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        for sub in ("objects", "sessions", "heads", "snapshots", "quarantine", "results", "calibration"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._run_env_cache: dict[str, tuple[int, bool, dict[str, Any] | None]] = {}

    # ---- state ------------------------------------------------------------------------------
    def state(self) -> dict[str, Any]:
        default = {"mode": "simulated", "rng_seed": 2026, "active_snapshots": {}, "replay_snapshot": None}
        return {**default, **(_read_json(self.root / "state.json", {}) or {})}

    def update_state(self, **changes: Any) -> dict[str, Any]:
        with self._lock:
            st = self.state()
            st.update(changes)
            st["updated_at"] = _now()
            _write_json(self.root / "state.json", st)
            return st

    def current_snapshot(self, mode: str | None = None) -> str | None:
        st = self.state()
        mode = mode or st["mode"]
        return st["replay_snapshot"] if mode == "replay" else st["active_snapshots"].get(mode)

    # ---- partitions & sessions ----------------------------------------------------------------
    def put_partition(self, table: pa.Table) -> str:
        tmp = self.root / "objects" / f".{uuid.uuid4().hex[:12]}.tmp"
        pq.write_table(table, tmp, compression="zstd")
        # Read via in-memory buffer so no mmap handle remains open on Windows during os.replace().
        digest = content_hash(pq.read_table(pa.BufferReader(tmp.read_bytes())))
        path = self.root / "objects" / f"{digest}.parquet"
        if path.exists():
            tmp.unlink(missing_ok=True)
        else:
            os.replace(tmp, path)
        return digest

    def object_path(self, digest: str) -> Path:
        return self.root / "objects" / f"{digest}.parquet"

    def open_session(
        self, module_id: str, data_mode: str, rng_seed: int | None, run_id: str, write: str = "replace"
    ) -> dict:
        if data_mode not in NATIVE_MODES:
            raise SnapshotError(f"cannot ingest in mode {data_mode} (sources ingest in {NATIVE_MODES})")
        if write not in WRITE_MODES:
            raise SnapshotError(f"write must be one of {WRITE_MODES}")
        session: dict[str, Any] = {
            "session_id": uuid.uuid4().hex,
            "module_id": module_id,
            "data_mode": data_mode,
            "write": write,
            "rng_seed": rng_seed,
            "run_id": run_id,
            "opened_at": _now(),
            "status": "open",
            "partitions": {},
            "rows": {},
            "quarantined": {},
            "unchanged": {},
            "revisions": {},
        }
        _write_json(self.root / "sessions" / f"{session['session_id']}.json", session)
        return session

    def session(self, session_id: str) -> dict:
        s = _read_json(self.root / "sessions" / f"{session_id}.json")
        if s is None:
            raise SnapshotError("unknown session")
        return s

    @staticmethod
    def _head_filename(unit: str) -> str:
        return f"{unit.replace('/', '__')}.json"

    @staticmethod
    def _unit_parts(unit: str) -> tuple[str, str | None]:
        if "/" in unit:
            cap, part = unit.split("/", 1)
            return cap, part
        return unit, None

    def head(self, data_mode: str, unit: str) -> dict | None:
        return _read_json(self.root / "heads" / data_mode / self._head_filename(unit))

    def _known_files(self, s: dict, unit: str) -> list[str]:
        """Partitions an append session is compared against: its own head (same module) plus its earlier batches."""
        head = self.head(s["data_mode"], unit)
        parts = list(head["partitions"]) if head and head.get("module_id") == s["module_id"] else []
        parts += s["partitions"].get(unit, [])
        return [str(self.object_path(d)) for d in dict.fromkeys(parts)]

    @staticmethod
    def _col_equal(a: pd.Series, b: pd.Series, rtol: float) -> np.ndarray:
        if pd.api.types.is_float_dtype(a) or pd.api.types.is_float_dtype(b):
            return np.isclose(
                a.to_numpy(dtype=float, na_value=np.nan),
                b.to_numpy(dtype=float, na_value=np.nan),
                rtol=rtol,
                atol=1e-12,
                equal_nan=True,
            )
        if pd.api.types.is_object_dtype(a) or pd.api.types.is_object_dtype(b):
            out = np.empty(len(a), dtype=bool)
            for idx, (va, vb) in enumerate(zip(a.tolist(), b.tolist(), strict=True)):
                if isinstance(va, (list, np.ndarray)) or isinstance(vb, (list, np.ndarray)):
                    la = list(va) if isinstance(va, (list, np.ndarray)) else []
                    lb = list(vb) if isinstance(vb, (list, np.ndarray)) else []
                    out[idx] = la == lb
                elif pd.isna(va) and pd.isna(vb):
                    out[idx] = True
                else:
                    out[idx] = bool(va == vb)
            return out
        return (a.fillna("__QSP_NULL__").to_numpy() == b.fillna("__QSP_NULL__").to_numpy()).astype(bool)

    def _changes(
        self, capability: str, files: list[str], valid: pa.Table, seen_at: pd.Timestamp
    ) -> tuple[pa.Table, int, int]:
        """Change detection of an append batch: drop rows identical to the visible version of their key, stamp
        changed values as revisions known from ``seen_at`` (unless the source already dated them later)."""
        if not files or not valid.num_rows:
            return valid, 0, 0
        key = [*CAPABILITY_KEYS[capability], "event_time"]
        pk_col = CAPABILITY_KEYS[capability][0]
        values = [c for c in valid.column_names if c not in (*key, "knowledge_time")]
        inc = valid.to_pandas()
        with connect() as con:
            known = con.execute(
                f"""
                SELECT * FROM read_parquet($files)
                WHERE list_contains($keys, {pk_col}) AND event_time BETWEEN $lo AND $hi
                QUALIFY row_number() OVER (PARTITION BY {", ".join(key)} ORDER BY knowledge_time DESC) = 1
                """,
                {
                    "files": files,
                    "keys": sorted(inc[pk_col].unique().tolist()),
                    "lo": inc["event_time"].min().to_pydatetime(),
                    "hi": inc["event_time"].max().to_pydatetime(),
                },
            ).df()
        if known.empty:
            return valid, 0, 0
        m = inc.merge(known, on=key, how="left", suffixes=("", "_known"), indicator=True)
        matched = (m["_merge"] == "both").to_numpy()
        same = matched.copy()
        rtol = CAPABILITY_RTOL[capability]
        for c in values:
            same &= self._col_equal(m[c], m[f"{c}_known"], rtol)
        revised = matched & ~same
        # a revision becomes known when the platform first sees it – strictly after the version it supersedes
        first_seen = pd.Series(seen_at, index=m.index)
        first_seen = first_seen.where(
            first_seen > m["knowledge_time_known"], m["knowledge_time_known"] + pd.Timedelta(microseconds=1)
        )
        kt = m["knowledge_time"].where(~revised | (m["knowledge_time"] > m["knowledge_time_known"]), first_seen)
        if capability in STRICT_LAG_CAPABILITIES:
            min_kt = m["event_time"] + pd.Timedelta(microseconds=1)
            m["knowledge_time"] = kt.where(kt > m["event_time"], min_kt)
        else:
            m["knowledge_time"] = kt.where(kt >= m["event_time"], m["event_time"])
        out = m.loc[~same, valid.column_names]
        table = pa.Table.from_pandas(out, schema=valid.schema, preserve_index=False)
        return canonical(capability, table), int(same.sum()), int(revised.sum())

    def add_batch(self, session_id: str, capability: str, valid: pa.Table, quarantine: pa.Table) -> dict:
        with self._lock:
            s = self.session(session_id)
            if s["status"] != "open":
                raise SnapshotError("session is closed")
            accepted = unchanged = revisions = 0
            if capability in PARTITIONED_CAPABILITIES and valid.num_rows:
                part_col, _ = PARTITIONED_CAPABILITIES[capability]
                col_vals = sorted(set(valid.column(part_col).to_pylist()))
                import pyarrow.compute as pc

                chunks = [(f"{capability}/{pv}", valid.filter(pc.equal(valid.column(part_col), pv))) for pv in col_vals]
            else:
                chunks = [(capability, valid)]
            seen_at = pd.Timestamp.now(tz="UTC").tz_localize(None).floor("s")
            for unit, chunk in chunks:
                u_unch = u_rev = 0
                if s.get("write") == "append" and chunk.num_rows:
                    chunk, u_unch, u_rev = self._changes(capability, self._known_files(s, unit), chunk, seen_at)
                if chunk.num_rows:
                    digest = self.put_partition(chunk)
                    s["partitions"].setdefault(unit, []).append(digest)
                    s["rows"][unit] = s["rows"].get(unit, 0) + chunk.num_rows
                    accepted += chunk.num_rows
                s["partitions"].setdefault(unit, [])
                s.setdefault("unchanged", {})[unit] = s.get("unchanged", {}).get(unit, 0) + u_unch
                s.setdefault("revisions", {})[unit] = s.get("revisions", {}).get(unit, 0) + u_rev
                unchanged += u_unch
                revisions += u_rev
            if quarantine.num_rows:
                qdir = self.root / "quarantine" / capability
                qdir.mkdir(parents=True, exist_ok=True)
                pq.write_table(quarantine, qdir / f"{session_id}-{uuid.uuid4().hex[:6]}.parquet")
                s["quarantined"][capability] = s["quarantined"].get(capability, 0) + quarantine.num_rows
            _write_json(self.root / "sessions" / f"{session_id}.json", s)
            return {
                "accepted": accepted,
                "quarantined": quarantine.num_rows,
                "unchanged": unchanged,
                "revisions": revisions,
            }

    def close_session(self, session_id: str) -> dict:
        """Publish the session. replace: each capability/partition it delivered replaces its head.
        append: the session's new partitions are added to the head (if the head belongs to the same module)."""
        with self._lock:
            s = self.session(session_id)
            if s["status"] != "open":
                raise SnapshotError("session is closed")
            for unit, parts in s["partitions"].items():
                cap, part = self._unit_parts(unit)
                head = self.head(s["data_mode"], unit)
                append = s.get("write") == "append" and head is not None and head.get("module_id") == s["module_id"]
                if not parts and not append:
                    continue  # nothing delivered and nothing to extend
                if append and head is not None:
                    partitions = sorted(set(head["partitions"]) | set(parts))
                    rows = head.get("rows", 0) + s["rows"].get(unit, 0)
                else:
                    partitions = sorted(parts)
                    rows = s["rows"].get(unit, 0)
                _write_json(
                    self.root / "heads" / s["data_mode"] / self._head_filename(unit),
                    {
                        "unit": unit,
                        "capability": cap,
                        "partition": part,
                        "partitions": partitions,
                        "module_id": s["module_id"],
                        "data_mode": s["data_mode"],
                        "write": s.get("write", "replace"),
                        "session_id": session_id,
                        "rng_seed": s["rng_seed"],
                        "rows": rows,
                        "quarantined": s["quarantined"].get(cap, 0),  # of the latest delivery
                        "revisions": s.get("revisions", {}).get(unit, 0),
                        "published_at": _now(),
                    },
                )
            s["status"], s["closed_at"] = "closed", _now()
            _write_json(self.root / "sessions" / f"{session_id}.json", s)
            return s

    def coverage(self, data_mode: str, capability: str, module_id: str) -> dict[str, Any]:
        """Latest event_time per entity in the head(s) of a module (what an incremental fetch can skip)."""
        pk_col = CAPABILITY_KEYS[capability][0]
        heads = [
            h
            for unit, h in self._heads(data_mode).items()
            if (h.get("capability") or self._unit_parts(unit)[0]) == capability and h.get("module_id") == module_id
        ]
        all_parts = sorted({d for h in heads for d in h["partitions"]})
        if not heads or not all_parts:
            return {"capability": capability, "data_mode": data_mode, "symbols": {}, "rows": 0}
        files = [str(self.object_path(d)) for d in all_parts]
        with connect() as con:
            rows = con.execute(
                f"SELECT {pk_col}, max(event_time) FROM read_parquet(?) GROUP BY {pk_col} ORDER BY {pk_col}", [files]
            ).fetchall()
        return {
            "capability": capability,
            "data_mode": data_mode,
            "symbols": {sym: iso_utc(ts) for sym, ts in rows},
            "rows": sum(int(h.get("rows", 0)) for h in heads),
        }

    def quarantine(self, capability: str | None = None, limit: int = 20) -> dict[str, Any]:
        """Quarantined rows per capability: totals, reasons and the most recent examples."""
        out: dict[str, Any] = {}
        base = self.root / "quarantine"
        caps = [capability] if capability else sorted(p.name for p in base.iterdir() if p.is_dir())
        for cap in caps:
            files = sorted((base / cap).glob("*.parquet"), key=lambda p: p.stat().st_mtime)
            if not files:
                continue
            df = pd.concat([pq.read_table(f).to_pandas() for f in files], ignore_index=True)
            key = [c for c in df.columns if c != "reason"]
            distinct = df.drop_duplicates(subset=[*key, "reason"])
            reasons: dict[str, int] = {}
            for r in distinct["reason"]:
                for part in str(r).split(";"):
                    reasons[part] = reasons.get(part, 0) + 1
            sample = distinct.tail(limit).copy()
            for c in sample.columns:
                if pd.api.types.is_datetime64_any_dtype(sample[c]):
                    sample[c] = sample[c].map(lambda v: None if pd.isna(v) else v.isoformat() + "Z")
            out[cap] = {
                "rows": len(df),
                "distinct_rows": len(distinct),
                "deliveries": len(files),
                "reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1])),
                "latest": sample.astype(object).where(sample.notna(), None).to_dict(orient="records"),
            }
        return {"capabilities": out, "total_distinct": sum(v["distinct_rows"] for v in out.values())}

    # ---- snapshots ----------------------------------------------------------------------------
    def _heads(self, data_mode: str) -> dict[str, dict]:
        head_dir = self.root / "heads" / data_mode
        if not head_dir.exists():
            return {}
        out: dict[str, dict] = {}
        for p in sorted(head_dir.glob("*.json")):
            h = _read_json(p)
            if not h or not h.get("partitions"):
                continue
            unit = h.get("unit") or p.stem.replace("__", "/")
            cap, part = self._unit_parts(unit)
            out[unit] = {
                **h,
                "unit": unit,
                "capability": h.get("capability") or cap,
                "partition": h.get("partition") if "partition" in h else part,
                "data_mode": h.get("data_mode", data_mode),
            }
        return out

    def compose_hybrid(self, routing: dict[str, str]) -> dict[str, dict]:
        """Hybrid = the simulated heads, overlaid per capability or partition unit by the head of the routed source
        (any native mode). A route to a source that has not delivered yet is an error, never a silent fallback."""
        heads = self._heads("simulated")
        for target, module_id in sorted(routing.items()):
            found: list[dict[str, Any]] = []
            if "/" in target:
                for mode in NATIVE_MODES:
                    h = self._heads(mode).get(target)
                    if h and h.get("module_id") == module_id:
                        found.append(h)
                if not found:
                    raise SnapshotError(
                        f"hybrid route {target} -> {module_id}: {module_id} has not delivered {target} yet"
                    )
                heads[target] = max(found, key=lambda h: h["published_at"])
            else:
                for mode in NATIVE_MODES:
                    for _unit, h in self._heads(mode).items():
                        if h.get("capability") == target and h.get("module_id") == module_id:
                            found.append(h)
                if not found:
                    raise SnapshotError(
                        f"hybrid route {target} -> {module_id}: {module_id} has not delivered {target} yet"
                    )
                # Replace any existing simulated units for this capability with the routed module's units.
                for old_unit in [u for u, h in list(heads.items()) if h.get("capability") == target]:
                    heads.pop(old_unit, None)
                by_unit: dict[str, dict[str, Any]] = {}
                for h in found:
                    u = str(h.get("unit") or target)
                    if u not in by_unit or h["published_at"] > by_unit[u]["published_at"]:
                        by_unit[u] = h
                heads.update(by_unit)
        return heads

    @staticmethod
    def _leaves(data_mode: str, units: dict[str, dict]) -> list[str]:
        """Merkle leaves. In a hybrid snapshot the native mode of each unit is part of the leaf, so the
        provenance of every capability/partition is covered by the root hash."""
        if data_mode == "hybrid":
            parts = [f"{u}@{units[u]['data_mode']}:{d}" for u in sorted(units) for d in units[u]["partitions"]]
        else:
            parts = [f"{u}:{d}" for u in sorted(units) for d in units[u]["partitions"]]
        return [hashlib.sha256(x.encode()).hexdigest() for x in [f"mode:{data_mode}", *parts]]

    @staticmethod
    def _manifest_units(m: dict) -> dict[str, dict]:
        """Expand snapshot manifest capabilities back into Merkle leaf units (backward-compatible with v1)."""
        units: dict[str, dict] = {}
        for cap, v in sorted(m["capabilities"].items()):
            cap_mode = v.get("data_mode", m["data_mode"])
            if v.get("units"):
                for unit, uv in sorted(v["units"].items()):
                    units[unit] = {
                        "partitions": list(uv["partitions"]),
                        "data_mode": uv.get("data_mode", cap_mode),
                    }
            else:
                units[cap] = {"partitions": list(v["partitions"]), "data_mode": cap_mode}
        return units

    def commit(self, data_mode: str, routing: dict[str, str] | None = None, *, activate: bool = True) -> dict:
        """Freeze the current heads of ``data_mode`` into an immutable, hash-addressed snapshot."""
        with self._lock:
            if data_mode == "hybrid":
                heads = self.compose_hybrid(routing if routing is not None else self.state().get("routing") or {})
            elif data_mode in NATIVE_MODES:
                heads = self._heads(data_mode)
            else:
                raise SnapshotError(f"cannot commit in mode {data_mode}")
            if not heads:
                raise SnapshotError(f"no data ingested for mode {data_mode}")
            seeds = {h.get("rng_seed") for h in heads.values() if h["data_mode"] == "simulated"}
            root_hash = merkle_root(self._leaves(data_mode, heads))
            by_cap: dict[str, dict[str, dict]] = {}
            for unit, head in sorted(heads.items()):
                cap = str(head.get("capability") or self._unit_parts(unit)[0])
                by_cap.setdefault(cap, {})[unit] = head
            caps: dict[str, Any] = {}
            con = connect()
            for cap, cap_heads in sorted(by_cap.items()):
                all_parts = sorted({d for h in cap_heads.values() for d in h["partitions"]})
                files = [str(self.object_path(d)) for d in all_parts]
                pk_col = CAPABILITY_KEYS[cap][0]
                key_cols = ", ".join([*CAPABILITY_KEYS[cap], "event_time"])
                row = con.execute(
                    f"""
                    SELECT count(*), min(event_time), max(event_time), max(knowledge_time),
                           count(DISTINCT {pk_col}),
                           count(*) - count(DISTINCT ({key_cols}))
                    FROM read_parquet(?)
                    """,
                    [files],
                ).fetchone()
                assert row is not None  # aggregate query: always exactly one row
                sources = sorted({str(h.get("module_id")) for h in cap_heads.values() if h.get("module_id")})
                modes = sorted({str(h["data_mode"]) for h in cap_heads.values()})
                quarantined_cap = max((int(h.get("quarantined", 0)) for h in cap_heads.values()), default=0)
                entry: dict[str, Any] = {
                    "partitions": all_parts,
                    "rows": row[0],
                    "min_event_time": iso_utc(row[1]),
                    "max_event_time": iso_utc(row[2]),
                    "max_knowledge_time": iso_utc(row[3]),
                    "symbols": row[4],
                    "revisions": row[5],
                    "quarantined": quarantined_cap,
                    "source": sources[0] if len(sources) == 1 else ",".join(sources),
                    "data_mode": modes[0] if len(modes) == 1 else "hybrid",
                }
                if cap in PARTITIONED_CAPABILITIES or any(u != cap for u in cap_heads):
                    entry["units"] = {
                        u: {
                            "partitions": list(h["partitions"]),
                            "source": h.get("module_id"),
                            "data_mode": h["data_mode"],
                            "rows": int(h.get("rows", 0)),
                        }
                        for u, h in sorted(cap_heads.items())
                    }
                    entry["sources_by_partition"] = {
                        str(h.get("partition") or "default"): h.get("module_id") for h in cap_heads.values()
                    }
                caps[cap] = entry
            con.close()
            path = self.root / "snapshots" / f"{root_hash}.json"
            existing = _read_json(path)
            manifest = {
                "snapshot_hash": root_hash,
                "data_mode": data_mode,
                "rng_seed": next(iter(seeds)) if len(seeds) == 1 else None,
                "routing": {u: h.get("module_id") for u, h in sorted(heads.items())} if data_mode == "hybrid" else None,
                "capabilities": caps,
                "max_event_time": max(c["max_event_time"] for c in caps.values()),
                "quarantined": sum(c["quarantined"] for c in caps.values()),
                "created_at": existing["created_at"] if existing else _now(),
                "frozen": bool(existing and existing.get("frozen")),
            }
            _write_json(path, manifest)
            if activate:
                st = self.state()
                active = dict(st["active_snapshots"])
                active[data_mode] = root_hash
                self.update_state(active_snapshots=active)
            return manifest

    def snapshot(self, digest: str) -> dict:
        m = _read_json(self.root / "snapshots" / f"{digest}.json")
        if m is None:
            raise SnapshotError(f"unknown snapshot {digest}")
        return m

    def snapshots(self) -> list[dict]:
        out = [_read_json(p) for p in (self.root / "snapshots").glob("*.json")]
        return sorted(out, key=lambda m: m["created_at"], reverse=True)

    def verify(self, digest: str) -> dict:
        """Recompute every partition hash and the Merkle root – detects any tampering or bit rot."""
        return self._verify_manifest(self.snapshot(digest), self.object_path)

    def _verify_manifest(self, m: dict, locate) -> dict:
        bad = []
        units = self._manifest_units(m)
        for u in sorted(units):
            for d in units[u]["partitions"]:
                path = locate(d)
                if not Path(path).exists() or content_hash(pq.read_table(path)) != d:
                    bad.append(d)
        root_ok = merkle_root(self._leaves(m["data_mode"], units)) == m["snapshot_hash"]
        return {
            "snapshot_hash": m["snapshot_hash"],
            "verified": root_ok and not bad,
            "root_ok": root_ok,
            "corrupt": bad,
        }

    # ---- bundles: a frozen snapshot as one portable file (replay of online data on another machine) ----
    def export_bundle(self, digest: str) -> bytes:
        m = self.snapshot(digest)
        if not m.get("frozen"):
            raise SnapshotError(f"snapshot {digest[:12]} is not frozen – freeze it before exporting")
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:

            def add(name: str, data: bytes) -> None:
                info = tarfile.TarInfo(name)
                info.size, info.mtime, info.mode = len(data), 0, 0o644
                tar.addfile(info, io.BytesIO(data))

            add("snapshot.json", json.dumps(m, indent=2, sort_keys=True, default=str).encode())
            for d in sorted({d for c in m["capabilities"].values() for d in c["partitions"]}):
                add(f"objects/{d}.parquet", self.object_path(d).read_bytes())
        return buf.getvalue()

    def import_bundle(self, data: bytes) -> dict:
        """Accept a bundle only if every partition hashes to its name and the Merkle root matches the manifest."""
        with tempfile.TemporaryDirectory(dir=self.root) as tmp:
            staged: dict[str, Path] = {}
            manifest: dict | None = None
            try:
                tar = tarfile.open(fileobj=io.BytesIO(data), mode="r:")  # noqa: SIM115 – closed by the with below
            except tarfile.TarError as exc:
                raise SnapshotError(f"not a snapshot bundle: {exc}") from exc
            with tar:
                for member in tar:
                    if not member.isfile():
                        raise SnapshotError(f"bundle entry {member.name!r} is not a regular file")
                    fh = tar.extractfile(member)
                    assert fh is not None
                    if member.name == "snapshot.json":
                        manifest = json.loads(fh.read())
                    elif (match := _OBJECT_NAME.match(member.name)) is not None:
                        path = Path(tmp) / f"{match.group(1)}.parquet"
                        path.write_bytes(fh.read())
                        staged[match.group(1)] = path
                    else:
                        raise SnapshotError(f"unexpected bundle entry {member.name!r}")
            if manifest is None:
                raise SnapshotError("bundle has no snapshot.json")
            check = self._verify_manifest(manifest, lambda d: staged.get(d, Path(tmp) / "missing"))
            if not check["verified"]:
                raise SnapshotError(f"bundle failed verification: {check}")
            with self._lock:
                for d, path in staged.items():
                    if not self.object_path(d).exists():
                        os.replace(path, self.object_path(d))
                manifest["frozen"] = True
                manifest["imported_at"] = _now()
                _write_json(self.root / "snapshots" / f"{manifest['snapshot_hash']}.json", manifest)
            return {**manifest, "verification": check}

    def freeze(self, digest: str) -> dict:
        with self._lock:
            m = self.snapshot(digest)
            check = self.verify(digest)
            if not check["verified"]:
                raise SnapshotError(f"snapshot {digest} failed verification: {check}")
            m["frozen"] = True
            m["frozen_at"] = m.get("frozen_at") or _now()
            _write_json(self.root / "snapshots" / f"{digest}.json", m)
            return {**m, "verification": check}

    def files(self, digest: str, capability: str) -> list[str]:
        caps = self.snapshot(digest)["capabilities"]
        if capability not in caps:
            raise SnapshotError(f"capability {capability} not in snapshot {digest[:12]}")
        return [str(self.object_path(d)) for d in caps[capability]["partitions"]]

    # ---- results ------------------------------------------------------------------------------
    def result_dir(self, run_id: str) -> Path:
        return self.root / "results" / run_id

    def runs(self) -> list[dict]:
        rdir = self.root / "results"
        if not rdir.exists():
            return []
        out = []
        with self._lock:
            for d in rdir.iterdir():
                if not d.is_dir():
                    continue
                env_path = d / "envelope.json"
                if not env_path.exists():
                    continue
                mtime = env_path.stat().st_mtime_ns
                key = d.name
                cached = self._run_env_cache.get(key)
                if cached is not None and cached[0] == mtime:
                    has_ret = cached[1]
                    env = cached[2]
                    if not has_ret and (d / "returns.parquet").exists():
                        has_ret = True
                        self._run_env_cache[key] = (mtime, has_ret, env)
                else:
                    env = _read_json(env_path)
                    has_ret = (d / "returns.parquet").exists()
                    self._run_env_cache[key] = (mtime, has_ret, env)
                if env and env.get("committed") and has_ret:
                    out.append(env)
        return sorted(out, key=lambda e: e["committed_at"])
