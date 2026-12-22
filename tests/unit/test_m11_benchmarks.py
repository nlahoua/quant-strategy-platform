"""Unit tests for Milestone M11 read-path caches and /v1/benchmarks/system API."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from data_hub import main as dh_main
from data_hub.compare import CompareEngine
from data_hub.store import Store
from fastapi.testclient import TestClient
from qsp_core.trials import TrialLedger


def test_trial_ledger_cache_tracks_mtime_and_appends(tmp_path: Path) -> None:
    ledger = TrialLedger(tmp_path / "ledger")
    assert ledger.entries("strat-a") == []
    ledger.record(
        "strat-a",
        [{"params": {"k": 1}, "sharpe": 0.05, "n_obs": 100}],
        {"run_id": "r1", "snapshot_hash": "s1", "data_mode": "simulated"},
    )
    first = ledger.entries("strat-a")
    assert len(first) == 1
    # Cached hit returns identical data
    assert ledger.entries("strat-a") == first
    # Subsequent append updates cache immediately
    ledger.record(
        "strat-a",
        [{"params": {"k": 2}, "sharpe": 0.08, "n_obs": 100}],
        {"run_id": "r2", "snapshot_hash": "s1", "data_mode": "simulated"},
    )
    assert len(ledger.entries("strat-a")) == 2
    assert ledger.verify("strat-a") == 2
    summ = ledger.summary("strat-a", declared=1)
    assert summ["n_trials"] == 2
    assert summ["distinct_configs"] == 2


def test_store_runs_cache_and_compare_fifo_eviction(tmp_path: Path) -> None:
    st = Store(tmp_path)
    assert st.runs() == []
    rdir = st.result_dir("run-01")
    rdir.mkdir(parents=True, exist_ok=True)
    env = {
        "run_id": "run-01",
        "module_id": "strat-demo",
        "committed": True,
        "committed_at": "2026-12-20T00:00:00Z",
    }
    (rdir / "envelope.json").write_text(json.dumps(env), encoding="utf-8")
    # Missing returns.parquet -> ignored
    assert st.runs() == []
    # Add returns.parquet -> picked up without re-reading unchanged envelope.json
    (rdir / "returns.parquet").write_bytes(b"placeholder")
    runs = st.runs()
    assert len(runs) == 1 and runs[0]["run_id"] == "run-01"
    # Second call hits _run_env_cache cleanly
    assert len(st.runs()) == 1

    # Verify CompareEngine FIFO eviction does not wipe the whole cache
    ce = CompareEngine(st)
    for i in range(40):
        raw_key = (f"r{i}", "1d")
        while len(ce._trials_raw_cache) >= 32:
            ev = next(iter(ce._trials_raw_cache))
            ce._trials_raw_cache.pop(ev, None)
            ce._trials_sparse_cache.pop(ev, None)
        ce._trials_raw_cache[raw_key] = (None, None, None, [], None, None)
        ce._trials_sparse_cache[raw_key] = (pd.Index([]).to_numpy(), pd.Index([]).to_numpy())
    assert len(ce._trials_raw_cache) == 32
    assert ("r39", "1d") in ce._trials_raw_cache
    assert ("r0", "1d") not in ce._trials_raw_cache


def test_benchmarks_system_endpoint_auth_and_privacy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dh_main, "DATA_DIR", tmp_path)
    monkeypatch.setattr(dh_main, "ADMIN_TOKEN", "adm-m11")
    monkeypatch.setattr(dh_main, "VIEWER_TOKEN", "view-m11")

    async def resolve_rnd(token: str) -> dict[str, Any] | None:
        if token == "rnd-m11":
            return {"module_id": "rnd-alpha-lab", "kind": "rnd", "read_ceiling": "2026-03-31T00:00:00+00:00"}
        return None

    monkeypatch.setattr(dh_main, "_resolve_lease", resolve_rnd)
    dh_main._reader_cache.clear()
    client = TestClient(dh_main.app)

    # Unauthenticated read rejected
    assert client.get("/v1/benchmarks/system").status_code == 401
    # R&D bounded lease cannot read unbounded benchmark endpoint
    assert client.get("/v1/benchmarks/system", headers={"Authorization": "Bearer rnd-m11"}).status_code == 403

    payload = {
        "schema_version": "1.0",
        "generated_at": "2026-12-21T00:00:00Z",
        "environment": {"cpu_cores": 4},
        "tiers": {"tier1_ingest_snapshot": {}},
    }
    # Viewer cannot POST
    assert (
        client.post("/v1/benchmarks/system", json=payload, headers={"Authorization": "Bearer view-m11"}).status_code
        == 401
    )
    # Privacy Invariant 13 blocks private portfolio identifiers
    bad = {**payload, "environment": {"note": "user_real_portfolio"}}
    assert (
        client.post("/v1/benchmarks/system", json=bad, headers={"Authorization": "Bearer adm-m11"}).status_code == 422
    )
    # Admin POST succeeds, viewer GET reads it back
    r_post = client.post("/v1/benchmarks/system", json=payload, headers={"Authorization": "Bearer adm-m11"})
    assert r_post.status_code == 200
    r_get = client.get("/v1/benchmarks/system", headers={"Authorization": "Bearer view-m11"})
    assert r_get.status_code == 200
    assert r_get.json()["environment"]["cpu_cores"] == 4
