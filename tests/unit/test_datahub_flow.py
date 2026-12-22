"""End-to-end through the data-hub API on the host: ingest -> quarantine -> snapshot -> causal reads ->
provenance-checked results -> compare-engine (incl. the cross-mode guard)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from qsp_core import sim
from qsp_core.arrowio import frame_to_table, ipc_to_table, table_to_ipc
from qsp_core.contract import CAPABILITY_SCHEMAS, RETURNS_SCHEMA, SIGNALS_SCHEMA, TRIALS_SCHEMA, returns_schema
from qsp_core.trials import config_id

ADMIN = {"Authorization": "Bearer test-admin-token"}


@pytest.fixture(scope="module")
def hub():
    from data_hub import main

    ingest = TestClient(main.ingest_app)
    compute = TestClient(main.app, headers=ADMIN)  # every read carries a token (invariant 5)
    market = sim.generate_market(2026)
    sess = ingest.post(
        "/v1/ingest/sessions/open",
        json={"module_id": "simulator", "data_mode": "simulated", "rng_seed": 2026, "run_id": "r1"},
    ).json()
    totals = {"accepted": 0, "quarantined": 0}
    for cap, df in market.items():
        for _, part in df.groupby("symbol"):
            body = table_to_ipc(frame_to_table(part, CAPABILITY_SCHEMAS[cap]), {"session_id": sess["session_id"]})
            res = ingest.post(f"/v1/ingest/{cap}", content=body).json()
            totals["accepted"] += res["accepted"]
            totals["quarantined"] += res["quarantined"]
    ingest.post("/v1/ingest/sessions/close", json={"session_id": sess["session_id"]})
    snap = compute.post("/v1/snapshots/commit", json={"data_mode": "simulated"}, headers=ADMIN).json()
    return {"main": main, "compute": compute, "ingest": ingest, "snap": snap, "totals": totals, "market": market}


def test_quarantine_catches_injected_faults(hub):
    assert hub["totals"]["quarantined"] == 3
    assert hub["snap"]["quarantined"] == 3


def test_snapshot_is_content_addressed_and_verifiable(hub):
    c = hub["compute"]
    h = hub["snap"]["snapshot_hash"]
    assert c.get(f"/v1/snapshots/{h}", params={"verify": True}).json()["verification"]["verified"]
    again = c.post("/v1/snapshots/commit", json={"data_mode": "simulated"}, headers=ADMIN).json()
    assert again["snapshot_hash"] == h  # same content -> same Merkle root


def test_reads_without_as_of_are_rejected(hub):
    assert hub["compute"].get("/v1/datasets/crypto.spot.ohlcv").status_code == 400


def test_bitemporal_revision_and_no_future(hub):
    c = hub["compute"]
    et = sim.REVISION_EVENT_TIME
    before = c.get(
        "/v1/datasets/crypto.spot.ohlcv",
        params={
            "as_of": (et - pd.Timedelta(minutes=5)).isoformat(),
            "symbols": "SIMBTC",
            "start": et.isoformat(),
            "end": et.isoformat(),
            "format": "json",
        },
    ).json()
    t1 = c.get(
        "/v1/datasets/crypto.spot.ohlcv",
        params={
            "as_of": (et + pd.Timedelta(hours=1)).isoformat(),
            "symbols": "SIMBTC",
            "start": et.isoformat(),
            "end": et.isoformat(),
            "format": "json",
        },
    ).json()
    t2 = c.get(
        "/v1/datasets/crypto.spot.ohlcv",
        params={
            "as_of": (et + pd.Timedelta(hours=49)).isoformat(),
            "symbols": "SIMBTC",
            "start": et.isoformat(),
            "end": et.isoformat(),
            "format": "json",
        },
    ).json()
    assert before["rows"] == 0  # the event had not happened yet
    assert t1["rows"] == t2["rows"] == 1
    assert t1["data"][0]["close"] == pytest.approx(t2["data"][0]["close"] * sim.REVISION_FACTOR)
    resp = c.get("/v1/datasets/crypto.spot.ohlcv", params={"as_of": "2025-06-01T00:00:00Z", "revisions": "all"})
    table, _ = ipc_to_table(resp.content)
    df = table.to_pandas()
    cutoff = pd.Timestamp("2025-06-01", tz="UTC")
    assert df["event_time"].max() <= cutoff and df["knowledge_time"].max() <= cutoff


def _publish(c, run_id, mode, snapshot, module="strat-a"):
    idx = pd.date_range("2025-01-01", periods=200, freq="1D", tz="UTC")
    book = pd.DataFrame({"ts": idx, "gross_return": 0.001, "turnover": 0.1, "gross_exposure": 1.0, "net_exposure": 1.0})
    env = {
        "module_id": module,
        "module_version": "0.1.0",
        "data_mode": mode,
        "snapshot_hash": snapshot,
        "rng_seed": 2026,
        "as_of": "2026-11-30T00:00:00+00:00",
        "run_id": run_id,
        "created_at": "2026-12-19T00:00:00+00:00",
        "trials": 1,
        "params": {},
    }
    sig = pd.DataFrame({"ts": idx[:1], "symbol": ["X"], "weight": [1.0]})
    r1 = c.post(
        "/v1/results", params={"kind": "signals"}, content=table_to_ipc(frame_to_table(sig, SIGNALS_SCHEMA), env)
    )
    r2 = c.post(
        "/v1/results", params={"kind": "returns"}, content=table_to_ipc(frame_to_table(book, RETURNS_SCHEMA), env)
    )
    return r1, r2


def test_results_need_matching_provenance(hub):
    c = hub["compute"]
    snap = hub["snap"]["snapshot_hash"]
    _, bad = _publish(c, "bad-1", "online", snap)
    assert bad.status_code == 409  # data_mode does not match the snapshot
    _, unknown = _publish(c, "bad-2", "simulated", "0" * 64)
    assert unknown.status_code == 409
    ok1, ok2 = _publish(c, "good-1", "simulated", snap)
    assert ok1.status_code == ok2.status_code == 200


def test_compare_and_cross_mode_guard(hub):
    c = hub["compute"]
    snap = hub["snap"]["snapshot_hash"]
    _publish(c, "good-2", "simulated", snap, module="strat-b")
    s = c.get("/v1/compare/summary", params={"cost_bps": 0}).json()
    assert {r["module_id"] for r in s["strategies"]} >= {"strat-a", "strat-b"}
    # freeze -> replay results for strat-b only -> latest across modes is mixed
    c.post("/v1/snapshots/freeze", json={"snapshot_hash": snap}, headers=ADMIN)
    _publish(c, "replay-1", "replay", snap, module="strat-b")
    mixed = c.get("/v1/compare/summary", params={"data_mode": "any"})
    assert mixed.status_code == 409 and mixed.json()["error"] == "mixed_data_modes"
    allowed = c.get("/v1/compare/summary", params={"data_mode": "any", "allow_mixed_modes": True})
    assert allowed.status_code == 200 and allowed.json()["mixed_data_modes"]
    ts = c.get("/v1/charts/timeseries", params={"max_points": 50}).json()
    assert all(len(s["equity"]["t"]) <= 50 for s in ts["series"])
    # chart x-values are epoch *seconds* inside the simulated window (regression: pandas 3 stores
    # datetimes as microseconds, so a naive int64 // 1e9 landed in January 1970)
    lo, hi = pd.Timestamp("2024-12-01", tz="UTC").timestamp(), pd.Timestamp("2026-12-02", tz="UTC").timestamp()
    assert all(lo <= t <= hi for s in ts["series"] for t in s["equity"]["t"])
    corr = c.get("/v1/compare/correlations").json()
    assert len(corr["matrix"]) == len(corr["modules"])


# ---- token-required reads, per-lease read ceiling, audit ----------------------------------------------------


def test_reads_need_a_token(hub):
    from data_hub import main

    anon = TestClient(main.app)
    assert anon.get("/v1/datasets/crypto.spot.ohlcv", params={"as_of": "2025-06-01T00:00:00Z"}).status_code == 401
    assert anon.get("/v1/compare/summary").status_code == 401
    assert anon.get("/v1/state").status_code == 401
    assert anon.get("/health").status_code == 200  # liveness and metrics stay open
    assert anon.get("/metrics").status_code == 200


def test_viewer_token_reads(hub, monkeypatch):
    from data_hub import main

    monkeypatch.setattr(main, "VIEWER_TOKEN", "viewer-token")
    viewer = TestClient(main.app, headers={"Authorization": "Bearer viewer-token"})
    assert viewer.get("/v1/compare/summary", params={"cost_bps": 0}).status_code == 200
    assert viewer.post("/v1/snapshots/commit", json={}).status_code == 401  # read-only principal


def test_read_ceiling_protects_the_holdout(hub, monkeypatch):
    """A lease with a read ceiling (R&D module) gets 403 holdout_protected on every read beyond it."""
    from data_hub import main

    cutoff = "2025-06-30T00:00:00+00:00"

    async def resolve(token):
        if token == "rnd-lease":
            return {"module_id": "rnd-alpha-lab", "kind": "rnd", "read_ceiling": cutoff}
        if token == "strat-lease":
            return {"module_id": "strat-a", "kind": "strategy", "read_ceiling": None}
        return None

    monkeypatch.setattr(main, "_resolve_lease", resolve)
    main._reader_cache.clear()
    rnd = TestClient(main.app, headers={"Authorization": "Bearer rnd-lease"})
    ds = "/v1/datasets/crypto.spot.ohlcv"
    assert rnd.get(ds, params={"as_of": "2025-06-01T00:00:00Z"}).status_code == 200
    beyond = rnd.get(ds, params={"as_of": "2025-07-01T00:00:00Z"})
    assert beyond.status_code == 403 and beyond.json()["detail"]["error"] == "holdout_protected"
    for path, params in [
        (f"{ds}/revisions", {"as_of": "2026-01-01T00:00:00Z"}),
        ("/v1/compare/summary", {}),  # no as_of = latest = beyond the ceiling
        ("/v1/compare/summary", {"as_of": "2026-01-01T00:00:00Z"}),
        ("/v1/charts/timeseries", {}),
        ("/v1/compare/correlations", {}),
        ("/v1/runs", {}),  # result listings cannot be bounded by as_of
        ("/v1/stats/calibration", {}),
        ("/v1/compare/validation", {}),
        ("/v1/evaluation/strat-a", {}),
        ("/v1/tearsheet/strat-a", {}),
        ("/v1/trials/strat-a", {}),
    ]:
        assert rnd.get(path, params=params).status_code == 403, path
    strat = TestClient(main.app, headers={"Authorization": "Bearer strat-lease"})
    assert strat.get(ds, params={"as_of": "2026-01-01T00:00:00Z"}).status_code == 200
    assert TestClient(main.app, headers={"Authorization": "Bearer forged"}).get("/v1/state").status_code == 403
    audit = hub["compute"].get("/v1/audit/reads").json()
    assert audit["rnd-alpha-lab"]["max_as_of"] <= cutoff.replace("+00:00", "Z")
    assert audit["strat-a"]["max_as_of"].startswith("2026-01-01")


# ---- M3: trials, ledger, evaluation, tearsheet -----------------------------------------------------------------


def _envelope(snapshot, run_id, module, params):
    return {
        "module_id": module,
        "module_version": "0.1.0",
        "data_mode": "simulated",
        "snapshot_hash": snapshot,
        "rng_seed": 2026,
        "as_of": "2026-11-30T00:00:00+00:00",
        "run_id": run_id,
        "created_at": "2026-12-20T00:00:00+00:00",
        "trials": 1,
        "params": params,
    }


def test_trials_ledger_evaluation_and_tearsheet(hub):
    c = hub["compute"]
    snap = hub["snap"]["snapshot_hash"]
    rng = np.random.default_rng(9)
    idx = pd.date_range("2025-01-02", periods=420, freq="1D", tz="UTC")
    configs = [{"lookback": k} for k in (5, 10, 20, 40, 80, 160)]
    grid = {config_id(cfg): cfg for cfg in configs}
    frames = []
    for i, cid in enumerate(grid):
        g = rng.normal(0.0025 if i == 2 else 0.0, 0.01, len(idx))  # one configuration has a real edge
        frames.append(pd.DataFrame({"ts": idx, "config_id": cid, "gross_return": g, "turnover": 0.1}))
    trials = pd.concat(frames)
    edge = frames[2]
    env = _envelope(snap, "m3-1", "strat-m3", {**configs[2], "grid": grid})

    def post(kind, df, schema, e=env):
        return c.post("/v1/results", params={"kind": kind}, content=table_to_ipc(frame_to_table(df, schema), e))

    # the grid must describe the trials exactly
    no_grid = _envelope(snap, "m3-bad", "strat-m3", {})
    assert post("trials", trials, TRIALS_SCHEMA, no_grid).status_code == 422
    forged = _envelope(snap, "m3-bad2", "strat-m3", {"grid": {"0" * 16: configs[0]}})
    assert post("trials", trials, TRIALS_SCHEMA, forged).status_code == 422
    assert post("trials", trials, TRIALS_SCHEMA).status_code == 200

    book = pd.DataFrame(
        {
            "ts": idx,
            "gross_return": edge["gross_return"].to_numpy(),
            "turnover": 0.1,
            "gross_exposure": 1.0,
            "net_exposure": 0.5,
            "impact_unit": 2e-7,
            "benchmark_return": rng.normal(0.0003, 0.012, len(idx)),
        }
    )
    sig = pd.DataFrame({"ts": idx[:1], "symbol": ["X"], "weight": [1.0]})
    assert post("signals", sig, SIGNALS_SCHEMA).status_code == 200
    assert post("returns", book, returns_schema(list(book.columns))).status_code == 200

    ledger = c.get("/v1/trials/strat-m3").json()
    assert ledger["intact"] and ledger["n_trials"] == 6 and ledger["distinct_configs"] == 6
    summary = c.get("/v1/compare/summary", params={"modules": "strat-m3"}).json()["strategies"][0]
    assert summary["n_trials"] == 6 and summary["trials"]["var_sr"] is not None and summary["has_impact_model"]
    big = c.get("/v1/compare/summary", params={"modules": "strat-m3", "aum": 1e9}).json()["strategies"][0]
    assert big["sharpe"] < summary["sharpe"]  # impact at a billion dollars costs Sharpe

    val = c.get("/v1/compare/validation", params={"modules": "strat-m3"}).json()["strategies"]
    assert val[0]["module_id"] == "strat-m3" and val[0]["pbo"] < 0.2 and val[0]["grid_size"] == 6
    assert val[0]["dsr"] == pytest.approx(summary["dsr"], abs=1e-12)  # decision and scorecard share the numbers
    doc = c.get("/v1/evaluation/strat-m3").json()
    assert doc["kpis"]["robustness"]["n_trials"] == 6 and doc["walk_forward"]["windows"]
    assert doc["kpis"]["relative"]["beta"] is not None and doc["capacity"]["points"]
    assert doc["manifest"]["trials"]["head"] == ledger["head"] and "grid" not in doc["params"]
    assert c.get("/v1/evaluation/strat-unknown").status_code == 404

    page = c.get("/v1/tearsheet/strat-m3")
    assert page.status_code == 200 and page.headers["content-type"].startswith("text/html")
    assert "default-src 'none'" in page.headers["content-security-policy"]
    assert "<script" not in page.text and "Walk-forward" in page.text


def test_mixed_calendars_are_aligned_by_compounding(hub):
    """A crypto book (every day) next to an equity book (weekday sessions, 21:00 UTC): the scorecard uses the
    sessions as common calendar, crypto weekends are compounded into Monday instead of dropped, and the
    annualisation follows the calendar (252 vs 365)."""
    c = hub["compute"]
    snap = hub["snap"]["snapshot_hash"]
    rng = np.random.default_rng(12)
    days = pd.date_range("2025-03-01", "2025-12-31", freq="1D", tz="UTC")
    crypto = pd.DataFrame({"ts": days + pd.Timedelta(days=1), "gross_return": rng.normal(0.001, 0.02, len(days))})
    sessions = days[days.day_of_week < 5]
    sessions = sessions[(sessions > days[10])]  # the equity book starts later
    equity = pd.DataFrame(
        {"ts": sessions + pd.Timedelta(hours=21), "gross_return": rng.normal(0.0005, 0.01, len(sessions))}
    )
    for name, book in (("strat-cal-crypto", crypto), ("strat-cal-eq", equity)):
        book = book.assign(turnover=0.0, gross_exposure=1.0, net_exposure=1.0)
        env = _envelope(snap, f"{name}-1", name, {})
        sig = pd.DataFrame({"ts": book["ts"].iloc[:1], "symbol": ["X"], "weight": [1.0]})
        for kind, df, schema in (("signals", sig, SIGNALS_SCHEMA), ("returns", book, RETURNS_SCHEMA)):
            r = c.post("/v1/results", params={"kind": kind}, content=table_to_ipc(frame_to_table(df, schema), env))
            assert r.status_code == 200, r.text

    both = {"modules": "strat-cal-crypto,strat-cal-eq", "cost_bps": 0}
    s = c.get("/v1/compare/summary", params=both).json()
    assert s["period"]["periods_per_year"] == 252.0 and s["period"]["n"] == len(sessions)
    alone = c.get("/v1/compare/summary", params={"modules": "strat-cal-crypto", "cost_bps": 0}).json()
    assert alone["period"]["periods_per_year"] == 365.0 and alone["period"]["n"] == len(days)

    ts = c.get("/v1/charts/timeseries", params={**both, "max_points": 5000}).json()
    growth = {x["module_id"]: x["equity"]["v"][-1] for x in ts["series"]}
    label = (crypto["ts"] - pd.Timedelta(microseconds=1)).dt.floor("D")  # bars are labelled at their close
    inside = (label >= sessions[0]) & (label <= sessions[-1])
    assert growth["strat-cal-crypto"] == pytest.approx(np.prod(1 + crypto["gross_return"][inside]), rel=1e-10)
    assert growth["strat-cal-eq"] == pytest.approx(np.prod(1 + equity["gross_return"]), rel=1e-10)
    val = c.get("/v1/compare/validation", params=both).json()["strategies"]
    assert {v["module_id"] for v in val} == {"strat-cal-crypto", "strat-cal-eq"}


@pytest.mark.parametrize("tz", [None, "UTC"])
@pytest.mark.parametrize("bucket", ["1h", "1d", "1w", "1mo"])
def test_trials_frame_matches_the_duckdb_reference(tmp_path, bucket, tz):
    """The cached NumPy path (cost slider) equals the Parquet query it replaced, gaps, as_of and scale included."""
    from data_hub.compare import CompareEngine, Params
    from data_hub.store import connect

    rng = np.random.default_rng(3)
    idx = pd.date_range("2025-03-01 01:00", periods=24 * 80, freq="1h", tz=tz)  # contract: UTC timestamps
    frames = []
    for k in range(4):
        keep = rng.random(len(idx)) > (0.3 if k == 3 else 0.0)  # one configuration has gaps
        n = int(keep.sum())
        frames.append(
            pd.DataFrame(
                {
                    "ts": idx[keep],
                    "config_id": f"{k:016x}",
                    "gross_return": rng.normal(0.0, 0.004, n),
                    "turnover": rng.random(n) * 0.3,
                }
            )
        )
    (tmp_path / "r1").mkdir()
    pd.concat(frames).sample(frac=1.0, random_state=1).to_parquet(tmp_path / "r1" / "trials.parquet")

    class _Store:
        def result_dir(self, run_id):
            return tmp_path / run_id

    eng = CompareEngine(_Store())
    interval = {"1h": "1 hour", "1d": "1 day", "1w": "1 week", "1mo": "1 month"}[bucket]
    for p in (Params(cost_bps=0.0), Params(cost_bps=17.5, risk_scale=2.0), Params(cost_bps=10.0, as_of=idx[1000])):
        got = eng.trials_frame({"run_id": "r1"}, p, bucket)
        where = "WHERE ts <= $as_of" if p.as_of is not None else ""
        args = {"s": p.risk_scale, "c": p.cost_bps, "f": str(tmp_path / "r1" / "trials.parquet")}
        if p.as_of is not None:
            args["as_of"] = p.as_of.to_pydatetime()
        sql = f"""
            SELECT config_id, time_bucket(INTERVAL '{interval}', ts - INTERVAL 1 MICROSECOND) AS t,
                   exp(sum(ln(greatest(1 + $s * (gross_return - $c / 1e4 * turnover), 1e-9)))) - 1 AS net
            FROM read_parquet($f) {where} GROUP BY ALL ORDER BY t
        """
        with connect() as con:
            ref = con.execute(sql, args).df().pivot(index="t", columns="config_id", values="net")
        assert list(got.columns) == list(ref.columns)
        assert got.index.equals(pd.DatetimeIndex(ref.index))
        np.testing.assert_allclose(got.to_numpy(), ref.to_numpy(), rtol=1e-12, atol=1e-15)
        assert eng.trials_frame({"run_id": "r1"}, p, bucket) is got  # cached per cost step
