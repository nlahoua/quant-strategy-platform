"""M2 data path without Docker: append sessions with change detection, coverage, hybrid composition, snapshot
bundles (portable replay of online data), quarantine reporting and the online-ingest toolkit."""

from __future__ import annotations

import io
import tarfile

import httpx
import pandas as pd
import pytest
from data_hub.compare import CompareEngine, MixedModesError, Params
from data_hub.store import SnapshotError, Store
from data_hub.validation import validate
from qsp_core import ingest, sim
from qsp_core.arrowio import frame_to_table, ipc_to_table, table_to_ipc
from qsp_core.contract import CAPABILITY_SCHEMAS

ADMIN = {"Authorization": "Bearer test-admin-token"}
T0 = pd.Timestamp("2026-01-01", tz="UTC")


def bars(symbol: str, n: int, start: pd.Timestamp = T0, bump: dict[int, float] | None = None) -> pd.DataFrame:
    et = pd.date_range(start + pd.Timedelta(minutes=5), periods=n, freq="5min")
    close = pd.Series([100.0 + i for i in range(n)])
    for i, f in (bump or {}).items():
        close[i] *= f
    return pd.DataFrame(
        {
            "symbol": symbol,
            "event_time": et,
            "knowledge_time": et,
            "open": close,
            "high": close + 1,
            "low": close - 1,
            "close": close,
            "volume": 1.0,
        }
    )


def ingest_frame(
    store: Store, module: str, mode: str, cap: str, df: pd.DataFrame, write: str, seed: int | None = None
) -> dict:
    s = store.open_session(module, mode, seed, "r", write)
    valid, quarantine = validate(cap, frame_to_table(df, CAPABILITY_SCHEMAS[cap]))
    res = store.add_batch(s["session_id"], cap, valid, quarantine)
    store.close_session(s["session_id"])
    return res


# ---- append sessions: change detection and revisions ---------------------------------------------------


def test_append_drops_unchanged_rows_and_stamps_revisions(tmp_path):
    store = Store(tmp_path)
    first = ingest_frame(store, "binance", "online", "crypto.spot.ohlcv", bars("BTCUSDT", 10), "append")
    assert first == {"accepted": 10, "quarantined": 0, "unchanged": 0, "revisions": 0}
    # the next refresh re-reads an overlap: 10 known bars (one corrected) and 2 new ones
    again = ingest_frame(store, "binance", "online", "crypto.spot.ohlcv", bars("BTCUSDT", 12, bump={3: 1.01}), "append")
    assert again == {"accepted": 3, "quarantined": 0, "unchanged": 9, "revisions": 1}
    head = store.head("online", "crypto.spot.ohlcv")
    assert len(head["partitions"]) == 2 and head["rows"] == 13
    snap = store.commit("online")
    files = store.files(snap["snapshot_hash"], "crypto.spot.ohlcv")
    df = pd.concat([pd.read_parquet(f) for f in files]).sort_values(["event_time", "knowledge_time"])
    versions = df[df["event_time"] == df["event_time"].iloc[0] + pd.Timedelta(minutes=15)]
    assert len(versions) == 2  # original and correction, never an overwrite
    old, new = versions.iloc[0], versions.iloc[1]
    assert new["close"] == pytest.approx(old["close"] * 1.01)
    assert new["knowledge_time"] > old["knowledge_time"]  # the correction is known from when it was first seen
    assert snap["capabilities"]["crypto.spot.ohlcv"]["revisions"] == 1


def test_float32_recomputation_noise_is_not_a_revision(tmp_path):
    """Yahoo recomputes adj_close per request in float32: ~3e-7 relative jitter is noise, a dividend is not."""
    store = Store(tmp_path)
    df = pd.DataFrame(
        {
            "symbol": "SPY",
            "event_time": pd.to_datetime(["2015-01-02 21:00", "2015-01-05 21:00"], utc=True),
            "open": [206.38, 204.17],
            "high": [206.88, 206.0],
            "low": [204.18, 203.0],
            "close": [205.43, 204.0],
            "adj_close": [168.7174530029297, 167.5],
            "volume": [1e8, 1e8],
        }
    )
    df["knowledge_time"] = df["event_time"]
    ingest_frame(store, "yahoo", "online", "equities.us.ohlcv", df, "append")
    noisy = df.assign(adj_close=[168.71754455566406, 167.5 * (1 - 3e-4)])  # jitter; a real dividend adjustment
    res = ingest_frame(store, "yahoo", "online", "equities.us.ohlcv", noisy, "append")
    assert (res["unchanged"], res["revisions"]) == (1, 1)


def test_replace_sessions_keep_simulated_snapshots_deterministic(tmp_path):
    store = Store(tmp_path)
    for _ in range(2):
        ingest_frame(store, "simulator", "simulated", "crypto.spot.ohlcv", bars("SIMBTC", 5), "replace")
    assert len(store.head("simulated", "crypto.spot.ohlcv")["partitions"]) == 1


def test_coverage_reports_the_latest_event_per_symbol(tmp_path):
    store = Store(tmp_path)
    ingest_frame(store, "binance", "online", "crypto.spot.ohlcv", pd.concat([bars("A", 3), bars("B", 5)]), "append")
    cov = store.coverage("online", "crypto.spot.ohlcv", "binance")
    assert cov["symbols"] == {"A": "2026-01-01T00:15:00Z", "B": "2026-01-01T00:25:00Z"}
    assert store.coverage("online", "crypto.spot.ohlcv", "someone-else")["symbols"] == {}


def test_sources_cannot_ingest_into_compositions(tmp_path):
    store = Store(tmp_path)
    for mode in ("hybrid", "replay"):
        with pytest.raises(SnapshotError):
            store.open_session("x", mode, None, "r")


# ---- hybrid composition ------------------------------------------------------------------------------------


def test_hybrid_overlays_routed_heads_on_the_simulated_ones(tmp_path):
    store = Store(tmp_path)
    market = sim.generate_market(7, n_days=20, inject_faults=False)
    for cap, df in market.items():
        ingest_frame(store, "simulator", "simulated", cap, df, "replace", seed=7)
    store.commit("simulated")
    with pytest.raises(SnapshotError, match="has not delivered"):
        store.commit("hybrid", {"crypto.spot.ohlcv": "binance"})
    ingest_frame(store, "binance", "online", "crypto.spot.ohlcv", bars("BTCUSDT", 20), "append")
    snap = store.commit("hybrid", {"crypto.spot.ohlcv": "binance"})
    caps = snap["capabilities"]
    assert snap["data_mode"] == "hybrid" and snap["rng_seed"] == 7  # the simulated part keeps its seed
    assert (caps["crypto.spot.ohlcv"]["source"], caps["crypto.spot.ohlcv"]["data_mode"]) == ("binance", "online")
    assert (caps["macro.us.rates"]["source"], caps["macro.us.rates"]["data_mode"]) == ("simulator", "simulated")
    assert snap["routing"]["crypto.spot.ohlcv"] == "binance"
    assert store.verify(snap["snapshot_hash"])["verified"]
    # the provenance of each capability is part of the root: same partitions, other modes -> other hash
    assert snap["snapshot_hash"] != store.commit("simulated")["snapshot_hash"]


def test_guard_keys_replays_by_the_native_mode_of_their_snapshot(tmp_path, monkeypatch):
    """Since online and hybrid snapshots can be frozen and replayed, "replay" alone no longer says whether the data
    are synthetic or real: the guard compares the native mode of the replayed snapshot."""
    store = Store(tmp_path)
    for cap, df in sim.generate_market(7, n_days=20, inject_faults=False).items():
        ingest_frame(store, "simulator", "simulated", cap, df, "replace", seed=7)
    simulated = store.commit("simulated")["snapshot_hash"]
    ingest_frame(store, "binance", "online", "crypto.spot.ohlcv", bars("BTCUSDT", 20), "append")
    hybrid = store.commit("hybrid", {"crypto.spot.ohlcv": "binance"})["snapshot_hash"]
    engine = CompareEngine(store)

    def replays(*pairs: tuple[str, str]) -> None:
        runs = [
            {"run_id": f"r{i}", "module_id": m, "data_mode": "replay", "snapshot_hash": h}
            for i, (m, h) in enumerate(pairs)
        ]
        monkeypatch.setattr(store, "runs", lambda: runs)

    replays(("strat-a", simulated), ("strat-b", hybrid))  # synthetic next to real data, both labelled "replay"
    with pytest.raises(MixedModesError) as err:
        engine.select(Params(data_mode="any"))
    assert err.value.detail["modes"] == {"strat-a": "replay(simulated)", "strat-b": "replay(hybrid)"}
    assert len(engine.select(Params(data_mode="any", allow_mixed_modes=True))) == 2
    replays(("strat-a", hybrid), ("strat-b", hybrid))  # same origin: comparable
    assert {engine.origin(r) for r in engine.select(Params(data_mode="any"))} == {"replay(hybrid)"}


# ---- bundles: portable, verified replay of online data ---------------------------------------------------


def test_bundle_round_trip_into_a_fresh_store(tmp_path):
    a, b = Store(tmp_path / "a"), Store(tmp_path / "b")
    ingest_frame(a, "binance", "online", "crypto.spot.ohlcv", bars("BTCUSDT", 50), "append")
    snap = a.commit("online")
    with pytest.raises(SnapshotError, match="not frozen"):
        a.export_bundle(snap["snapshot_hash"])
    a.freeze(snap["snapshot_hash"])
    imported = b.import_bundle(a.export_bundle(snap["snapshot_hash"]))
    assert imported["snapshot_hash"] == snap["snapshot_hash"] and imported["verification"]["verified"]
    assert b.snapshot(snap["snapshot_hash"])["frozen"]
    assert b.verify(snap["snapshot_hash"])["verified"]


def _retar(data: bytes, mutate) -> bytes:
    out = io.BytesIO()
    with tarfile.open(fileobj=io.BytesIO(data)) as src, tarfile.open(fileobj=out, mode="w") as dst:
        for m in src:
            payload = src.extractfile(m).read()  # type: ignore[union-attr]
            name, payload = mutate(m.name, payload)
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            dst.addfile(info, io.BytesIO(payload))
    return out.getvalue()


def test_tampered_or_hostile_bundles_are_rejected(tmp_path):
    a = Store(tmp_path / "a")
    ingest_frame(a, "binance", "online", "crypto.spot.ohlcv", bars("BTCUSDT", 30), "append")
    snap = a.freeze(a.commit("online")["snapshot_hash"])
    good = a.export_bundle(snap["snapshot_hash"])
    other = a.export_bundle(snap["snapshot_hash"])
    assert good == other  # deterministic bundle bytes

    def swap_partition(name: str, payload: bytes):
        if name.startswith("objects/"):
            df = pd.read_parquet(io.BytesIO(payload))
            df.loc[0, "close"] = 1.0
            buf = io.BytesIO()
            df.to_parquet(buf)
            return name, buf.getvalue()
        return name, payload

    with pytest.raises(SnapshotError, match="verification"):
        Store(tmp_path / "b").import_bundle(_retar(good, swap_partition))
    with pytest.raises(SnapshotError, match="unexpected bundle entry"):
        Store(tmp_path / "c").import_bundle(
            _retar(good, lambda n, p: ("../../evil.parquet" if n != "snapshot.json" else n, p))
        )


# ---- data-hub API: coverage on the ingest listener, quarantine and bundles on the compute listener ----------


@pytest.fixture(scope="module")
def api():
    from data_hub import main
    from fastapi.testclient import TestClient

    return main, TestClient(main.ingest_app), TestClient(main.app, headers=ADMIN)


def test_api_append_coverage_quarantine_and_bundle(api):
    main, ingest_api, compute = api
    sess = ingest_api.post(
        "/v1/ingest/sessions/open",
        json={"module_id": "yahoo", "data_mode": "online", "run_id": "r", "write": "append"},
    ).json()
    df = pd.DataFrame(
        {
            "symbol": ["SPY", "SPY", "SPY"],
            "event_time": pd.to_datetime(["2026-01-05 21:00", "2026-01-06 21:00", "2026-01-07 21:00"], utc=True),
            "open": [1.0, 2.0, 3.0],
            "high": [1.5, 2.5, 2.0],  # the third bar's high is below its body
            "low": [0.5, 1.5, 2.5],
            "close": [1.2, 2.2, 3.2],
            "adj_close": [1.1, 2.1, 3.1],
            "volume": [10.0, 10.0, 10.0],
        }
    )
    df["knowledge_time"] = df["event_time"]
    body = table_to_ipc(frame_to_table(df, CAPABILITY_SCHEMAS["equities.us.ohlcv"]), {"session_id": sess["session_id"]})
    res = ingest_api.post("/v1/ingest/equities.us.ohlcv", content=body).json()
    assert res["accepted"] == 2 and res["quarantined"] == 1
    ingest_api.post("/v1/ingest/sessions/close", json={"session_id": sess["session_id"]})

    cov = ingest_api.get("/v1/ingest/coverage/equities.us.ohlcv", params={"module_id": "yahoo"}).json()
    assert cov["symbols"] == {"SPY": "2026-01-06T21:00:00Z"}

    q = compute.get("/v1/quarantine", params={"capability": "equities.us.ohlcv"}).json()
    entry = q["capabilities"]["equities.us.ohlcv"]
    assert entry["reasons"] == {"high_below_body": 1} and entry["latest"][0]["symbol"] == "SPY"
    assert TestClient_no_token(main).get("/v1/quarantine").status_code == 401  # reads are attributed

    snap = compute.post("/v1/snapshots/commit", json={"data_mode": "online"}).json()
    assert compute.get(f"/v1/snapshots/{snap['snapshot_hash']}/bundle").status_code == 409  # not frozen yet
    compute.post("/v1/snapshots/freeze", json={"snapshot_hash": snap["snapshot_hash"]})
    bundle = compute.get(f"/v1/snapshots/{snap['snapshot_hash']}/bundle")
    assert bundle.status_code == 200 and bundle.headers["content-type"] == "application/x-tar"
    assert compute.post("/v1/snapshots/import", content=bundle.content).json()["verification"]["verified"]
    assert compute.post("/v1/snapshots/import", content=b"not a tar").status_code == 422
    rows = compute.get(
        "/v1/datasets/equities.us.ohlcv",
        params={"as_of": "2026-02-01T00:00:00Z", "snapshot": snap["snapshot_hash"]},
    )
    table, _ = ipc_to_table(rows.content)
    assert table.num_rows == 2 and "adj_close" in table.column_names


def TestClient_no_token(main):
    from fastapi.testclient import TestClient

    return TestClient(main.app)


def test_routing_is_validated_and_stored(api):
    _, _, compute = api
    bad = compute.put("/v1/state/mode", json={"mode": "hybrid", "routing": {"no.such.capability": "x"}})
    assert bad.status_code == 422
    ok = compute.put("/v1/state/mode", json={"mode": "simulated", "routing": {"crypto.spot.ohlcv": "binance"}})
    assert ok.json()["routing"] == {"crypto.spot.ohlcv": "binance"}


# ---- scheduler: refresh plan per mode ----------------------------------------------------------------------


def test_refresh_plan_routes_hybrid_and_flags_conflicts():
    from control_plane.registry import Lease
    from control_plane.scheduler import resolve_capabilities
    from qsp_core.contract import ModuleManifest

    def lease(mid: str, kind: str, provided=(), required=(), modes=("online",)) -> Lease:
        m = ModuleManifest(
            module_id=mid,
            kind=kind,
            version="0.1.0",
            capabilities_provided=list(provided),
            capabilities_required=list(required),
            data_modes=list(modes),
            ui={"label": mid},
        )
        return Lease(manifest=m, instance_id=mid)

    sim_caps = ["crypto.spot.ohlcv", "crypto.perp.funding", "macro.us.rates"]
    leases = [
        lease("simulator", "source", sim_caps, modes=("simulated",)),
        lease("binance", "source", ["crypto.spot.ohlcv", "crypto.perp.funding"]),
        lease("fred", "source", ["macro.us.rates"]),
        lease("strat-x", "strategy", required=["crypto.spot.ohlcv", "crypto.perp.funding"], modes=("simulated",)),
    ]
    g = resolve_capabilities(leases, "hybrid", {"crypto.spot.ohlcv": "binance", "crypto.perp.funding": "binance"})
    plan = {p["module_id"]: p for p in g["plan"]}
    assert plan["binance"]["data_mode"] == "online"
    assert sorted(plan["binance"]["capabilities"]) == ["crypto.perp.funding", "crypto.spot.ohlcv"]
    assert plan["simulator"] == {"module_id": "simulator", "data_mode": "simulated", "capabilities": ["macro.us.rates"]}
    assert "fred" not in plan and not g["missing"]

    g = resolve_capabilities(leases, "online")
    assert set(g["sources"]) == {"binance", "fred"} and not g["missing"] and not g["conflicts"]

    second = [*leases, lease("treasury-x", "source", ["macro.us.rates"])]
    g = resolve_capabilities(second, "online")
    assert g["conflicts"] == {"macro.us.rates": ["fred", "treasury-x"]}
    g = resolve_capabilities(second, "online", {"macro.us.rates": "fred"})
    assert not g["conflicts"] and "treasury-x" not in g["sources"]


# ---- online-ingest toolkit -------------------------------------------------------------------------------------


def test_fetcher_honours_retry_after_and_identifies_only_the_software(monkeypatch):
    monkeypatch.delenv("QSP_HTTP_CONTACT", raising=False)
    calls, sleeps = [], []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) < 3:
            return httpx.Response(429, headers={"Retry-After": "7"})
        return httpx.Response(200, json={"ok": True})

    f = ingest.HttpFetcher(transport=httpx.MockTransport(handler), sleep=sleeps.append, min_interval=0)
    assert f.json("https://example.test/x") == {"ok": True}
    assert len(calls) == 3 and [round(s) for s in sleeps if s >= 1] == [7, 7]
    ua = calls[0].headers["user-agent"]
    assert ua.startswith("quant-strategy-platform/") and "@" not in ua
    monkeypatch.setenv("QSP_HTTP_CONTACT", "https://example.org/my-fork")
    assert "+https://example.org/my-fork" in ingest.user_agent()


def test_fetcher_gives_up_on_client_errors_without_retrying():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(404)

    f = ingest.HttpFetcher(transport=httpx.MockTransport(handler), sleep=lambda s: None, min_interval=0)
    with pytest.raises(ingest.FetchError) as exc:
        f.get("https://example.test/missing")
    assert exc.value.status == 404 and len(calls) == 1


def test_stamp_knowledge_never_precedes_the_event():
    et = pd.Series(pd.to_datetime(["2020-01-01", "2026-01-10"], utc=True))
    now = pd.Timestamp("2026-01-10 12:00", tz="UTC")
    kt = ingest.stamp_knowledge(et, pd.Timedelta(days=1), now)
    assert kt.tolist() == [pd.Timestamp("2020-01-02", tz="UTC"), now]
    assert (ingest.stamp_knowledge(et, pd.Timedelta(days=1), pd.Timestamp("2019-01-01", tz="UTC")) >= et).all()
