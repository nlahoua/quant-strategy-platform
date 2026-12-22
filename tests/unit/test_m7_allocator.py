"""Milestone M7 tests: portfolio risk budgeting, allocator logic, perturbation causality,
look-through accounting, 2-stage scheduler DAG, and GET /v1/datasets/strategy.returns.
"""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from allocator_mod import logic
from fastapi.testclient import TestClient
from qsp_core import portfolio, report, sim
from qsp_core.arrowio import frame_to_table, ipc_to_table, table_to_ipc
from qsp_core.bitemporal import PointInTimeView
from qsp_core.contract import (
    CAPABILITY_SCHEMAS,
    RETURNS_OPTIONAL,
    RETURNS_SCHEMA,
    SIGNALS_SCHEMA,
    ModuleManifest,
)

ROOT = Path(__file__).resolve().parents[2]


def _make_strat_df(n_days: int = 240, n_strats: int = 4, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-02", periods=n_days, freq="1D", tz="UTC")
    rows = []
    vols = [0.004, 0.008, 0.014, 0.020][:n_strats]
    drifts = [0.0005, 0.0008, 0.0010, 0.0012][:n_strats]
    common = rng.normal(0.0, 0.002, n_days)
    for k in range(n_strats):
        sym = f"strat-test-{k}"
        r = drifts[k] + 0.3 * common + rng.normal(0.0, vols[k], n_days)
        tau = np.abs(rng.normal(0.02, 0.005, n_days))
        imp = np.abs(rng.normal(1e-6, 2e-7, n_days))
        for i, ts in enumerate(idx):
            rows.append(
                {
                    "symbol": sym,
                    "event_time": ts,
                    "knowledge_time": ts,
                    "gross_return": float(r[i]),
                    "turnover": float(tau[i]),
                    "impact_unit": float(imp[i]),
                    "gross_exposure": 1.0,
                    "net_exposure": 0.5,
                }
            )
    return pd.DataFrame(rows)


def _make_rates_df(n_days: int = 240) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=n_days, freq="1D", tz="UTC")
    return pd.DataFrame(
        {
            "symbol": "DTB3",
            "event_time": idx,
            "knowledge_time": idx + pd.Timedelta(days=1),
            "value": 0.04,
        }
    )


# ---- Analytical & parity checks -------------------------------------------------------------------


def test_portfolio_inv_vol_erc_hrp_and_diagnostics():
    # Diagonal covariance: ERC == Inv-Vol analytically (RC_i = 1/N)
    vols = np.array([0.05, 0.10, 0.20, 0.40])
    cov_diag = np.diag(vols**2)

    iv = portfolio.inverse_vol(cov_diag)
    erc = portfolio.equal_risk_contribution(cov_diag)
    hrp = portfolio.hierarchical_risk_parity(cov_diag)

    expected_iv = (1.0 / vols) / np.sum(1.0 / vols)
    assert iv.ok and np.allclose(iv.weights, expected_iv, atol=1e-12)
    assert erc.ok and np.allclose(erc.weights, expected_iv, atol=1e-8)
    assert portfolio.rc_dispersion(erc.weights, cov_diag) < 1e-8
    assert hrp.ok and np.isclose(hrp.weights.sum(), 1.0, atol=1e-12) and np.all(hrp.weights >= 0.0)
    assert portfolio.diversification_ratio(erc.weights, cov_diag) > 1.5

    # Correlated covariance: ERC equalizes risk contributions
    corr = np.array(
        [
            [1.0, 0.8, 0.1, -0.2],
            [0.8, 1.0, 0.15, -0.1],
            [0.1, 0.15, 1.0, 0.05],
            [-0.2, -0.1, 0.05, 1.0],
        ]
    )
    cov = np.outer(vols, vols) * corr
    erc_corr = portfolio.equal_risk_contribution(cov)
    assert erc_corr.ok
    rc = portfolio.risk_contributions(erc_corr.weights, cov)
    assert np.allclose(rc, np.full(4, 0.25), atol=1e-6)
    assert portfolio.rc_dispersion(erc_corr.weights, cov) < 1e-6

    # Bounded cap honored via SLSQP / water-filling
    erc_cap = portfolio.equal_risk_contribution(cov, upper=0.40)
    assert erc_cap.ok and erc_cap.weights.max() <= 0.40 + 1e-10
    assert np.isclose(erc_cap.weights.sum(), 1.0, atol=1e-10)
    clipped = portfolio.clip_simplex(np.array([0.7, 0.2, 0.1]), upper=0.5)
    assert np.allclose(clipped, np.array([0.5, 1.0 / 3.0, 1.0 / 6.0]), atol=1e-12)

    # Ledoit-Wolf parity against scikit-learn if installed
    sk = pytest.importorskip("sklearn.covariance")
    rng = np.random.default_rng(123)
    x = rng.normal(0.0, 0.01, size=(120, 5))
    lw_cov, lw_shrink = portfolio.ledoit_wolf(x)
    sk_cov, sk_shrink = sk.ledoit_wolf(x)
    assert abs(lw_shrink - sk_shrink) <= 1e-10
    assert np.allclose(lw_cov, sk_cov, atol=1e-10)


def test_hrp_correlated_cluster_inverse_variance_parity():
    # Exact Lopez de Prado (2016) eq. (4) reference check (1/var cluster variance, not 1/vol)
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform

    vols = np.array([0.05, 0.10, 0.12, 0.45])
    corr = np.array(
        [
            [1.0, 0.85, 0.10, 0.05],
            [0.85, 1.0, 0.10, 0.05],
            [0.10, 0.10, 1.0, 0.70],
            [0.05, 0.05, 0.70, 1.0],
        ]
    )
    cov = np.outer(vols, vols) * corr
    dist = np.sqrt(np.maximum(0.5 * (1.0 - corr), 0.0))
    np.fill_diagonal(dist, 0.0)
    order = [int(i) for i in leaves_list(linkage(squareform(dist, checks=False), method="single"))]

    def ref_cluster_var(idx: list[int]) -> float:
        sub = cov[np.ix_(idx, idx)]
        ivp = 1.0 / np.diag(sub)
        ivp /= ivp.sum()
        return float(ivp @ sub @ ivp)

    ref_w = np.ones(4, dtype=float)
    q = [order]
    while q:
        nxt = []
        for cl in q:
            if len(cl) <= 1:
                continue
            mid = len(cl) // 2
            left, right = cl[:mid], cl[mid:]
            vl, vr = ref_cluster_var(left), ref_cluster_var(right)
            alpha = 1.0 - vl / (vl + vr)
            ref_w[left] *= alpha
            ref_w[right] *= 1.0 - alpha
            if len(left) > 1:
                nxt.append(left)
            if len(right) > 1:
                nxt.append(right)
        q = nxt

    got = portfolio.hierarchical_risk_parity(cov)
    assert got.ok
    assert np.allclose(got.weights, ref_w / ref_w.sum(), atol=1e-12)


def test_allocator_bitemporal_revision_and_rf_pub_lag_causality():
    df = _make_strat_df(n_days=200, n_strats=4, seed=55)
    rates = _make_rates_df(200)
    as_of = df["knowledge_time"].max()
    dates = sorted(df["event_time"].unique())
    cut_ts = dates[140]

    # 1. Retroactive revision to event_time=dates[20] arriving at knowledge_time=cut_ts
    #    must NOT change allocator target weights strictly before cut_ts (even with viability_gate=False)
    rev = df[(df["event_time"] == dates[20]) & (df["symbol"] == "strat-test-0")].copy()
    rev["knowledge_time"] = cut_ts
    rev["gross_return"] = 0.25
    df_rev = pd.concat([df, rev], ignore_index=True)

    params = {**logic.DEFAULTS, "viability_gate": False}
    base = logic.run(
        PointInTimeView(df, as_of),
        params,
        rates_view=PointInTimeView(rates, as_of),
        with_grid=False,
        with_waterfall=False,
    )
    revised = logic.run(
        PointInTimeView(df_rev, as_of),
        params,
        rates_view=PointInTimeView(rates, as_of),
        with_grid=False,
        with_waterfall=False,
    )
    s1 = base["signals"][base["signals"]["ts"] < cut_ts].reset_index(drop=True)
    s2 = revised["signals"][revised["signals"]["ts"] < cut_ts].reset_index(drop=True)
    pd.testing.assert_frame_equal(s1, s2, check_exact=True)

    # 2. RF publication-lag: DTB3 observed 2024-03-31 00:00Z with knowledge_time=2024-04-01 00:00Z
    #    must NOT be visible to an equity-close decision at 2024-03-31 21:00Z
    dec_idx = pd.DatetimeIndex(
        [
            pd.Timestamp("2024-03-30 21:00:00Z"),
            pd.Timestamp("2024-03-31 21:00:00Z"),
            pd.Timestamp("2024-04-01 21:00:00Z"),
        ]
    )
    rf_a = pd.DataFrame(
        {
            "symbol": ["DTB3", "DTB3"],
            "event_time": [pd.Timestamp("2024-03-29 00:00:00Z"), pd.Timestamp("2024-03-31 00:00:00Z")],
            "knowledge_time": [pd.Timestamp("2024-03-30 00:00:00Z"), pd.Timestamp("2024-04-01 00:00:00Z")],
            "value": [0.04, 0.04],
        }
    )
    rf_b = rf_a.copy()
    rf_b.loc[1, "value"] = 0.50
    rf_asof = pd.Timestamp("2024-04-02 00:00:00Z")
    out_a = logic._align_rf(PointInTimeView(rf_a, rf_asof), dec_idx)
    out_b = logic._align_rf(PointInTimeView(rf_b, rf_asof), dec_idx)
    assert out_a[0] == out_b[0] == pytest.approx(0.04 / 365.0)
    assert out_a[1] == out_b[1] == pytest.approx(0.04 / 365.0)  # 2024-03-31 21:00Z cannot see 2024-04-01 KT
    assert out_b[2] == pytest.approx(0.50 / 365.0)  # 2024-04-01 21:00Z sees it


def test_allocator_dynamic_constituents_and_lookthrough_linearity():
    df4 = _make_strat_df(n_days=200, n_strats=4, seed=7)
    rates = _make_rates_df(200)
    as_of = df4["knowledge_time"].max()

    # Fewer than 2 constituents -> clean empty/flat guard
    df1 = df4[df4["symbol"] == "strat-test-0"].copy()
    r1 = logic.run(PointInTimeView(df1, as_of), with_grid=False, with_waterfall=False)
    assert r1["diagnostics"]["n_constituents"] == 1
    assert r1["book"].empty

    # 3 vs 4 constituents adapt cleanly
    df3 = df4[df4["symbol"].isin(["strat-test-0", "strat-test-1", "strat-test-2"])].copy()
    r3 = logic.run(
        PointInTimeView(df3, as_of),
        rates_view=PointInTimeView(rates, as_of),
        with_grid=False,
        with_waterfall=False,
    )
    r4 = logic.run(
        PointInTimeView(df4, as_of),
        rates_view=PointInTimeView(rates, as_of),
        with_grid=True,
        with_waterfall=True,
    )
    assert r3["diagnostics"]["n_constituents"] == 3
    assert r4["diagnostics"]["n_constituents"] == 4
    assert len(r4["diagnostics"]["waterfall"]) == 5
    # All 5 waterfall steps evaluate on the exact same post-warmup window [min_obs:]
    expected_n = len(r4["book"]) - int(logic.DEFAULTS["min_obs"])
    assert [w["n_obs"] for w in r4["diagnostics"]["waterfall"]] == [expected_n] * 5
    assert r4["trials"]["config_id"].nunique() == 6

    # Look-through accounting exactness (<= 1e-12) against manual matrix multiplication
    sig_piv = r4["signals"].pivot(index="ts", columns="symbol", values="weight").sort_index()
    w_held = sig_piv.shift(1).fillna(0.0).to_numpy(dtype=float)
    gross_piv = (
        df4.pivot(index="event_time", columns="symbol", values="gross_return")
        .reindex(columns=sig_piv.columns)
        .sort_index()
    )
    turn_piv = (
        df4.pivot(index="event_time", columns="symbol", values="turnover").reindex(columns=sig_piv.columns).sort_index()
    )
    imp_piv = (
        df4.pivot(index="event_time", columns="symbol", values="impact_unit")
        .reindex(columns=sig_piv.columns)
        .sort_index()
    )
    manual_gross = np.sum(w_held * gross_piv.to_numpy(dtype=float), axis=1)
    manual_rebal = np.abs(np.diff(w_held, axis=0, prepend=np.zeros((1, w_held.shape[1])))).sum(axis=1)
    manual_turn = np.sum(w_held * turn_piv.to_numpy(dtype=float), axis=1) + manual_rebal
    manual_imp = np.sum(np.abs(w_held) ** 1.5 * imp_piv.to_numpy(dtype=float), axis=1)
    assert np.allclose(r4["book"]["gross_return"].to_numpy(), manual_gross, atol=1e-12)
    assert np.allclose(r4["book"]["turnover"].to_numpy(), manual_turn, atol=1e-12)
    assert np.allclose(r4["book"]["impact_unit"].to_numpy(), manual_imp, atol=1e-12)

    # M8.5 additive diagnostic: last_risk_contributions keys match constituents, finite, sum == 1.0 (or 0.0 if flat)
    lrc = r4["diagnostics"]["last_risk_contributions"]
    assert list(lrc.keys()) == list(r4["diagnostics"]["constituents"])
    vals = list(lrc.values())
    assert all(np.isfinite(vals))
    if r4["diagnostics"]["rebal_days"] > 0:
        assert np.isclose(sum(vals), 1.0, atol=1e-9)
    else:
        assert sum(vals) == 0.0
    assert r1["diagnostics"]["last_risk_contributions"] == {}
    assert r1["diagnostics"]["last_weights"] == {}


def test_allocator_all_grid_configs_future_perturbation_bit_identical():
    df = _make_strat_df(n_days=200, n_strats=4, seed=99)
    rates = _make_rates_df(200)
    as_of = df["knowledge_time"].max()
    cut_ts = sorted(df["event_time"].unique())[130]

    df_pert = df.copy()
    mask = df_pert["event_time"] >= cut_ts
    df_pert.loc[mask, "gross_return"] = df_pert.loc[mask, "gross_return"] * -5.0 + 0.123
    df_pert.loc[mask, "turnover"] = 0.99
    rates_pert = rates.copy()
    rates_pert.loc[rates_pert["event_time"] >= cut_ts, "value"] = 0.25

    for cid, cfg in logic.grid_configs().items():
        params = {**logic.DEFAULTS, **cfg}
        base = logic.run(
            PointInTimeView(df, as_of),
            params,
            rates_view=PointInTimeView(rates, as_of),
            with_grid=False,
            with_waterfall=False,
        )
        pert = logic.run(
            PointInTimeView(df_pert, as_of),
            params,
            rates_view=PointInTimeView(rates_pert, as_of),
            with_grid=False,
            with_waterfall=False,
        )
        # Every book row strictly before cut_ts must be bit-identical
        b1 = base["book"][base["book"]["ts"] < cut_ts].reset_index(drop=True)
        b2 = pert["book"][pert["book"]["ts"] < cut_ts].reset_index(drop=True)
        pd.testing.assert_frame_equal(b1, b2, check_exact=True)
        # Every target weight strictly before cut_ts must be bit-identical
        s1 = base["signals"][base["signals"]["ts"] < cut_ts].reset_index(drop=True)
        s2 = pert["signals"][pert["signals"]["ts"] < cut_ts].reset_index(drop=True)
        pd.testing.assert_frame_equal(s1, s2, check_exact=True), f"leak in grid config {cid}"


# ---- Manifest, topology, tearsheet & scheduler DAG ------------------------------------------------


def test_allocator_manifest_topology_and_tearsheet_csp():
    manifest_path = ROOT / "modules" / "meta" / "allocator" / "module.manifest.json"
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    m = ModuleManifest.model_validate(raw)
    assert m.kind == "allocator"
    assert m.contract == "1.2"
    assert m.trials == 6
    assert m.topology is not None and m.topology.networks == ["qsp_compute"]
    assert m.capabilities_required == ["strategy.returns", "macro.us.rates"]
    assert m.capabilities_provided == ["portfolio.target_weights"]
    assert m.egress is None

    # Tearsheet keeps CSP default-src 'none' and zero <script>
    from qsp_core import evaluate

    idx = pd.date_range("2024-01-01", periods=80, freq="1D", tz="UTC")
    rng = np.random.default_rng(1)
    doc = evaluate.evaluate(
        evaluate.Inputs(
            module_id="allocator",
            index=idx,
            gross=rng.normal(0.001, 0.01, len(idx)),
            turnover=np.full(len(idx), 0.02),
            periods_per_year=365.0,
            bucket="1d",
            cost_bps=10.0,
            provenance={"data_mode": "simulated", "snapshot_hash": "abc123", "as_of": "2024-03-20T00:00:00Z"},
            bootstrap=0,
        )
    )
    html = report.tearsheet_html(doc)
    assert "<script" not in html.lower()
    assert "allocator" in html
    assert "<svg" in html.lower()
    # Flat/cash walk-forward windows with None Sharpe must not crash bar_pairs
    svg = report.bar_pairs(["2024-01", "2024-02"], [None, 1.2], [0.5, None])  # type: ignore[list-item]
    assert "<svg" in svg


def test_scheduler_two_stage_dag_runs_strategies_before_allocator(monkeypatch):
    from control_plane.events import EventBus
    from control_plane.registry import Registry
    from control_plane.scheduler import Scheduler

    reg = Registry(ttl=60.0)
    bus = EventBus()
    s1 = ModuleManifest.model_validate(
        {
            "module_id": "strat-alpha",
            "kind": "strategy",
            "version": "0.1.0",
            "contract": "1.2",
            "capabilities_required": ["macro.us.rates"],
            "capabilities_provided": ["strategy.returns"],
            "ui": {"label": "Alpha", "color": "#111111"},
        }
    )
    al = ModuleManifest.model_validate(
        json.loads((ROOT / "modules" / "meta" / "allocator" / "module.manifest.json").read_text(encoding="utf-8"))
    )
    reg.register(s1, "inst-s1")
    reg.register(al, "inst-al")

    order: list[tuple[str, str]] = []
    sched = Scheduler(reg, bus, "http://hub:8000", "adm", auto_run=False)

    async def fake_hub(client, method, path, **kw):
        if path == "/v1/state":
            return {"mode": "simulated", "active_snapshots": {"simulated": "snap1"}}
        return {
            "snapshot_hash": "snap1",
            "max_event_time": "2025-02-01T00:00:00Z",
            "capabilities": {"macro.us.rates": {}},
        }

    async def fake_job(client, lease, endpoint, body):
        order.append(("start", lease.module_id))
        await asyncio.sleep(0.02 if lease.module_id == "strat-alpha" else 0.005)
        order.append(("end", lease.module_id))
        return {"status": "succeeded"}

    monkeypatch.setattr(sched, "_hub", fake_hub)
    monkeypatch.setattr(sched, "_job", fake_job)

    async def run_pipe():
        import httpx
        from control_plane.scheduler import Pipeline

        pipe = Pipeline(pipeline_id="p1", modules=None, refresh=False)
        async with httpx.AsyncClient() as client:
            await sched._execute(client, pipe, as_of=None)
        return pipe

    pipe = asyncio.run(run_pipe())
    assert pipe.runs["strat-alpha"]["status"] == "succeeded"
    assert pipe.runs["allocator"]["status"] == "succeeded"
    assert order.index(("end", "strat-alpha")) < order.index(("start", "allocator"))


# ---- data-hub GET /v1/datasets/strategy.returns ---------------------------------------------------


def test_datahub_strategy_returns_endpoint_causality_and_guards(monkeypatch):
    from data_hub import main

    admin_hdr = {"Authorization": "Bearer test-admin-token"}
    admin = TestClient(main.app, headers=admin_hdr)
    ingest = TestClient(main.ingest_app)

    mkt = sim.generate_market(
        2026,
        start=pd.Timestamp("2025-01-01", tz="UTC"),
        n_days=20,
        inject_faults=False,
    )
    sess = ingest.post(
        "/v1/ingest/sessions/open",
        json={"module_id": "simulator", "data_mode": "simulated", "rng_seed": 2026, "run_id": "m7-sim"},
    ).json()
    for cap, df in mkt.items():
        for _, part in df.groupby("symbol"):
            ingest.post(
                f"/v1/ingest/{cap}",
                content=table_to_ipc(frame_to_table(part, CAPABILITY_SCHEMAS[cap]), {"session_id": sess["session_id"]}),
            )
    ingest.post("/v1/ingest/sessions/close", json={"session_id": sess["session_id"]})
    snap = admin.post("/v1/snapshots/commit", json={"data_mode": "simulated"}).json()["snapshot_hash"]

    idx = pd.date_range("2025-01-02", periods=10, freq="1D", tz="UTC")
    full_schema = RETURNS_SCHEMA.append(RETURNS_OPTIONAL.field("impact_unit"))
    for mid, ret_val in (("strat-a", 0.001), ("strat-b", 0.002), ("allocator", 0.099)):
        book = pd.DataFrame(
            {
                "ts": idx,
                "gross_return": ret_val,
                "turnover": 0.05,
                "gross_exposure": 1.0,
                "net_exposure": 1.0,
                "impact_unit": 1e-6,
            }
        )
        sig = pd.DataFrame({"ts": idx[:1], "symbol": ["SIMBTC"], "weight": [1.0]})
        env = {
            "module_id": mid,
            "module_version": "0.1.0",
            "data_mode": "simulated",
            "snapshot_hash": snap,
            "rng_seed": 2026,
            "as_of": "2025-01-20T00:00:00+00:00",
            "run_id": f"m7-{mid}",
            "created_at": datetime.now(UTC).isoformat(),
            "trials": 1,
            "params": {},
        }
        assert (
            admin.post(
                "/v1/results",
                params={"kind": "signals"},
                content=table_to_ipc(frame_to_table(sig, SIGNALS_SCHEMA), env),
            ).status_code
            == 200
        )
        assert (
            admin.post(
                "/v1/results", params={"kind": "returns"}, content=table_to_ipc(frame_to_table(book, full_schema), env)
            ).status_code
            == 200
        )

    # Without as_of -> 400
    assert admin.get("/v1/datasets/strategy.returns").status_code == 400

    # With as_of -> excludes allocator self, returns strictly <= as_of
    resp = admin.get(
        "/v1/datasets/strategy.returns",
        params={"as_of": "2025-01-06T00:00:00Z", "snapshot": snap},
    )
    assert resp.status_code == 200
    tbl, _ = ipc_to_table(resp.content)
    got = tbl.to_pandas()
    assert set(got["symbol"].unique()) == {"strat-a", "strat-b"}
    assert pd.to_datetime(got["event_time"], utc=True).max() <= pd.Timestamp("2025-01-06T00:00:00Z")
    assert len(got) == 10  # 5 days * 2 strategies

    # Holdout-bounded principal refused beyond read_ceiling
    async def resolve(token):
        if token == "alloc-tok":
            return {"module_id": "allocator", "kind": "allocator", "read_ceiling": "2025-01-05T00:00:00+00:00"}
        return None

    monkeypatch.setattr(main, "_resolve_lease", resolve)
    main._reader_cache.clear()
    al_client = TestClient(main.app, headers={"Authorization": "Bearer alloc-tok"})
    assert (
        al_client.get(
            "/v1/datasets/strategy.returns",
            params={"as_of": "2025-01-10T00:00:00Z", "snapshot": snap},
        ).status_code
        == 403
    )


def test_allocator_main_on_run_publishes_via_strategy_context():
    from allocator_mod import main as alloc_main
    from qsp_core import runtime
    from qsp_core.contract import RunRequest

    df = _make_strat_df(n_days=90, n_strats=3, seed=11)
    rates = _make_rates_df(90)
    as_of = df["knowledge_time"].max()
    published: dict[str, tuple] = {}

    class FakeHub:
        def publish(self, kind, table, envelope, token):
            published[kind] = (table, envelope)
            return {"kind": kind, "rows": table.num_rows}

    class FakeMod:
        def require_token(self):
            return "tok-test"

        datahub = FakeHub()
        manifest = ModuleManifest.model_validate(
            json.loads((ROOT / "modules" / "meta" / "allocator" / "module.manifest.json").read_text(encoding="utf-8"))
        )

    req = RunRequest(
        run_id="r-test-onrun",
        snapshot_hash="snap-test",
        data_mode="simulated",
        as_of=as_of.to_pydatetime(),
        rng_seed=2026,
        params={},
    )
    job = runtime.JobState(run_id="r-test-onrun", kind="run")
    ctx = runtime.StrategyContext(FakeMod(), req, job)  # type: ignore[arg-type]
    ctx.dataset = lambda cap, revisions="all": df if cap == "strategy.returns" else rates  # type: ignore[method-assign]

    res = alloc_main.on_run(ctx)
    assert set(published) == {"trials", "signals", "returns"}
    assert res["kind"] == "returns" and res["rows"] == 90
    trials_tbl, trials_env = published["trials"]
    assert trials_tbl.num_rows == 90 * 6
    assert len(trials_env["params"]["grid"]) == 6
    assert published["signals"][0].num_rows == 90 * 3


def test_scheduler_job_retries_transient_poll_disconnect(monkeypatch):
    import httpx
    from control_plane.events import EventBus
    from control_plane.registry import Registry
    from control_plane.scheduler import PipelineError, Scheduler

    reg = Registry(ttl=60.0)
    bus = EventBus()
    s1 = ModuleManifest.model_validate(
        {
            "module_id": "strat-alpha",
            "kind": "strategy",
            "version": "0.1.0",
            "contract": "1.2",
            "capabilities_required": ["macro.us.rates"],
            "capabilities_provided": ["strategy.returns"],
            "ui": {"label": "Alpha", "color": "#111111"},
        }
    )
    lease = reg.register(s1, "inst-s1")
    sched = Scheduler(reg, bus, "http://hub:8000", "adm", auto_run=False)

    async def fast_sleep(_: float) -> None:
        return None

    monkeypatch.setattr(asyncio, "sleep", fast_sleep)

    class FakeResp:
        def __init__(self, payload: dict):
            self.status_code = 200
            self._payload = payload
            self.text = ""

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return self._payload

    # 1. Recovers after transient RemoteProtocolError + ReadTimeout
    calls = {"n": 0}

    class RecoverClient:
        async def post(self, url, json, headers):
            return FakeResp({"ok": True})

        async def get(self, url):
            calls["n"] += 1
            if calls["n"] == 1:
                raise httpx.RemoteProtocolError("Server disconnected without sending a response.")
            if calls["n"] == 2:
                raise httpx.ReadTimeout("")
            if calls["n"] == 3:
                return FakeResp({"status": "running"})
            return FakeResp({"status": "succeeded"})

    res = asyncio.run(sched._job(RecoverClient(), lease, "/v1/run", {"run_id": "r1"}))  # type: ignore[arg-type]
    assert res["status"] == "succeeded" and calls["n"] == 4

    # 2. Fails cleanly after 6 consecutive poll errors
    fail_calls = {"n": 0}

    class FailingClient:
        async def post(self, url, json, headers):
            return FakeResp({"ok": True})

        async def get(self, url):
            fail_calls["n"] += 1
            raise httpx.ReadTimeout("")

    with pytest.raises(PipelineError, match="ReadTimeout"):
        asyncio.run(sched._job(FailingClient(), lease, "/v1/run", {"run_id": "r2"}))  # type: ignore[arg-type]
    assert fail_calls["n"] == 6
