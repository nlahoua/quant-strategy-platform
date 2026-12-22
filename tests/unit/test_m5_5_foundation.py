"""Milestone M5.5 Phase 1 Foundation unit tests.

Covers:
* ``qsp_core.runtime.serve`` optional pre-loaded ``manifest`` parameter
* ``qsp_core.math_spec`` Dual-Layer registry structure, 1:1 code parity anchors, and dynamic KPI population
* Additive archetype quality KPI diagnostics in all 4 strategy ``logic.py`` modules
* ``resolve_index_id`` (``SIM200`` vs ``SP500`` vs single-index fallback) and ``POST_PUB_START`` slices
* ``qsp_core.evaluate`` ``diagnostics``, ``post_publication`` (tz-aware & naive), and ``math_spec`` wiring
* ``data_hub`` endpoints: ``/v1/auth/whoami``, ``/v1/math-specs``, ``/v1/math-specs/{module_id}``,
  ``/v1/health/data``, and ``compare.py`` diagnostics pass-through
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from qsp_core import evaluate, math_spec, runtime, sim
from qsp_core.arrowio import frame_to_table, table_to_ipc
from qsp_core.bitemporal import PointInTimeView
from qsp_core.contract import CAPABILITY_SCHEMAS, RETURNS_SCHEMA, SIGNALS_SCHEMA, ModuleManifest

EXPECTED_SECTIONS = ["filtration", "estimators", "optimization", "execution_costs", "bias_decomposition"]


def _make_manifest(module_id: str = "strat-test") -> ModuleManifest:
    return ModuleManifest.model_validate(
        {
            "contract": "1.2",
            "module_id": module_id,
            "version": "0.1.0",
            "kind": "strategy",
            "port": 8080,
            "capabilities_required": ["crypto.spot.ohlcv"],
            "ui": {"label": "Test", "color": "#1f6feb"},
        }
    )


# ---- runtime.serve -------------------------------------------------------------------------------


def test_runtime_serve_accepts_manifest_object(monkeypatch):
    captured: dict = {}
    monkeypatch.setattr(runtime, "configure_logging", lambda: None)
    monkeypatch.setattr(runtime, "install_egress_policy", lambda m: captured.setdefault("egress", m.module_id))
    monkeypatch.setattr(
        runtime,
        "load_manifest",
        lambda path=None: (_ for _ in ()).throw(AssertionError("load_manifest must not be called when manifest given")),
    )

    def fake_run(app, host, port, log_level, timeout_graceful_shutdown):
        captured["title"] = app.title
        captured["port"] = port

    monkeypatch.setattr(runtime.uvicorn, "run", fake_run)
    m = _make_manifest("strat-in-memory")
    runtime.serve(manifest=m)
    assert captured == {"egress": "strat-in-memory", "title": "strat-in-memory", "port": 8080}


# ---- math_spec -----------------------------------------------------------------------------------


def test_math_spec_registry_structure_and_code_parity():
    assert set(math_spec.MATH_SPEC_IDS) == {
        "strat-cluster-momentum",
        "strat-sentiment",
        "strat-garch-breakout",
        "strat-garch-intraday",
        "strat-trend-carry",
        "strat-dsp-kalman",
        "strat-stat-arb",
        "strat-macro-etf-rotator",
        "strat-residual-momentum",
        "strat-dsp-supersmoother",
        "allocator",
        "portfolio-optimizer",
    }
    specs = math_spec.list_math_specs()
    assert len(specs) == 12
    assert [s["module_id"] for s in math_spec.list_math_specs(["strat-sentiment"])] == ["strat-sentiment"]

    expected_cal = {
        "strat-cluster-momentum": 252,
        "strat-sentiment": 252,
        "strat-garch-breakout": 365,
        "strat-garch-intraday": 365,
        "strat-trend-carry": 365,
        "strat-dsp-kalman": 252,
        "strat-stat-arb": 252,
        "strat-macro-etf-rotator": 252,
        "strat-residual-momentum": 252,
        "strat-dsp-supersmoother": 365,
        "allocator": 365,
        "portfolio-optimizer": 252,
    }
    for s in specs:
        assert s["calendar"] == expected_cal[s["module_id"]]
        assert s["archetype"] and s["title"]
        assert s["data_mode"] is None
        assert [sec["id"] for sec in s["sections"]] == EXPECTED_SECTIONS
        for sec in s["sections"]:
            assert sec["title"] and sec["prose"] and sec["source_ref"]
            assert isinstance(sec["latex_blocks"], list) and len(sec["latex_blocks"]) >= 1
        assert len(s["kpis"]) >= 6
        for k in s["kpis"]:
            assert {
                "key",
                "label",
                "formula_latex",
                "target_range",
                "red_flag",
                "value_sim",
                "value_live",
                "measured",
                "unit",
                "status",
            } <= set(k)
            assert k["measured"] is None and k["status"] == "grey"

    # Key 1:1 implementation anchors
    cm = " ".join(
        b for sec in math_spec.build_math_spec("strat-cluster-momentum")["sections"] for b in sec["latex_blocks"]
    )
    assert r"\mathrm{TARGET\_RSI}" in cm and "252" in cm and r"s^{3/2}" in cm and r"\mathrm{ddof}=0" in cm

    se = " ".join(b for sec in math_spec.build_math_spec("strat-sentiment")["sections"] for b in sec["latex_blocks"])
    assert r"\ln(1 + \mathrm{views}" in se and r"\mathrm{ddof}=1" in se

    gb = " ".join(
        b for sec in math_spec.build_math_spec("strat-garch-breakout")["sections"] for b in sec["latex_blocks"]
    )
    assert "rescale" in gb and "10^4" in gb and "0.94" in gb and "0.06" in gb

    gi = " ".join(
        b for sec in math_spec.build_math_spec("strat-garch-intraday")["sections"] for b in sec["latex_blocks"]
    )
    assert "RV_{i,d}" in gi and "288" in gi and "rescale" in gi and "flatten" in gi
    assert len(math_spec.build_math_spec("strat-garch-intraday")["kpis"]) == 12

    tc = " ".join(b for sec in math_spec.build_math_spec("strat-trend-carry")["sections"] for b in sec["latex_blocks"])
    assert "-f_{i,t}" in tc and "365" in tc and r"\tanh" in tc

    al_spec = math_spec.build_math_spec("allocator")
    al = " ".join(b for sec in al_spec["sections"] for b in sec["latex_blocks"])
    al_prose = " ".join(sec["prose"] for sec in al_spec["sections"])
    assert r"\widehat{\Sigma}_t" in al and r"\mathrm{RC}_k" in al and r"\mathrm{DR}" in al
    assert "ERC" in al_prose and "Hierarchical Risk Parity" in al_prose and "Spinu" in al_prose
    assert len(al_spec["kpis"]) == 11

    with pytest.raises(KeyError):
        math_spec.build_math_spec("strat-does-not-exist")


def test_math_spec_dynamic_population_sim_vs_live():
    sim_doc = {
        "provenance": {"data_mode": "simulated", "data_origin": "simulated"},
        "diagnostics": {
            "silhouette": 0.25,
            "optimizer_fallback_rate": 0.05,
            "effective_n": 12.0,
            "waterfall": [{"step": "s1", "sharpe": 0.8, "cagr": 0.1}],
        },
        "factor_attribution": {"r2": 0.72, "alpha_t": 2.4},
    }
    spec_sim = math_spec.build_math_spec("strat-cluster-momentum", sim_doc)
    assert spec_sim["data_mode"] == "simulated"
    assert len(spec_sim["waterfall"]) == 1
    by_key = {k["key"]: k for k in spec_sim["kpis"]}
    assert by_key["silhouette"]["value_sim"] == pytest.approx(0.25)
    assert by_key["silhouette"]["value_live"] is None
    assert by_key["silhouette"]["status"] == "green"
    assert by_key["ff5_r2"]["measured"] == pytest.approx(0.72)
    assert by_key["ff5_alpha_t"]["status"] == "green"

    live_doc = {
        "provenance": {"data_mode": "replay", "data_origin": "replay(online)"},
        "diagnostics": {"ic_mean": -0.01, "coverage_ratio": 0.82},
    }
    spec_live = math_spec.build_math_spec("strat-sentiment", live_doc)
    by_key_live = {k["key"]: k for k in spec_live["kpis"]}
    assert by_key_live["ic_mean"]["value_sim"] is None
    assert by_key_live["ic_mean"]["value_live"] == pytest.approx(-0.01)
    assert by_key_live["ic_mean"]["status"] == "red"
    assert by_key_live["coverage_ratio"]["status"] == "green"


# ---- resolve_index_id & POST_PUB_START -----------------------------------------------------------


def test_resolve_index_id_both_strategies():
    from cluster_momentum import logic as cm_logic
    from sentiment import logic as se_logic

    for mod in (cm_logic, se_logic):
        assert pd.Timestamp("2023-11-01", tz="UTC") == mod.POST_PUB_START
        uni_sim = pd.DataFrame({"index_id": ["SIM200", "SIM200"]})
        uni_sp = pd.DataFrame({"index_id": ["SP500", "SP500"]})
        uni_sp_plus = pd.DataFrame({"index_id": ["SP500", "NDX100"]})
        uni_single = pd.DataFrame({"index_id": ["CUSTOM"]})
        uni_multi = pd.DataFrame({"index_id": ["A", "B"]})
        assert mod.resolve_index_id(uni_sim, "SIM200") == "SIM200"
        assert mod.resolve_index_id(uni_sp, "SIM200") == "SP500"
        assert mod.resolve_index_id(uni_sp_plus, "SIM200") == "SP500"
        assert mod.resolve_index_id(uni_single, "SIM200") == "CUSTOM"
        assert mod.resolve_index_id(uni_multi, "SIM200") == "SIM200"
        assert mod.resolve_index_id(pd.DataFrame(), "SIM200") == "SIM200"


# ---- strategy diagnostics ------------------------------------------------------------------------


def test_garch_breakout_diagnostics_and_causal_ewma():
    from garch_breakout import logic as gb_logic

    rng = np.random.default_rng(7)
    idx = pd.date_range("2025-01-01", periods=500, freq="1h", tz="UTC")
    r = pd.Series(rng.normal(0.0, 0.01, len(idx)), index=idx)
    e1 = gb_logic._ewma_var_causal(r)
    r_pert = r.copy()
    r_pert.iloc[250:] = 0.5
    e2 = gb_logic._ewma_var_causal(r_pert)
    pd.testing.assert_series_equal(e1.iloc[:251], e2.iloc[:251])  # decision at 250 sees returns <= 249

    # Run on a small synthetic spot market window (110 days)
    mkt = sim.generate_market(
        42,
        start=pd.Timestamp("2025-01-01", tz="UTC"),
        n_days=110,
        inject_faults=False,
    )
    spot = mkt["crypto.spot.ohlcv"]
    as_of = spot["knowledge_time"].max()
    view = PointInTimeView(spot, as_of, ("symbol",))
    res = gb_logic.run(view, params={"window_days": 30, "refit_days": 14}, with_grid=False)
    d = res["diagnostics"]
    for key in (
        "qlike",
        "mse",
        "mz_r2",
        "dm_t_vs_ewma",
        "convergence_rate",
        "mean_persistence",
        "trades_per_day",
        "mean_trade_gross_bps",
        "mean_bar_active_gross_bps",
        "long_gross_pnl",
        "short_gross_pnl",
        "long_pnl_share",
        "short_pnl_share",
    ):
        assert key in d, f"missing {key}"
    assert math.isfinite(d["qlike"]) and math.isfinite(d["mse"]) and d["mse"] >= 0.0
    assert 0.0 <= d["convergence_rate"] <= 1.0
    assert 0.0 <= d["mean_persistence"] < 2.0
    assert d["trades_per_day"] >= 0.0
    assert abs(d["long_pnl_share"]) + abs(d["short_pnl_share"]) == pytest.approx(1.0) or (
        d["long_gross_pnl"] == 0.0 and d["short_gross_pnl"] == 0.0
    )


def test_trend_carry_diagnostics():
    from trend_carry import logic as tc_logic

    mkt = sim.generate_market(
        42,
        start=pd.Timestamp("2025-01-01", tz="UTC"),
        n_days=270,
        inject_faults=False,
    )
    perp = mkt["crypto.spot.ohlcv"]
    fund = mkt["crypto.perp.funding"]
    as_of = max(perp["knowledge_time"].max(), fund["knowledge_time"].max())
    res = tc_logic.run(
        PointInTimeView(perp, as_of, ("symbol",)),
        PointInTimeView(fund, as_of, ("symbol",)),
        with_grid=False,
    )
    d = res["diagnostics"]
    for key in (
        "price_trend_pnl",
        "funding_pnl",
        "carry_pnl_share",
        "realized_ann_vol",
        "vol_target_ratio",
        "funding_basis_capture_bps_yr",
        "band_turnover_saved_pct",
        "avg_holding_days",
        "high_funding_sharpe",
        "low_funding_sharpe",
    ):
        assert key in d, f"missing {key}"
    assert math.isfinite(d["price_trend_pnl"]) and math.isfinite(d["funding_pnl"])
    assert abs((d["price_trend_pnl"] + d["funding_pnl"]) - float(res["book"]["gross_return"].sum())) < 1e-12
    assert -1.0 <= d["carry_pnl_share"] <= 1.0
    assert d["realized_ann_vol"] >= 0.0 and d["vol_target_ratio"] >= 0.0
    assert 0.0 <= d["band_turnover_saved_pct"] <= 1.0
    assert d["avg_holding_days"] is None or d["avg_holding_days"] > 0.0


def test_cluster_and_sentiment_post_pub_diagnostics():
    from cluster_momentum import logic as cm_logic
    from sentiment import logic as se_logic

    eq = sim.generate_equities(
        11,
        latent=True,
        start=pd.Timestamp("2018-01-02", tz="UTC"),
        end=pd.Timestamp("2024-03-31", tz="UTC"),
        n_names=60,
        n_members=40,
    )
    lat = eq.pop("_latent")
    att = sim.generate_attention(11, lat)
    as_of = max(eq["equities.us.ohlcv"]["knowledge_time"].max(), att["knowledge_time"].max())

    def view(df, keys=("symbol",)):
        return PointInTimeView(df[(df["event_time"] <= as_of) & (df["knowledge_time"] <= as_of)], as_of, keys)

    cm_res = cm_logic.run(
        view(eq["equities.us.ohlcv"]),
        view(eq["equities.us.universe"], ("index_id", "symbol")),
        view(eq["equities.us.factors"]),
        view(eq["macro.us.rates"]),
        params={"top_n": 30},
        with_grid=False,
        with_waterfall=False,
    )
    cd = cm_res["diagnostics"]
    assert cd["index_id_resolved"] == "SIM200"
    assert cd["post_publication_n"] > 20
    assert cd["post_publication_sharpe"] is not None and math.isfinite(cd["post_publication_sharpe"])
    assert cd["post_publication_cagr"] is not None and math.isfinite(cd["post_publication_cagr"])

    se_res = se_logic.run(
        view(eq["equities.us.ohlcv"]),
        view(eq["equities.us.universe"], ("index_id", "symbol")),
        view(att),
        with_grid=False,
        with_waterfall=False,
    )
    sd = se_res["diagnostics"]
    assert sd["index_id_resolved"] == "SIM200"
    assert sd["post_publication_sharpe"] is not None and math.isfinite(sd["post_publication_sharpe"])
    assert sd["post_publication_cagr"] is not None and math.isfinite(sd["post_publication_cagr"])
    assert "post_publication_ic_mean" in sd


# ---- evaluate.py wiring --------------------------------------------------------------------------


@pytest.mark.parametrize("tz", [None, "UTC"])
def test_evaluate_diagnostics_post_pub_and_math_spec(tz):
    rng = np.random.default_rng(1)
    idx = pd.date_range("2023-09-01", periods=150, freq="1D", tz=tz)
    inp = evaluate.Inputs(
        module_id="strat-trend-carry",
        index=idx,
        gross=rng.normal(0.001, 0.01, len(idx)),
        turnover=np.full(len(idx), 0.05),
        periods_per_year=365.0,
        bucket="1d",
        cost_bps=5.0,
        provenance={"data_mode": "simulated", "data_origin": "simulated"},
        diagnostics={"funding_pnl": 0.04, "band_turnover_saved_pct": 0.32},
        bootstrap=0,
    )
    doc = evaluate.evaluate(inp)
    assert doc["diagnostics"]["funding_pnl"] == 0.04
    pp = doc["post_publication"]
    assert set(pp) == {"start", "end", "n", "sharpe", "cagr", "max_drawdown"}
    assert pp["n"] >= 20 and math.isfinite(pp["sharpe"])
    assert doc["math_spec"]["module_id"] == "strat-trend-carry"
    by_key = {k["key"]: k for k in doc["math_spec"]["kpis"]}
    assert by_key["funding_pnl"]["value_sim"] == pytest.approx(0.04)
    assert by_key["band_turnover_saved_pct"]["value_sim"] == pytest.approx(0.32)

    # Fewer than 20 post-publication bars -> empty dict
    short = evaluate.Inputs(
        module_id="strat-trend-carry",
        index=pd.date_range("2023-01-01", periods=60, freq="1D", tz=tz),
        gross=rng.normal(0.0, 0.01, 60),
        turnover=np.full(60, 0.05),
        periods_per_year=365.0,
        bucket="1d",
        cost_bps=5.0,
        bootstrap=0,
    )
    assert evaluate.evaluate(short)["post_publication"] == {}


# ---- data-hub endpoints --------------------------------------------------------------------------


def test_datahub_m5_5_endpoints(monkeypatch):
    from data_hub import main

    admin_hdr = {"Authorization": "Bearer test-admin-token"}
    monkeypatch.setattr(main, "VIEWER_TOKEN", "viewer-tok")
    viewer_hdr = {"Authorization": "Bearer viewer-tok"}

    anon = TestClient(main.app)
    admin = TestClient(main.app, headers=admin_hdr)
    viewer = TestClient(main.app, headers=viewer_hdr)

    # /v1/auth/whoami
    assert anon.get("/v1/auth/whoami").status_code == 401
    assert admin.get("/v1/auth/whoami").json() == {"principal": "admin", "kind": "admin"}
    assert viewer.get("/v1/auth/whoami").json() == {"principal": "viewer", "kind": "viewer"}

    # /v1/math-specs & /v1/math-specs/{module_id}
    assert anon.get("/v1/math-specs").status_code == 401
    all_specs = viewer.get("/v1/math-specs")
    assert all_specs.status_code == 200 and len(all_specs.json()) == 12
    one = viewer.get("/v1/math-specs/strat-trend-carry")
    assert one.status_code == 200 and one.json()["calendar"] == 365
    assert viewer.get("/v1/math-specs/unknown").status_code == 404

    # /v1/health/data
    assert anon.get("/v1/health/data").status_code == 401
    hd = viewer.get("/v1/health/data")
    assert hd.status_code == 200
    body = hd.json()
    assert {"state", "active_snapshot", "snapshots", "quarantine", "ledgers"} <= set(body)
    assert isinstance(body["snapshots"], list) and len(body["snapshots"]) <= 20
    assert isinstance(body["ledgers"], dict)

    # Holdout-bounded principal refused on unbounded endpoints
    async def resolve(token):
        if token == "rnd-tok":
            return {"module_id": "rnd-alpha-lab", "kind": "rnd", "read_ceiling": "2025-06-30T00:00:00+00:00"}
        return None

    monkeypatch.setattr(main, "_resolve_lease", resolve)
    main._reader_cache.clear()
    rnd = TestClient(main.app, headers={"Authorization": "Bearer rnd-tok"})
    assert rnd.get("/v1/math-specs").status_code == 403
    assert rnd.get("/v1/math-specs/strat-sentiment").status_code == 403
    assert rnd.get("/v1/health/data").status_code == 403

    # Diagnostics pass-through in compare.py -> /v1/evaluation/{module_id}
    ingest = TestClient(main.ingest_app)
    mkt = sim.generate_market(
        2026,
        start=pd.Timestamp("2025-01-01", tz="UTC"),
        n_days=60,
        inject_faults=False,
    )
    sess = ingest.post(
        "/v1/ingest/sessions/open",
        json={"module_id": "simulator", "data_mode": "simulated", "rng_seed": 2026, "run_id": "m55-sim"},
    ).json()
    for cap, df in mkt.items():
        for _, part in df.groupby("symbol"):
            ingest.post(
                f"/v1/ingest/{cap}",
                content=table_to_ipc(frame_to_table(part, CAPABILITY_SCHEMAS[cap]), {"session_id": sess["session_id"]}),
            )
    ingest.post("/v1/ingest/sessions/close", json={"session_id": sess["session_id"]})
    snap = admin.post("/v1/snapshots/commit", json={"data_mode": "simulated"}).json()["snapshot_hash"]
    idx = pd.date_range("2025-01-02", periods=50, freq="1D", tz="UTC")
    book = pd.DataFrame(
        {"ts": idx, "gross_return": 0.001, "turnover": 0.05, "gross_exposure": 1.0, "net_exposure": 1.0}
    )
    env = {
        "module_id": "strat-trend-carry",
        "module_version": "0.1.0",
        "data_mode": "simulated",
        "snapshot_hash": snap,
        "rng_seed": 2026,
        "as_of": "2025-02-28T00:00:00+00:00",
        "run_id": "m55-tc-1",
        "created_at": "2026-12-20T00:00:00+00:00",
        "trials": 1,
        "params": {"diagnostics": {"funding_pnl": 0.123, "band_turnover_saved_pct": 0.45}},
    }
    sig = pd.DataFrame({"ts": idx[:1], "symbol": ["SIMBTC"], "weight": [1.0]})
    assert (
        admin.post(
            "/v1/results", params={"kind": "signals"}, content=table_to_ipc(frame_to_table(sig, SIGNALS_SCHEMA), env)
        ).status_code
        == 200
    )
    assert (
        admin.post(
            "/v1/results", params={"kind": "returns"}, content=table_to_ipc(frame_to_table(book, RETURNS_SCHEMA), env)
        ).status_code
        == 200
    )
    ev = viewer.get("/v1/evaluation/strat-trend-carry").json()
    assert ev["diagnostics"]["funding_pnl"] == pytest.approx(0.123)
    assert ev["math_spec"]["module_id"] == "strat-trend-carry"
    by_key = {k["key"]: k for k in ev["math_spec"]["kpis"]}
    assert by_key["funding_pnl"]["value_sim"] == pytest.approx(0.123)
