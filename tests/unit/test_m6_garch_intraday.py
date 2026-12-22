"""Unit, conformance, estimator-recovery, and causality tests for M6 (strat-garch-intraday, S3)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from garch_intraday import logic
from qsp_core import evaluate, math_spec, report, sim, trials
from qsp_core.bitemporal import PointInTimeView

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "qsp_cli" / "src"))
sys.path.insert(0, str(ROOT / "services" / "data-hub"))
sys.path.insert(0, str(ROOT / "scripts"))


def _build_5m_panel(n_days: int = 280, seed: int = 2026) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    data = sim.generate_garch_regimes(seed=seed, n_days=n_days)
    ohlcv = data["crypto.spot.ohlcv"].copy()
    rates = data["macro.us.rates"].copy()
    as_of = pd.Timestamp(ohlcv["event_time"].max())
    return ohlcv, rates, as_of


def test_module_conformance_and_ci_matrix():
    import ci_modules
    from qsp_cli import conformance

    mod_dir = ROOT / "modules" / "strategies" / "strat-garch-intraday"
    assert conformance.module_issues(mod_dir, ROOT) == []
    ids = {row["id"] for row in ci_modules.matrix()["include"]}
    assert "strat-garch-intraday" in ids


def test_generate_garch_regimes_independent_stream_preserves_generate_market():
    # generate_market(2026) must remain bit-identical (qsp.lock de12ee77d169)
    mk1 = sim.generate_market(2026, n_days=15)["crypto.spot.ohlcv"]
    _ = sim.generate_garch_regimes(seed=2026, n_days=10)
    mk2 = sim.generate_market(2026, n_days=15)["crypto.spot.ohlcv"]
    pd.testing.assert_frame_equal(mk1, mk2)

    reg = sim.generate_garch_regimes(seed=2026, n_days=40)
    df = reg["crypto.spot.ohlcv"]
    assert set(df["symbol"].unique()) == {"REGIME_STAT", "REGIME_MARKOV"}
    assert len(df) == 2 * 40 * 288
    assert (df["knowledge_time"] == df["event_time"]).all()
    assert (df["high"] >= df[["open", "close"]].max(axis=1)).all()
    assert (df["low"] <= df[["open", "close"]].min(axis=1)).all()
    assert (df["volume"] > 0).all()

    rates = reg["macro.us.rates"]
    assert (rates["knowledge_time"] == rates["event_time"] + pd.Timedelta(days=1)).all()
    # Daily aggregated log returns must match ground truth within float64 precision
    for sym in ("REGIME_STAT", "REGIME_MARKOV"):
        px = df[df["symbol"] == sym].set_index("event_time")[["close"]].sort_index()
        d_ret = np.log(logic._daily_close(px)["close"]).diff().dropna()
        truth_r = reg["_truth"]["daily_r"][sym]
        truth_r = pd.Series(truth_r.to_numpy(), index=truth_r.index + pd.Timedelta(days=1))
        diff = (d_ret - truth_r.reindex(d_ret.index)).abs().max()
        assert float(diff) < 1e-12, f"{sym} daily aggregation drift: {diff}"


def test_garch_estimator_parameter_recovery_on_garch_regimes():
    res = logic.validate_estimator(seed=2026, n_days=1200)
    assert res["passed"] is True, json.dumps(res, indent=2)
    st = res["stationary"]
    assert st["converged_ok"] is True
    assert st["err_alpha"] <= 0.055
    assert st["err_beta"] <= 0.075
    assert st["err_persistence"] <= 0.030
    mk = res["markov_tracking"]
    assert mk["corr_fc_vs_true_h"] >= 0.65
    assert mk["mz_r2_vs_true_h"] > 0.25

    # Multi-seed unbiasedness check (eliminates single-draw Student-t sampling noise)
    multi = [logic.validate_estimator(seed=s, n_days=1200) for s in (2026, 7, 42)]
    assert all(r["passed"] for r in multi)
    mean_alpha = float(np.mean([r["stationary"]["est_alpha"] for r in multi]))
    mean_beta = float(np.mean([r["stationary"]["est_beta"] for r in multi]))
    mean_pers = float(np.mean([r["stationary"]["est_persistence"] for r in multi]))
    assert abs(mean_alpha - 0.10) <= 0.020
    assert abs(mean_beta - 0.85) <= 0.030
    assert abs(mean_pers - 0.95) <= 0.015


def test_hardened_zero_overnight_inventory_and_grid_perturbation_causality():
    ohlcv, rates, as_of = _build_5m_panel(n_days=260, seed=2026)
    view = PointInTimeView(ohlcv, as_of)
    rates_view = PointInTimeView(rates, as_of)

    base = logic.run(view, logic.DEFAULTS, rates_view=rates_view, with_grid=True, with_waterfall=True)
    book = base["book"]
    assert len(base["trials"]) == 9
    diag = base["diagnostics"]
    assert len(diag["waterfall"]) == 5
    for k in (
        "qlike",
        "mse",
        "mz_r2",
        "dm_t_vs_ewma",
        "dm_t_vs_rolling",
        "convergence_rate",
        "trades_per_day",
        "mean_trade_gross_bps",
        "breakeven_cost_bps",
        "long_pnl_share",
        "short_pnl_share",
    ):
        assert diag[k] is not None and np.isfinite(float(diag[k])), f"missing/non-finite {k}: {diag[k]}"

    # Zero overnight inventory: gross_exposure at 00:00 and 00:05 UTC must be exactly 0.0
    midnight_mask = (book.index.hour == 0) & (book.index.minute.isin([0, 5]))
    assert midnight_mask.any()
    assert float(book.loc[midnight_mask, "gross_exposure"].abs().max()) == 0.0

    # 1) Pure future perturbation (event_time > cutoff): book (incl. gross_return) is bit-identical
    cutoff = ohlcv["event_time"].min() + pd.Timedelta(days=220)
    perturbed = ohlcv.copy()
    after = perturbed["event_time"] > cutoff
    perturbed.loc[after, "close"] = perturbed.loc[after, "close"] * 3.5
    perturbed.loc[after, "open"] = perturbed.loc[after, "open"] * 3.5
    perturbed.loc[after, "high"] = perturbed.loc[after, "high"] * 3.5
    perturbed.loc[after, "low"] = perturbed.loc[after, "low"] * 3.5
    perturbed.loc[after, "volume"] = perturbed.loc[after, "volume"] * 0.1
    pview_future = PointInTimeView(perturbed, as_of)
    pert_future = logic.run(pview_future, logic.DEFAULTS, rates_view=rates_view, with_grid=True, with_waterfall=False)
    for idx_t, (tb, tp) in enumerate(zip(base["trials"], pert_future["trials"], strict=True)):
        pd.testing.assert_frame_equal(
            tb["book"].loc[:cutoff], tp["book"].loc[:cutoff], check_exact=True, obj=f"future_trial_{idx_t}"
        )

    # 2) Post-cutoff revision to a pre-cutoff bar: signals/positions (turnover, gross_exposure, net_exposure)
    # stay bit-identical because signals use first_release, while latest vintage marks P&L only on the revised bar.
    rev = perturbed.loc[perturbed["event_time"] == cutoff - pd.Timedelta(hours=2)].copy()
    rev["knowledge_time"] = cutoff + pd.Timedelta(hours=12)
    rev["close"] = rev["close"] * 1.15
    perturbed_rev = pd.concat([perturbed, rev], ignore_index=True)

    pview = PointInTimeView(perturbed_rev, as_of)
    pert = logic.run(pview, logic.DEFAULTS, rates_view=rates_view, with_grid=True, with_waterfall=False)
    for idx_t, (tb, tp) in enumerate(zip(base["trials"], pert["trials"], strict=True)):
        bb = tb["book"].loc[:cutoff, ["turnover", "gross_exposure", "net_exposure"]]
        bp = tp["book"].loc[:cutoff, ["turnover", "gross_exposure", "net_exposure"]]
        pd.testing.assert_frame_equal(bb, bp, check_exact=True, obj=f"rev_signals_trial_{idx_t}")

    # Tutorial mode deliberately leaks future data via full-sample z-score
    tut_base = logic.run(view, {**logic.DEFAULTS, "mode": "tutorial"}, with_grid=False, with_waterfall=False)[
        "book"
    ].loc[:cutoff]
    tut_pert = logic.run(pview, {**logic.DEFAULTS, "mode": "tutorial"}, with_grid=False, with_waterfall=False)[
        "book"
    ].loc[:cutoff]
    assert not np.allclose(tut_base["gross_return"].to_numpy(), tut_pert["gross_return"].to_numpy()), (
        "tutorial mode must reflect deliberate full-sample look-ahead"
    )


def test_evaluate_math_spec_and_tearsheet_csp():
    ohlcv, rates, as_of = _build_5m_panel(n_days=260, seed=2026)
    view = PointInTimeView(ohlcv, as_of)
    res = logic.run(view, logic.DEFAULTS, rates_view=PointInTimeView(rates, as_of), with_grid=True, with_waterfall=True)
    bk = logic._daily_book(res["book"])
    inp = evaluate.Inputs(
        module_id="strat-garch-intraday",
        index=pd.DatetimeIndex(bk.index),
        gross=bk["gross_return"].to_numpy(dtype=float),
        turnover=bk["turnover"].to_numpy(dtype=float),
        periods_per_year=365.0,
        bucket="1d",
        cost_bps=10.0,
        provenance={"data_mode": "simulated", "data_origin": "simulated"},
        trial_summary={"n_trials": 9, "var_sr": 0.002},
        diagnostics=res["diagnostics"],
    )
    doc = evaluate.evaluate(inp)
    ms = doc["math_spec"]
    assert ms["module_id"] == "strat-garch-intraday"
    assert len(ms["sections"]) == 5
    assert len(ms["kpis"]) == 12
    assert len(ms["waterfall"]) == 5
    by_key = {k["key"]: k for k in ms["kpis"]}
    assert by_key["qlike"]["value_sim"] is not None
    assert by_key["dm_t_vs_ewma"]["value_sim"] is not None
    assert by_key["dm_t_vs_rolling"]["value_sim"] is not None
    assert by_key["convergence_rate"]["value_sim"] is not None

    html = report.tearsheet_html(doc)
    assert "<script" not in html.lower()
    assert "<svg" in html.lower()


def test_trial_ledger_path_validation(tmp_path: Path):
    ledger = trials.TrialLedger(tmp_path)
    assert ledger.path("strat-garch-intraday").name == "strat-garch-intraday.jsonl"
    for bad in ("../escape", "a/b", "UPPER", "", "-lead", "bad name"):
        with pytest.raises(ValueError):
            ledger.path(bad)


def test_compare_trials_raw_numpy_scatter_matches_pivot(tmp_path: Path):
    from data_hub.compare import CompareEngine
    from data_hub.store import Store

    store = Store(tmp_path)
    run_id = "r-scatter-test"
    rdir = store.result_dir(run_id)
    rdir.mkdir(parents=True, exist_ok=True)
    ts = pd.date_range("2025-01-01 00:05", periods=288 * 3, freq="5min", tz="UTC")
    rows = []
    for cid, scale in (("cfg_b", 1.2), ("cfg_a", 0.8)):
        for i, t in enumerate(ts):
            if cid == "cfg_b" and i % 17 == 0:
                continue  # sparse gap to verify NaN placement
            rows.append(
                {
                    "ts": t,
                    "config_id": cid,
                    "gross_return": float(np.sin(i * 0.1) * 1e-4 * scale),
                    "turnover": float(0.05 if i % 20 == 0 else 0.0),
                }
            )
    df_in = pd.DataFrame(rows)
    df_in.to_parquet(rdir / "trials.parquet", index=False)

    eng = CompareEngine(store)
    ts_out, starts, labels, cfgs, gross_mat, turn_mat = eng._trials_raw(run_id, "1d")

    # Compare bit-identically with legacy pandas pivot
    df_q = df_in.assign(t=(df_in["ts"] - pd.Timedelta(microseconds=1)).dt.floor("1D"))
    p_gross = df_q.pivot(index="ts", columns="config_id", values="gross_return")
    p_turn = df_q.pivot(index="ts", columns="config_id", values="turnover").reindex_like(p_gross)
    assert cfgs == [str(c) for c in p_gross.columns]
    np.testing.assert_array_equal(gross_mat, p_gross.to_numpy(dtype=float))
    np.testing.assert_array_equal(turn_mat, np.nan_to_num(p_turn.to_numpy(dtype=float)))
    assert len(ts_out) == len(p_gross)
    assert len(starts) == len(labels) == 3
    assert math_spec.build_math_spec("strat-garch-intraday")["calendar"] == 365


def test_compare_fast_slider_matches_duckdb_sql_to_1e12(tmp_path: Path):
    from data_hub.compare import CompareEngine, Params
    from data_hub.store import Store, connect

    store = Store(tmp_path)
    ts = pd.date_range("2025-01-01 00:05", periods=288 * 4, freq="5min", tz="UTC")
    runs = []
    for run_id, mod_id, with_opt in (("r-s3", "strat-s3", True), ("r-s1", "strat-s1", False)):
        rdir = store.result_dir(run_id)
        rdir.mkdir(parents=True, exist_ok=True)
        n = len(ts)
        i = np.arange(n, dtype=float)
        df = pd.DataFrame(
            {
                "ts": ts,
                "module_id": mod_id,
                "gross_return": np.sin(i * 0.07) * 2e-4,
                "turnover": np.where(np.arange(n) % 24 == 0, 0.08, 0.0),
                "gross_exposure": np.where(np.arange(n) % 288 < 200, 0.5, 0.0),
                "net_exposure": np.where(np.arange(n) % 288 < 200, 0.25, 0.0),
            }
        )
        if with_opt:
            df["impact_unit"] = np.where(np.arange(n) % 24 == 0, 1e-6, 0.0)
            df["benchmark_return"] = np.cos(i * 0.05) * 1.5e-4
        df.to_parquet(rdir / "returns.parquet", index=False)
        runs.append({"run_id": run_id, "module_id": mod_id})

        # Also write sparse trials.parquet for r-s3
        if with_opt:
            t_rows = []
            for cid, sc in (("c1", 0.9), ("c2", 1.15)):
                for j, t in enumerate(ts):
                    if cid == "c2" and j % 31 == 0:
                        continue
                    t_rows.append(
                        {
                            "ts": t,
                            "config_id": cid,
                            "gross_return": float(np.sin(j * 0.09) * 2e-4 * sc),
                            "turnover": float(0.06 if j % 48 == 0 else 0.0),
                        }
                    )
            pd.DataFrame(t_rows).to_parquet(rdir / "trials.parquet", index=False)

    eng = CompareEngine(store)
    files = [str(store.result_dir(r["run_id"]) / "returns.parquet") for r in runs]
    for cost, scale, aum, as_of in (
        (0.0, 1.0, 0.0, None),
        (10.0, 1.0, 0.0, None),
        (25.0, 1.5, 1_000_000.0, None),
        (15.0, 0.8, 250_000.0, pd.Timestamp("2025-01-03 12:00:00", tz="UTC")),
    ):
        p = Params(cost_bps=cost, risk_scale=scale, aum=aum, as_of=as_of)
        fast = eng._frame(runs, p, "1d")

        # Reference DuckDB SQL query
        args: dict[str, object] = {"s": scale, "c": cost, "files": files}
        where = ""
        if as_of is not None:
            where = "WHERE ts <= $as_of"
            args["as_of"] = as_of.to_pydatetime()
        net_expr = "1 + $s * (gross_return - $c / 1e4 * turnover)"
        if aum > 0:
            net_expr += " - pow($s, 1.5) * sqrt($aum) * coalesce(impact_unit, 0)"
            args["aum"] = aum
        sql = f"""
            SELECT module_id,
                   time_bucket(INTERVAL '1 day', ts - INTERVAL 1 MICROSECOND) AS t,
                   exp(sum(ln(greatest({net_expr}, 1e-9)))) - 1 AS net,
                   sum(gross_return) AS gross,
                   sum(turnover) AS turnover,
                   avg(gross_exposure) AS exposure,
                   avg(net_exposure) AS net_exposure,
                   sum(coalesce(impact_unit, 0)) AS impact_unit,
                   exp(sum(ln(greatest(1 + coalesce(benchmark_return, 0), 1e-9)))) - 1 AS bench
            FROM read_parquet($files, union_by_name = true)
            {where}
            GROUP BY ALL
            ORDER BY t
        """
        with connect() as con:
            ref_df = con.execute(sql, args).df()
        for col in ("net", "gross", "turnover", "exposure", "net_exposure", "impact_unit", "bench"):
            ref_p = ref_df.pivot(index="t", columns="module_id", values=col)
            if col in ("impact_unit", "bench"):
                # DuckDB coalesces NULLs across union_by_name=true to 0; compare on runs that emit the column
                np.testing.assert_allclose(
                    fast[col]["strat-s3"].to_numpy(), ref_p["strat-s3"].to_numpy(), rtol=0.0, atol=1e-12
                )
            else:
                np.testing.assert_allclose(fast[col].to_numpy(), ref_p.to_numpy(), rtol=0.0, atol=1e-12)

        # Verify sparse-turnover trials_frame matches direct dense calculation
        tf = eng.trials_frame(runs[0], p, "1d")
        assert tf is not None
        ts_a, starts_a, labels_a, cfgs_a, g_a, t_a = eng._trials_raw(runs[0]["run_id"], "1d")
        present = ~np.isnan(g_a)
        if as_of is not None:
            present &= (ts_a <= as_of.tz_convert("UTC").tz_localize(None).to_datetime64())[:, None]
        with np.errstate(invalid="ignore"):
            lg = np.where(present, np.log(np.maximum(1.0 + scale * (g_a - cost / 1e4 * t_a), 1e-9)), 0.0)
        cnt = np.add.reduceat(present.astype(np.int64), starts_a, axis=0)
        ref_net = np.where(cnt > 0, np.expm1(np.add.reduceat(lg, starts_a, axis=0)), np.nan)
        keep = cnt.any(axis=1)
        np.testing.assert_allclose(tf.to_numpy(), ref_net[keep], rtol=0.0, atol=1e-12)
        assert list(tf.columns) == cfgs_a and len(tf) == int(keep.sum()) and len(labels_a) == len(starts_a)
