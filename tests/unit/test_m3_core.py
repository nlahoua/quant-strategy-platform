"""M3 library: cost models, scorecard metrics, backtest validation, trial ledger, evaluation and tearsheet.

Each estimator is checked against a case whose answer is known: an analytic value, a planted signal, a planted
spread, or a deliberately broken input.
"""

import itertools
import json
import math

import numpy as np
import pandas as pd
import pytest
from qsp_core import costs, evaluate, metrics, report, stats, validation
from qsp_core.trials import GENESIS, LedgerCorrupted, TrialLedger, config_id

P = 365.0


def days(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2025-01-01", periods=n, freq="D")


# ---- costs -------------------------------------------------------------------------------------------


def test_square_root_impact_scales_with_capital():
    unit = np.array([1e-6, 2e-6, 0.0])
    assert costs.impact_cost(unit, 1e8).tolist() == pytest.approx([1e-2, 2e-2, 0.0])
    # leverage multiplies the trades, so impact grows with s^1.5
    assert costs.impact_cost(unit, 1e8, 2.0)[0] == pytest.approx(1e-2 * 2**1.5)
    with pytest.raises(ValueError):
        costs.impact_cost(unit, -1.0)
    gross, turnover = np.full(3, 0.01), np.full(3, 0.5)
    nets = [costs.net_returns(gross, turnover, 10, impact_unit=unit, aum=a).sum() for a in (0, 1e6, 1e8, 1e10)]
    assert nets == sorted(nets, reverse=True)
    assert costs.net_returns(gross, turnover, 10).tolist() == pytest.approx([0.0095] * 3)


def test_trailing_estimates_never_see_the_current_bar():
    idx = days(60)
    rng = np.random.default_rng(1)
    close = pd.DataFrame({"A": 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 60)))}, idx)
    vol = pd.DataFrame({"A": rng.uniform(1, 2, 60)}, idx)
    bumped_c, bumped_v = close.copy(), vol.copy()
    bumped_c.iloc[-1] *= 3.0
    bumped_v.iloc[-1] *= 100.0
    a = costs.trailing_daily_vol(close, 1, 10), costs.trailing_adv(close, vol, 1, 10)
    b = costs.trailing_daily_vol(bumped_c, 1, 10), costs.trailing_adv(bumped_c, bumped_v, 1, 10)
    for x, y in zip(a, b, strict=True):
        pd.testing.assert_frame_equal(x, y)
    assert costs.funding_carry(pd.DataFrame({"A": [0.001]}))["A"].iloc[0] == -0.001


def test_abdi_ranaldo_recovers_a_planted_spread():
    """Trades bounce between bid and ask around a random-walk mid; the CHL estimator finds the spread."""
    rng = np.random.default_rng(5)
    spread, n_days, ticks = 0.004, 1000, 390  # daily volatility 0.3 %: the spread is visible in the range
    mid = np.exp(np.cumsum(rng.normal(0, 0.00015, n_days * ticks)))
    side = rng.choice([-1.0, 1.0], n_days * ticks)
    px = (mid * (1 + side * spread / 2)).reshape(n_days, ticks)
    idx = days(n_days)
    hi, lo, cl = (pd.DataFrame({"A": f(px)}, idx) for f in (lambda x: x.max(1), lambda x: x.min(1), lambda x: x[:, -1]))
    est = costs.rolling_spread(hi, lo, cl, window=n_days, floor=0.0)["A"].dropna()
    assert est.iloc[-1] == pytest.approx(spread, rel=0.15)
    raw = costs.abdi_ranaldo_spread(hi["A"], lo["A"], cl["A"]).dropna()
    assert (raw >= 0).all()


# ---- metrics -----------------------------------------------------------------------------------------


def test_risk_metrics_on_known_values():
    r = np.array([-0.05, -0.02, 0.0, 0.01, 0.03, 0.04, 0.02, -0.01, 0.05, 0.06])
    assert metrics.var_historical(r, 0.9) == pytest.approx(np.quantile(r, 0.1))
    assert metrics.cvar_historical(r, 0.9) <= metrics.var_historical(r, 0.9)
    assert metrics.downside_deviation(np.abs(r) + 0.01, P) == 0.0
    sym = np.concatenate([np.linspace(-1, 1, 101), -np.linspace(-1, 1, 101)])
    assert metrics.tail_ratio(sym) == pytest.approx(1.0)
    assert math.isnan(metrics.tail_ratio(np.zeros(5)))
    assert math.isnan(metrics.var_historical(np.array([])))
    assert math.isnan(metrics.var_parametric(np.array([0.1])))
    assert metrics.ulcer_index(np.full(10, 0.01)) == 0.0


def test_newey_west_regression_recovers_coefficients():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(2000, 2))
    y = 0.5 + 2.0 * x[:, 0] - 1.0 * x[:, 1] + rng.normal(0, 0.1, 2000)
    reg = metrics.ols_newey_west(y, x)
    assert reg.coef == pytest.approx([0.5, 2.0, -1.0], abs=0.01)
    assert reg.r2 > 0.99 and reg.lags == metrics.newey_west_lags(2000)
    assert all(abs(t) > 50 for t in reg.t)
    d = metrics.factor_regression(y, x, ["mkt", "smb"], 12.0)
    assert set(d["coef"]) == {"alpha", "mkt", "smb"} and d["alpha_ann"] == pytest.approx(6.0, abs=0.2)
    short = metrics.ols_newey_west(np.ones(2), np.ones(2))
    assert math.isnan(short.coef[0])


def test_relative_metrics_of_a_levered_benchmark():
    rng = np.random.default_rng(3)
    b = rng.normal(0.0005, 0.01, 500)
    r = 2.0 * b
    rel = metrics.relative(r, b, P)
    assert rel["beta"] == pytest.approx(2.0) and rel["correlation"] == pytest.approx(1.0)
    assert rel["up_capture"] == pytest.approx(2.0) and rel["down_capture"] == pytest.approx(2.0)
    assert rel["alpha_ann"] == pytest.approx(0.0, abs=1e-12)
    assert metrics.relative(r[:2], b[:2], P) == {}


def test_sharpe_uncertainty():
    rng = np.random.default_rng(4)
    iid = rng.normal(0.001, 0.01, 1000)
    sr = stats.sharpe_per_period(iid)
    se = metrics.sharpe_se_lo(iid, P, lags=0)
    assert se == pytest.approx(math.sqrt(P) * math.sqrt((1 + sr * sr / 2) / 1000))
    # positive autocorrelation: the annualised Sharpe is overstated by sqrt(q), the Lo factor is smaller
    ar = np.zeros(1000)
    for i in range(1, 1000):
        ar[i] = 0.5 * ar[i - 1] + iid[i]
    assert metrics.sharpe_se_lo(ar, P, lags=5) < metrics.sharpe_se_lo(ar, P, lags=0)
    assert metrics.sharpe_t_stat(iid) == pytest.approx(sr * math.sqrt(1000))
    ci = metrics.bootstrap_sharpe_ci(iid, P, n_boot=300, seed=1)
    assert ci["lo"] < stats.sharpe(iid, P) < ci["hi"]
    assert ci == metrics.bootstrap_sharpe_ci(iid, P, n_boot=300, seed=1)  # seeded
    assert metrics.bootstrap_sharpe_ci(iid[:5], P)["n_boot"] == 0
    assert math.isnan(metrics.sharpe_se_lo(iid[:3], P))
    idx = metrics.stationary_bootstrap_indices(50, 5.0, np.random.default_rng(0))
    assert idx.min() >= 0 and idx.max() < 50


def test_implementability_and_capacity():
    n = 365
    gross, turnover = np.full(n, 0.001), np.full(n, 0.2)
    imp = metrics.implementability(gross, turnover, np.ones(n), np.full(n, 0.5), P, 10.0)
    assert imp["ann_turnover"] == pytest.approx(73.0)
    assert imp["holding_period_bars"] == pytest.approx(10.0)
    assert imp["breakeven_cost_bps"] == pytest.approx(50.0) and imp["breakeven_ratio"] == pytest.approx(5.0)
    assert imp["cost_drag_ann"] == pytest.approx(0.073)
    rng = np.random.default_rng(6)
    g = rng.normal(0.002, 0.01, n)
    cap = metrics.capacity_curve(g, turnover, np.full(n, 1e-7), P, 10.0)
    sharpes = [p["sharpe"] for p in cap["points"]]
    assert sharpes == sorted(sharpes, reverse=True)
    assert cap["capacity_half_sharpe"] is not None and cap["capacity_half_sharpe"] > 1e4
    assert metrics.capacity_curve(-np.abs(g), turnover, np.full(n, 1e-7), P, 10.0)["capacity_half_sharpe"] is None
    tiny = metrics.capacity_curve(g, turnover, np.full(n, 1e-2), P, 10.0)
    assert tiny["below_grid"] and report.capacity_text(tiny).startswith("≤ $10")
    assert report.capacity_text(cap) == report.fmt(cap["capacity_half_sharpe"], "money")
    assert report.capacity_text({}) == "–"
    assert report.capacity_text({"capacity_half_sharpe": None, "sharpe_no_impact": 1.0}) == "beyond the grid"
    assert report.capacity_text({"capacity_half_sharpe": None, "sharpe_no_impact": -1.0}) == "no edge to halve"


def test_verdict_rules():
    assert metrics.light("pbo", 0.1) == "green" and metrics.light("pbo", 0.6) == "red"
    assert metrics.light("dsr", 0.7) == "yellow" and metrics.light("dsr", None) == "grey"
    assert metrics.light("dsr", float("nan")) == "grey"
    green = {"psr": 0.99, "dsr": 0.97, "oos_is_sharpe": 0.8, "breakeven_ratio": 5, "pbo": 0.05, "mdd_vs_benchmark": 0.5}
    assert metrics.verdict(green)["decision"] == "fund"
    assert metrics.verdict({**green, "dsr": 0.7})["decision"] == "watch"
    assert metrics.verdict({**green, "pbo": 0.9})["decision"] == "reject"
    assert metrics.verdict({})["decision"] == "insufficient_data"
    assert metrics.verdict({"dsr": 0.99, "pbo": None})["criteria"]["pbo"] == "grey"


# ---- validation --------------------------------------------------------------------------------------


def test_walk_forward_windows_and_purged_kfold():
    w = validation.walk_forward_windows(100, 40, 10, purge=2)
    assert len(w) == 5 and w[0] == validation.Window(0, 40, 42, 52)
    assert all(b.oos_start == a.oos_end for a, b in itertools.pairwise(w))  # contiguous OOS path
    anchored = validation.walk_forward_windows(100, 40, 10, anchored=True)
    assert all(x.is_start == 0 for x in anchored)
    with pytest.raises(ValueError):
        validation.walk_forward_windows(100, 0, 10)
    assert validation.default_windows(730, P)[0].is_end - validation.default_windows(730, P)[0].is_start == 365
    short = validation.default_windows(120, P)
    assert short and short[0].oos_end <= 120
    folds = list(validation.purged_kfold(100, 5, purge=3, embargo=2))
    assert np.concatenate([t for _, t in folds]).tolist() == list(range(100))
    train, test = folds[2]
    assert not set(range(test[0] - 3, test[-1] + 3)) & set(train.tolist())
    with pytest.raises(ValueError):
        list(validation.purged_kfold(10, 1))


def grid(seed: int, signal: float, n: int = 800, k: int = 10) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    m = pd.DataFrame(rng.normal(0, 0.01, (n, k)), index=days(n), columns=[f"c{i}" for i in range(k)])
    m["c3"] += signal
    return m


def test_pbo_separates_noise_from_a_real_edge():
    noise = [validation.cscv_pbo(grid(s, 0.0), 16, P)["pbo"] for s in range(6)]
    assert 0.25 < float(np.mean(noise)) < 0.75  # the in-sample winner of pure noise is a coin flip out-of-sample
    edge = validation.cscv_pbo(grid(1, 0.002), 16, P)
    assert edge["pbo"] < 0.05 and edge["n_combinations"] == 12870
    assert edge["prob_oos_loss"] < 0.05
    assert sum(edge["logit_hist"]["counts"]) == 12870
    assert math.isnan(validation.cscv_pbo(grid(1, 0.0, n=20), 16, P)["pbo"])
    with pytest.raises(ValueError):
        validation.cscv_pbo(grid(1, 0.0), 7, P)


def test_walk_forward_selection():
    edge = validation.walk_forward(grid(2, 0.002), validation.default_windows(800, P), P)
    assert edge["oos_is_sharpe"] > 0.5
    assert sum(w["chosen"] == "c3" for w in edge["windows"]) >= len(edge["windows"]) - 1
    assert len(edge["oos_path"]) == sum(w["oos_end"] - w["oos_start"] for w in edge["windows"])
    # pure noise: the in-sample winner keeps nothing out-of-sample on average (single seeds scatter widely)
    ratios = [
        validation.walk_forward(grid(s, 0.0), validation.default_windows(800, P), P)["oos_is_sharpe"] for s in range(12)
    ]
    assert float(np.nanmean(ratios)) < 0.3
    assert math.isnan(validation.walk_forward(grid(2, 0.0), [], P)["oos_is_sharpe"])


# ---- trial ledger ------------------------------------------------------------------------------------


def test_trial_ledger_counts_configurations_and_detects_tampering(tmp_path):
    ledger = TrialLedger(tmp_path)
    ctx = {"run_id": "r1", "snapshot_hash": "s", "data_mode": "simulated"}
    cfgs = [{"k": k} for k in range(4)]
    ledger.record("m", [{"params": c, "sharpe": 0.01 * i, "n_obs": 100} for i, c in enumerate(cfgs)], ctx)
    ledger.record("m", [{"params": cfgs[0], "sharpe": 0.0}], {**ctx, "run_id": "r2"})  # re-run: N unchanged
    s = ledger.summary("m", declared=2)
    assert s["n_trials"] == 4 and s["distinct_configs"] == 4 and s["evaluations"] == 5
    assert s["var_sr"] == pytest.approx(np.var([0.0, 0.01, 0.02, 0.03], ddof=1))
    assert ledger.summary("m", declared=12)["n_trials"] == 12  # the declaration is a floor
    assert ledger.summary("m", origin="online")["var_sr"] is None
    assert ledger.summary("unknown")["head"] == GENESIS
    assert ledger.verify("m") == 5
    assert config_id({"a": 1, "b": 2}) == config_id({"b": 2, "a": 1})
    lines = ledger.path("m").read_text().splitlines()
    forged = json.loads(lines[1])
    forged["sharpe"] = 9.9
    lines[1] = json.dumps(forged, sort_keys=True)
    ledger.path("m").write_text("\n".join(lines) + "\n")
    with pytest.raises(LedgerCorrupted, match="line 1"):
        ledger.verify("m")
    ledger.path("m").write_text("\n".join(lines[:1] + lines[2:]) + "\n")  # a deleted line breaks the chain
    with pytest.raises(LedgerCorrupted):
        ledger.verify("m")


# ---- evaluation and tearsheet ------------------------------------------------------------------------


def inputs(signal: float = 0.002, **kw) -> evaluate.Inputs:
    m = grid(7, signal)
    n = len(m)
    rng = np.random.default_rng(8)
    base = dict(
        module_id="demo",
        index=pd.DatetimeIndex(m.index),
        gross=m["c3"].to_numpy(),
        turnover=np.full(n, 0.2),
        periods_per_year=P,
        bucket="1d",
        cost_bps=10.0,
        label='Demo <script>alert("x")</script>',
        gross_exposure=np.ones(n),
        net_exposure=np.full(n, 0.2),
        impact_unit=np.full(n, 1e-7),
        benchmark=rng.normal(0.0004, 0.015, n),
        trials_gross=m,
        trials_turnover=m * 0 + 0.2,
        trial_summary={"n_trials": 10, "var_sr": 0.001, "head": "abc"},
        provenance={"run_id": "r1", "data_mode": "simulated", "data_origin": "simulated"},
        bootstrap=200,
    )
    base.update(kw)
    return evaluate.Inputs(**base)


def test_evaluation_document_is_complete_and_json_safe():
    doc = evaluate.evaluate(inputs())
    json.dumps(doc, allow_nan=False)
    assert doc["verdict"]["decision"] == "fund" and doc["pbo"]["pbo"] < 0.1
    assert doc["walk_forward"]["oos_is_sharpe"] > 0.5 and "oos_path" not in doc["walk_forward"]
    assert [s["name"] for s in doc["cost_scenarios"]] == ["frictionless", "base", "stress 2×"]
    assert doc["kpis"]["robustness"]["n_trials"] == 10
    assert doc["capacity"]["capacity_half_sharpe"] is not None
    flat = evaluate.evaluate(inputs(0.0, trials_gross=None, impact_unit=None, benchmark=None))
    assert flat["pbo"] == {} and flat["capacity"] == {} and flat["criteria_values"]["mdd_vs_benchmark"] is None
    assert evaluate.pbo_splits(1000) == 16 and evaluate.pbo_splits(40) == 4 and evaluate.pbo_splits(5) == 2
    assert evaluate.clean({"a": np.int64(3), "b": [np.float64("nan")], "c": np.array([1.0])}) == {
        "a": 3,
        "b": [None],
        "c": [1.0],
    }


def test_precomputed_nets_take_precedence():
    inp = inputs()
    net = np.full(len(inp.index), 0.001)
    doc = evaluate.evaluate(inputs(net=net, trials_net=inp.trials_gross, scenarios=[("base", 10.0, net)]))
    assert doc["series"]["net"][0] == pytest.approx(0.001)
    assert [s["name"] for s in doc["cost_scenarios"]] == ["base"]
    one = evaluate.evaluate(inputs(trials_net=inp.trials_gross[["c3"]]))
    assert one["pbo"] == {}


def test_tearsheet_is_self_contained_and_escaped():
    doc = evaluate.evaluate(inputs())
    page = report.tearsheet_html(doc)
    assert page.startswith("<!DOCTYPE html>")
    assert "<script" not in page and "&lt;script&gt;" in page
    assert "http://" not in page.replace("http://www.w3.org/2000/svg", "") and "https://" not in page
    for section in (
        "Investment-committee criteria",
        "Walk-forward",
        "Overfitting and capacity",
        "Monthly returns",
        "Provenance",
        "Relative to the benchmark",
    ):
        assert section in page
    manifest = report.run_manifest(doc)
    assert manifest["trials"]["head"] == "abc" and manifest["qsp_core"]
    sparse = evaluate.evaluate(inputs(0.0, trials_gross=None, impact_unit=None, benchmark=None))
    assert "Walk-forward" not in report.tearsheet_html(sparse)


def test_format_helpers():
    assert report.fmt(None) == "–" and report.fmt(float("nan")) == "–" and report.fmt(float("inf")) == "∞"
    assert report.fmt(-0.1234, "pct", 1) == "−12.3 %" and report.fmt(12345, "int") == "12 345"
    assert report.fmt(2.5e9, "money") == "$2.5 bn" and report.fmt(150e6, "money") == "$150 m"
    assert report.fmt(12, "money") == "$12" and report.fmt("<b>") == "&lt;b&gt;" and report.fmt(object) != ""
    assert report.fmt(float("-inf")) == "−∞"
    assert report._nice_ticks(0, 1) == pytest.approx([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    assert report.bar_pairs([], [], []) == "" and report.histogram([], [], "x") == ""
    assert report.capacity_chart([{"aum": 1e6, "sharpe": 1.0}], "x", "#000") == ""
    assert report.monthly_table(pd.DatetimeIndex([]), np.array([])) == ""
