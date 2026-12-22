"""Unit & empirical future-perturbation tests for strat-dsp-supersmoother (M09 offspring)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from qsp_core.bitemporal import PointInTimeView

_LOGIC_PATH = (
    Path(__file__).resolve().parents[2]
    / "modules"
    / "strategies"
    / "strat-dsp-supersmoother"
    / "src"
    / "dsp_supersmoother"
    / "logic.py"
)
_SPEC = importlib.util.spec_from_file_location("dsp_supersmoother_logic", _LOGIC_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)


def _synthetic_crypto(seed: int = 42, n_days: int = 180) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-01", periods=n_days, freq="1D", tz="UTC")
    px_rows = []
    fn_rows = []
    for sym, drift in [("BTCUSDT", 0.0012), ("ETHUSDT", 0.0008)]:
        rets = drift + rng.normal(0.0, 0.025, size=n_days)
        close = 100.0 * np.cumprod(1.0 + rets)
        vol = rng.uniform(5e5, 2e6, size=n_days)
        fund = rng.normal(0.0002, 0.0005, size=n_days)
        for ts, c, v, f in zip(idx, close, vol, fund, strict=True):
            px_rows.append(
                {
                    "symbol": sym,
                    "event_time": ts,
                    "knowledge_time": ts,
                    "open": float(c * 0.998),
                    "high": float(c * 1.01),
                    "low": float(c * 0.99),
                    "close": float(c),
                    "volume": float(v),
                }
            )
            fn_rows.append(
                {
                    "symbol": sym,
                    "event_time": ts,
                    "knowledge_time": ts,
                    "funding_rate": float(f),
                }
            )
    return pd.DataFrame(px_rows), pd.DataFrame(fn_rows)


def test_supersmoother_schema_cap_and_diagnostics():
    px_df, fn_df = _synthetic_crypto()
    as_of = pd.Timestamp("2025-06-29T23:59:59Z")
    res = _MOD.run(PointInTimeView(px_df, as_of), PointInTimeView(fn_df, as_of))
    book = res["book"]
    sigs = res["signals"]
    diag = res["diagnostics"]

    assert not book.empty
    assert {"gross_return", "turnover", "gross_exposure"}.issubset(book.columns)
    assert len(res["trials"]) == 4
    if not sigs.empty:
        assert float(sigs["weight"].abs().max()) <= 0.25 + 1e-12
    assert diag["phase_lag_gain_days"] > 0.0
    assert "carry_pnl_share" in diag
    assert "band_turnover_saved_pct" in diag


def test_supersmoother_perturbation_invariance_all_grid_configs():
    px_df, fn_df = _synthetic_crypto(seed=7, n_days=180)
    cut_ts = pd.Timestamp("2025-05-15T00:00:00Z")
    as_of = pd.Timestamp("2025-06-29T23:59:59Z")

    px_pert = px_df.copy()
    mask_px = px_pert["event_time"] > cut_ts
    px_pert.loc[mask_px, "close"] = px_pert.loc[mask_px, "close"] * 1.65
    px_pert.loc[mask_px, "volume"] = px_pert.loc[mask_px, "volume"] * 2.1

    fn_pert = fn_df.copy()
    mask_fn = fn_pert["event_time"] > cut_ts
    fn_pert.loc[mask_fn, "funding_rate"] = fn_pert.loc[mask_fn, "funding_rate"] + 0.008

    for cfg in _MOD.grid(_MOD.DEFAULTS):
        r0 = _MOD.run(PointInTimeView(px_df, as_of), PointInTimeView(fn_df, as_of), cfg, with_grid=False)
        r1 = _MOD.run(PointInTimeView(px_pert, as_of), PointInTimeView(fn_pert, as_of), cfg, with_grid=False)
        b0 = r0["book"].loc[:cut_ts]
        b1 = r1["book"].loc[:cut_ts]
        diff = float((b0["gross_return"] - b1["gross_return"]).abs().max())
        assert diff <= 1e-12, f"Future perturbation leaked for {cfg}: max_diff={diff}"
        tdiff = float((b0["turnover"] - b1["turnover"]).abs().max())
        assert tdiff <= 1e-12, f"Turnover perturbation leaked for {cfg}: max_diff={tdiff}"
