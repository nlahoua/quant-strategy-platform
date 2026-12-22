"""Transaction-cost models.

A backtest return is decomposed so that every cost model stays a cheap query-time parameter:

    net_t = s * gross_t  -  s * c_lin * turnover_t  -  s^1.5 * sqrt(AUM) * impact_unit_t

* ``gross_t`` already contains carry (funding) cash flows, see :func:`funding_carry`.
* ``c_lin`` is the linear cost per unit of turnover: fees plus half-spread. It is the workbench's cost slider.
* ``impact_unit_t`` is the square-root market impact of the bar's trades per sqrt(dollar) of capital. Market
  impact grows with the traded dollar amount, so it is the only part that depends on assets under management.
  Publishing it per bar lets the compare-engine price any AUM without re-running the strategy, and turns
  "capacity" into a curve rather than a guess.
* ``s`` is the risk scale (leverage multiplier). Trades scale with it, so impact scales with ``s^1.5``.

Square-root law (Almgren, Thum, Hauptmann & Li 2005; Tóth et al. 2011): trading a dollar amount ``Q`` of an asset
with daily volatility ``sigma`` and average daily dollar volume ``ADV`` costs a fraction
``Y * sigma * sqrt(Q / ADV)`` of ``Q``, with ``Y`` of order one. For a portfolio with capital ``A`` and a weight
change ``dw`` the trade is ``Q = |dw| * A``, so the cost as a fraction of capital is
``Y * sigma * |dw|^1.5 * sqrt(A / ADV)``.

Every input of an estimate at bar ``t`` is lagged: volatility, volume and spread estimates use bars up to
``t-1`` only, so a cost model can never leak information into a backtest.

Spread estimator: Abdi & Ranaldo (2017), "A Simple Estimation of Bid-Ask Spreads from Daily Close, High, and Low
Prices", Review of Financial Studies 30(12).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

DEFAULT_IMPACT_Y = 1.0


@dataclass(frozen=True)
class SquareRootImpact:
    """Square-root impact with trailing (lagged) volatility and dollar-volume estimates.

    ``sigma`` and ``adv`` are per-bar frames aligned with the weights: daily volatility (fraction) and average
    daily dollar volume of each asset, as known *before* the bar. Use :func:`trailing_daily_vol` and
    :func:`trailing_adv` to build them causally.
    """

    sigma: pd.DataFrame
    adv: pd.DataFrame
    y: float = DEFAULT_IMPACT_Y

    def unit(self, trades: pd.DataFrame) -> pd.Series:
        """Impact per sqrt(dollar) of capital for each bar: sum_i Y * sigma_i * |dw_i|^1.5 / sqrt(ADV_i)."""
        # the latest estimate carries over data gaps; it was known before the gap, so this stays causal
        sigma = self.sigma.ffill().reindex(index=trades.index, columns=trades.columns)
        adv = self.adv.ffill().reindex(index=trades.index, columns=trades.columns)
        # unknown liquidity is never free: an asset without an ADV estimate cannot be traded at zero impact
        missing = trades.abs().gt(0) & (adv.isna() | sigma.isna() | adv.le(0))
        if bool(missing.to_numpy().any()):
            first = missing.stack()
            first = first[first].index[0]
            raise ValueError(f"no volatility / volume estimate for a trade at {first[0]} in {first[1]}")
        per_asset = self.y * sigma.fillna(0.0) * trades.abs().pow(1.5) / np.sqrt(adv.where(adv > 0, np.inf))
        return per_asset.sum(axis=1).astype(float)


def impact_cost(impact_unit: np.ndarray | pd.Series, aum: float, risk_scale: float = 1.0) -> np.ndarray:
    """Impact cost per bar (fraction of capital) at ``aum`` dollars and a leverage multiplier ``risk_scale``."""
    if aum < 0:
        raise ValueError("aum must be >= 0")
    return np.asarray(impact_unit, float) * np.sqrt(aum) * risk_scale**1.5


def net_returns(
    gross: np.ndarray,
    turnover: np.ndarray,
    cost_bps: float,
    risk_scale: float = 1.0,
    impact_unit: np.ndarray | None = None,
    aum: float = 0.0,
) -> np.ndarray:
    """Net return per bar under linear costs (``cost_bps`` per unit of turnover) plus square-root impact."""
    net = risk_scale * (np.asarray(gross, float) - cost_bps / 1e4 * np.asarray(turnover, float))
    if impact_unit is not None and aum > 0:
        net = net - impact_cost(impact_unit, aum, risk_scale)
    return net


def trailing_daily_vol(close: pd.DataFrame, bars_per_day: float, window_days: int = 20) -> pd.DataFrame:
    """Daily volatility of each asset estimated from bar returns up to the previous bar (no look-ahead)."""
    window = max(round(window_days * bars_per_day), 2)
    r = np.log(close).diff()
    vol = r.rolling(window, min_periods=max(window // 4, 2)).std() * np.sqrt(bars_per_day)
    return vol.shift(1)


def trailing_adv(close: pd.DataFrame, volume: pd.DataFrame, bars_per_day: float, window_days: int = 20) -> pd.DataFrame:
    """Average daily dollar volume from bars up to the previous bar (no look-ahead)."""
    window = max(round(window_days * bars_per_day), 1)
    dollar = (close * volume).rolling(window, min_periods=max(window // 4, 1)).mean() * bars_per_day
    return dollar.shift(1)


def funding_carry(funding_rate: pd.DataFrame) -> pd.DataFrame:
    """Cash flow per unit of position from perpetual funding: longs pay the rate, shorts receive it.

    Pass the result as ``carry`` to :func:`qsp_core.engine.run_backtest`; it then enters the gross return of the
    bar in which it is settled, on the position held during that bar.
    """
    return -funding_rate


def abdi_ranaldo_s2(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """Two-day squared-spread estimates ``4 (c_t - eta_t)(c_t - eta_{t+1})`` (Abdi & Ranaldo 2017, eq. 11).

    ``eta`` is the mid-range ``(log h + log l) / 2`` and ``c`` the log close. A single estimate can be negative;
    only an average over many periods is a spread estimate. The value labelled ``t`` uses the range of ``t+1``.
    """
    c = np.log(close)
    eta = (np.log(high) + np.log(low)) / 2.0
    return 4.0 * (c - eta) * (c - eta.shift(-1))


def abdi_ranaldo_spread(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """Per-period spread with negative two-day estimates set to zero (the paper's "two-day corrected" variant).
    Noisy and biased when volatility is large relative to the spread; :func:`rolling_spread` averages first."""
    return np.sqrt(abdi_ranaldo_s2(high, low, close).clip(lower=0.0))


def rolling_spread(
    high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, window: int = 21, floor: float = 0.0
) -> pd.DataFrame:
    """Causal rolling spread per asset: sqrt of the mean two-day squared estimate known before each period
    (negative means set to zero), the paper's averaged variant, which avoids the clipping bias."""
    out = {}
    for col in close.columns:
        s2 = abdi_ranaldo_s2(high[col], low[col], close[col])
        # the estimate labelled t needs period t+1; known at the end of t+1, usable from t+2
        mean = s2.shift(2).rolling(window, min_periods=max(window // 3, 2)).mean()
        out[col] = np.sqrt(mean.clip(lower=0.0)).clip(lower=floor)
    return pd.DataFrame(out, index=close.index)
