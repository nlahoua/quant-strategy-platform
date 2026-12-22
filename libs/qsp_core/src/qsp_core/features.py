"""Technical features on wide panels (index = bar time, one column per symbol).

All functions are causal: the value at ``t`` uses bars up to and including ``t`` only, and missing bars (a symbol
that is not listed yet or was delisted) stay missing. Smoothing follows Wilder where the indicator defines it
(RSI, ATR: exponential with ``alpha = 1 / n``), started after ``n`` observations.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def wilder(x: pd.DataFrame, n: int) -> pd.DataFrame:
    """Wilder's moving average (RMA): an EMA with ``alpha = 1 / n``, defined after ``n`` observations."""
    return x.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def garman_klass(open_: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    """Garman-Klass (1980) variance estimate of one bar from its open, high, low and close."""
    hl = np.log(high) - np.log(low)
    co = np.log(close) - np.log(open_)
    return 0.5 * hl**2 - (2.0 * math.log(2.0) - 1.0) * co**2


def rsi(close: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    """Relative strength index (Wilder), 0–100."""
    d = close.diff()
    up = wilder(d.clip(lower=0.0), n)
    down = wilder((-d).clip(lower=0.0), n)
    return 100.0 - 100.0 / (1.0 + up / down)


def bollinger(x: pd.DataFrame, n: int = 20, k: float = 2.0) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Lower band, middle band (simple moving average) and upper band at ``k`` population standard deviations."""
    mid = x.rolling(n, min_periods=n).mean()
    sd = x.rolling(n, min_periods=n).std(ddof=0)
    return mid - k * sd, mid, mid + k * sd


def atr(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    """Average true range (Wilder)."""
    prev = close.shift(1)
    tr = np.maximum(high - low, np.maximum((high - prev).abs(), (low - prev).abs()))
    tr = tr.where(close.notna())
    return wilder(tr, n)


def macd(close: pd.DataFrame, fast: int = 12, slow: int = 26) -> pd.DataFrame:
    """MACD line: EMA(fast) − EMA(slow) of the close."""
    ema = lambda span: close.ewm(span=span, adjust=False, min_periods=slow).mean()  # noqa: E731
    return ema(fast) - ema(slow)
