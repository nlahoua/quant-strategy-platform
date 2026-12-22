"""strat-residual-momentum container glue around ``logic.py``."""

from __future__ import annotations

import pandas as pd
from qsp_core import runtime
from qsp_core.bitemporal import PointInTimeView

from . import logic


def _safe_dataset(ctx: runtime.StrategyContext, cap: str) -> pd.DataFrame | None:
    try:
        df = ctx.dataset(cap, revisions="all")
        return df if not df.empty else None
    except Exception:
        return None


def on_run(ctx: runtime.StrategyContext) -> dict:
    bars = ctx.dataset("equities.us.ohlcv", revisions="all")
    view = PointInTimeView(bars, ctx.as_of)
    univ_df = _safe_dataset(ctx, "equities.us.universe")
    factors_df = _safe_dataset(ctx, "equities.us.factors")
    rates_df = _safe_dataset(ctx, "macro.us.rates")
    params = {**logic.DEFAULTS, **ctx.params}
    res = logic.run(view, params, univ_df=univ_df, factors_df=factors_df, rates_df=rates_df, cancelled=ctx.cancelled)
    raw_book = res["book"]
    if raw_book.empty:
        book = raw_book.drop(columns=["ts"]).set_index(pd.DatetimeIndex([], tz="UTC", name="ts"))
    else:
        book = raw_book.set_index("ts")
    signals = res["signals"]
    raw_trials = res["trials"]
    grid = res["diagnostics"].get("grid") or {}
    trials_list = []
    if not raw_trials.empty and grid:
        for cid, grp in raw_trials.groupby("config_id", sort=False):
            if cid in grid:
                trials_list.append({"params": grid[cid], "book": grp.set_index("ts")[["gross_return", "turnover"]]})
    return ctx.publish(book, signals, params, res["diagnostics"], trials=trials_list or None)


if __name__ == "__main__":
    runtime.serve(on_run=on_run)
