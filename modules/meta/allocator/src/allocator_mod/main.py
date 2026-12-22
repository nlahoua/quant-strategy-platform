"""allocator (S4) - container glue around the pure logic in ``logic.py``."""

from __future__ import annotations

import pandas as pd
from qsp_core import runtime
from qsp_core.bitemporal import PointInTimeView

from . import logic


def on_run(ctx: runtime.StrategyContext) -> dict:
    strat_returns = ctx.dataset("strategy.returns", revisions="all")  # barrier 1: server-side as_of
    rates = ctx.dataset("macro.us.rates", revisions="all")  # barrier 1: server-side as_of
    strat_view = PointInTimeView(strat_returns, ctx.as_of)  # barrier 2: per-decision point-in-time
    rates_view = PointInTimeView(rates, ctx.as_of)
    params = {**logic.DEFAULTS, **ctx.params}
    result = logic.run(strat_view, params, rates_view=rates_view, cancelled=ctx.cancelled)
    raw_book = result["book"]
    if raw_book.empty:
        book = raw_book.drop(columns=["ts"]).set_index(pd.DatetimeIndex([], tz="UTC", name="ts"))
    else:
        book = raw_book.set_index("ts")
    signals = result["signals"]
    if signals.empty:
        signals = pd.DataFrame(
            {
                "ts": pd.Series(dtype="datetime64[us, UTC]"),
                "symbol": pd.Series(dtype="string"),
                "weight": pd.Series(dtype="float64"),
            }
        )
    raw_trials = result["trials"]
    grid = result["diagnostics"].get("grid") or {}
    trials_list = []
    if not raw_trials.empty and grid:
        for cid, grp in raw_trials.groupby("config_id", sort=False):
            if cid in grid:
                trials_list.append(
                    {
                        "params": grid[cid],
                        "book": grp.set_index("ts")[["gross_return", "turnover"]],
                    }
                )
    return ctx.publish(book, signals, params, result["diagnostics"], trials=trials_list or None)


if __name__ == "__main__":
    runtime.serve(on_run=on_run)
