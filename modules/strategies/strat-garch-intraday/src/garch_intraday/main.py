"""strat-garch-intraday - container glue around the pure logic in ``logic.py``."""

from __future__ import annotations

from qsp_core import runtime
from qsp_core.bitemporal import PointInTimeView

from . import logic


def on_run(ctx: runtime.StrategyContext) -> dict:
    ohlcv = ctx.dataset("crypto.spot.ohlcv", revisions="all")  # barrier 1: server-side as_of
    rates = ctx.dataset("macro.us.rates", revisions="all")  # barrier 1: server-side as_of
    view = PointInTimeView(ohlcv, ctx.as_of)  # barrier 2: per-decision point-in-time
    rates_view = PointInTimeView(rates, ctx.as_of)
    params = {**logic.DEFAULTS, **ctx.params}
    result = logic.run(view, params, rates_view=rates_view, cancelled=ctx.cancelled)
    return ctx.publish(result["book"], result["signals"], params, result["diagnostics"], trials=result["trials"])


if __name__ == "__main__":
    runtime.serve(on_run=on_run)
