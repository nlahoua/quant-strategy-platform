"""strat-trend-carry – container glue around the pure logic in ``logic.py``."""

from __future__ import annotations

from qsp_core import runtime
from qsp_core.bitemporal import PointInTimeView

from . import logic


def on_run(ctx: runtime.StrategyContext) -> dict:
    prices = PointInTimeView(ctx.dataset("crypto.spot.ohlcv", revisions="all"), ctx.as_of)
    funding = PointInTimeView(ctx.dataset("crypto.perp.funding", revisions="all"), ctx.as_of)
    params = {**logic.DEFAULTS, **ctx.params}
    result = logic.run(prices, funding, params, cancelled=ctx.cancelled)
    return ctx.publish(result["book"], result["signals"], params, result["diagnostics"], trials=result["trials"])


if __name__ == "__main__":
    runtime.serve(on_run=on_run)
