"""__MODULE_ID__ – container glue (usually unchanged)."""

from __future__ import annotations

from qsp_core import runtime
from qsp_core.bitemporal import PointInTimeView

from . import logic


def on_run(ctx: runtime.StrategyContext) -> dict:
    view = PointInTimeView(ctx.dataset("crypto.spot.ohlcv", revisions="all"), ctx.as_of)
    params = {**logic.DEFAULTS, **ctx.params}
    result = logic.run(view, params, cancelled=ctx.cancelled)
    return ctx.publish(result["book"], result["signals"], params, result["diagnostics"])


if __name__ == "__main__":
    runtime.serve(on_run=on_run)
