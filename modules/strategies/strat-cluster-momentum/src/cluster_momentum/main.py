"""strat-cluster-momentum – container glue around the pure logic in ``logic.py``."""

from __future__ import annotations

import os

from qsp_core import runtime
from qsp_core.bitemporal import PointInTimeView

from . import logic


def on_run(ctx: runtime.StrategyContext) -> dict:
    def view(capability: str, keys: tuple[str, ...] = ("symbol",)) -> PointInTimeView:
        return PointInTimeView(ctx.dataset(capability, revisions="all"), ctx.as_of, keys)

    result = logic.run(
        view("equities.us.ohlcv"),
        view("equities.us.universe", ("index_id", "symbol")),
        view("equities.us.factors"),
        view("macro.us.rates"),
        {**logic.DEFAULTS, **ctx.params},
        cancelled=ctx.cancelled,
    )
    return ctx.publish(
        result["book"], result["signals"], result["params"], result["diagnostics"], trials=result["trials"]
    )


def build_manifest(manifest_path: str | None = None) -> runtime.ModuleManifest:
    manifest = runtime.load_manifest(manifest_path)
    enabled = os.environ.get("QSP_ONLINE_EQUITIES", "").lower() in ("1", "true", "yes")
    if enabled and "online" not in manifest.data_modes:
        manifest.data_modes.append("online")
    return manifest


if __name__ == "__main__":
    runtime.serve(on_run=on_run, manifest=build_manifest())
