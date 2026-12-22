"""simulator – offline source module. Generates the bitemporal synthetic crypto market and the synthetic US equity
market (index with point-in-time membership, delistings, factor library) and pushes them to the data-hub's ingest
listener. Attached to ``qsp_ingest`` only: no internet, unreachable for strategies."""

from __future__ import annotations

import logging

from qsp_core import runtime, sim
from qsp_core.arrowio import frame_to_table
from qsp_core.contract import CAPABILITY_SCHEMAS

log = logging.getLogger("qsp.simulator")
DEFAULT_SEED = 2026


def refresh(ctx: runtime.SourceContext) -> dict:
    seed = ctx.request.rng_seed if ctx.request.rng_seed is not None else DEFAULT_SEED
    market = sim.generate_all(seed)
    ctx.open()
    pushed: dict[str, dict[str, int]] = {}
    for capability, frame in market.items():
        if ctx.request.capabilities and capability not in ctx.request.capabilities:
            continue
        stats = {"accepted": 0, "quarantined": 0}
        if "symbol" in frame.columns:
            for _, part in frame.groupby("symbol", sort=True):  # one bounded batch per instrument/ETF
                res = ctx.push(capability, frame_to_table(part, CAPABILITY_SCHEMAS[capability]))
                stats["accepted"] += res["accepted"]
                stats["quarantined"] += res["quarantined"]
        else:
            res = ctx.push(capability, frame_to_table(frame, CAPABILITY_SCHEMAS[capability]))
            stats["accepted"] += res["accepted"]
            stats["quarantined"] += res["quarantined"]
        pushed[capability] = stats
        log.info("pushed %s: %s", capability, stats)
    session = ctx.close()
    return {"seed": seed, "session_id": session["session_id"], "pushed": pushed}


if __name__ == "__main__":
    runtime.serve(on_refresh=refresh)
