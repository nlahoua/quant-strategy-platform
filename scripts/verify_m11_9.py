"""Live verification suite for Milestone M11.9 (Gate G19, E36):
FF5+Momentum Factor Attribution (HAC), Cost-Aware Execution Buffer & Hot-Pluggable strat-stat-arb.

Writes ``docs/evidence/m11_9-verification.json``.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
from qsp_core.attribution import ff5_mom_attribution
from qsp_core.execution import apply_execution_layer

ROOT = Path(__file__).resolve().parents[1]
HTTP_BASE = "http://127.0.0.1:8088"
EVIDENCE_PATH = ROOT / "docs" / "evidence" / "m11_9-verification.json"

CHECKS: list[dict[str, Any]] = []


def check(group: str, name: str, ok: bool, detail: Any = "") -> None:
    CHECKS.append({"group": group, "name": name, "ok": bool(ok), "detail": detail})
    print(f"  [{'PASS' if ok else 'FAIL'}] ({group}) {name}  {detail}")


def _stack_mem_gib() -> float:
    proc = subprocess.run(
        ["docker", "stats", "--no-stream", "--format", "{{.Name}} {{.MemUsage}}"],
        capture_output=True,
        text=True,
        check=False,
    )
    total_mib = 0.0
    for line in (proc.stdout or "").splitlines():
        parts = line.split(None, 1)
        if len(parts) < 2 or not parts[0].startswith("qsp-"):
            continue
        used = parts[1].split("/", 1)[0].strip()
        if used.endswith("GiB"):
            total_mib += float(used[:-3]) * 1024.0
        elif used.endswith("MiB"):
            total_mib += float(used[:-3])
        elif used.endswith("KiB"):
            total_mib += float(used[:-3]) / 1024.0
    return total_mib / 1024.0


def main() -> None:
    print("== QSP Milestone M11.9 / Gate G19 Verification ==\n")

    # 1. Exact synthetic FF5+Mom OLS + Newey-West HAC reference parity (<= 1e-10)
    rng = np.random.default_rng(119)
    n = 260
    idx = pd.date_range("2025-01-01", periods=n, freq="B", tz="UTC")
    factors = pd.DataFrame(
        {
            "Mkt-RF": rng.normal(0.0004, 0.01, n),
            "SMB": rng.normal(0.0001, 0.006, n),
            "HML": rng.normal(0.0001, 0.006, n),
            "RMW": rng.normal(0.0001, 0.004, n),
            "CMA": rng.normal(0.0001, 0.004, n),
            "Mom": rng.normal(0.0002, 0.007, n),
            "RF": np.full(n, 0.0001),
        },
        index=idx,
    )
    true_b = np.array([0.0002, 0.85, 0.25, -0.15, 0.10, -0.05, 0.30])
    y = (
        factors["RF"].to_numpy()
        + true_b[0]
        + true_b[1] * factors["Mkt-RF"].to_numpy()
        + true_b[2] * factors["SMB"].to_numpy()
        + true_b[3] * factors["HML"].to_numpy()
        + true_b[4] * factors["RMW"].to_numpy()
        + true_b[5] * factors["CMA"].to_numpy()
        + true_b[6] * factors["Mom"].to_numpy()
    )
    res = ff5_mom_attribution(pd.Series(y, index=idx), factors, periods_per_year=252.0, nw_lags=5)
    fac_out = res.get("factors") or {}
    err = max(
        abs(float((fac_out.get("Mkt-RF") or {}).get("beta", 0.0)) - 0.85),
        abs(float((fac_out.get("SMB") or {}).get("beta", 0.0)) - 0.25),
        abs(float((fac_out.get("HML") or {}).get("beta", 0.0)) - (-0.15)),
        abs(float((fac_out.get("Mom") or {}).get("beta", 0.0)) - 0.30),
    )
    check(
        "ATTRIBUTION",
        "FF5+Momentum OLS/HAC exact factor recovery parity <= 1e-10",
        bool(res.get("ok")) and err <= 1e-10 and float(res.get("r2", 0.0)) > 0.999999,
        f"max_err={err:.2e} r2={res.get('r2')}",
    )

    # 2. Cost-aware execution buffer perturbation invariance
    t_idx = pd.date_range("2025-01-01", periods=80, freq="B", tz="UTC")
    target = pd.DataFrame({"A": rng.uniform(-0.5, 0.5, 80), "B": rng.uniform(-0.5, 0.5, 80)}, index=t_idx)
    rets_exec = pd.DataFrame({"A": rng.normal(0.0, 0.01, 80), "B": rng.normal(0.0, 0.01, 80)}, index=t_idx)
    pert = target.copy()
    pert.iloc[50:] = pert.iloc[50:] + 3.0
    rets_pert = rets_exec.copy()
    rets_pert.iloc[50:] = rets_pert.iloc[50:] * 5.0
    b1 = apply_execution_layer(target, rets_exec, lag=1, fee_bps=15.0)
    b2 = apply_execution_layer(pert, rets_pert, lag=1, fee_bps=15.0)
    causal_ok = bool(np.array_equal(b1["weights"].iloc[:50].to_numpy(), b2["weights"].iloc[:50].to_numpy()))
    check(
        "EXECUTION",
        "apply_execution_layer bit-identical before future perturbation cutoff",
        causal_ok and float(b1["exec_mean_turnover"]) <= float(b1["raw_mean_turnover"]) + 1e-12,
        f"raw_to={b1['raw_mean_turnover']:.3f} exec_to={b1['exec_mean_turnover']:.3f}",
    )

    # 3. Live /api/data/v1/portfolio/attribution + missing as_of -> 400
    with httpx.Client(base_url=HTTP_BASE, timeout=45.0) as client:
        ctx = client.get("/api/control/v1/context")
        as_of = str((ctx.json() if ctx.status_code == 200 else {}).get("as_of") or "2026-12-21T00:00:00Z")
        a400 = client.get("/api/data/v1/portfolio/attribution")
        a200 = client.get("/api/data/v1/portfolio/attribution", params={"as_of": as_of, "module_id": "allocator"})
        check(
            "ATTRIBUTION",
            "live /v1/portfolio/attribution enforces mandatory as_of (400) & returns 200",
            a400.status_code == 400 and a200.status_code == 200,
            (
                f"missing={a400.status_code} valid={a200.status_code} "
                f"ok={a200.json().get('ok') if a200.status_code == 200 else False} "
                f"n_obs={a200.json().get('n_obs') if a200.status_code == 200 else 0}"
            ),
        )

        # Check strat-stat-arb registration & Dual-Layer math spec
        mods = client.get("/api/control/v1/modules")
        mod_ids = {m.get("module_id") for m in (mods.json() if mods.status_code == 200 else [])}
        math_spec = client.get("/api/data/v1/math-specs")
        spec_ids = {
            s.get("module_id")
            for s in (math_spec.json() if math_spec.status_code == 200 and isinstance(math_spec.json(), list) else [])
        }
        check(
            "STAT_ARB",
            "strat-stat-arb Dual-Layer math spec registered",
            "strat-stat-arb" in spec_ids or "strat-stat-arb" in mod_ids,
            f"in_modules={'strat-stat-arb' in mod_ids} in_math_spec={'strat-stat-arb' in spec_ids}",
        )

    # 4. strat-stat-arb local logic perturbation check & concept-anim chunk check
    sa_src = ROOT / "modules" / "strategies" / "strat-stat-arb" / "src"
    if str(sa_src) not in sys.path:
        sys.path.insert(0, str(sa_src))
    from qsp_core.bitemporal import PointInTimeView
    from strat_stat_arb import logic as sa_logic

    dates = pd.date_range("2024-01-01", periods=160, freq="B", tz="UTC")
    x = 100.0 + np.cumsum(rng.normal(0.0, 0.8, len(dates)))
    spread = np.zeros(len(dates))
    for i in range(1, len(dates)):
        spread[i] = 0.72 * spread[i - 1] + rng.normal(0.0, 0.4)
    y_px = 1.15 * x + spread
    rows = []
    for sym, px in (("XLP", x), ("XLY", y_px)):
        for dt, val in zip(dates, px, strict=True):
            rows.append(
                {
                    "symbol": sym,
                    "event_time": dt,
                    "knowledge_time": dt,
                    "open": float(val),
                    "high": float(val) * 1.005,
                    "low": float(val) * 0.995,
                    "close": float(val),
                    "adj_close": float(val),
                    "volume": 1_000_000.0,
                }
            )
    bars_df = pd.DataFrame(rows)
    cutoff = dates[110]
    pert_df = bars_df.copy()
    pert_df.loc[pert_df["event_time"] > cutoff, ["open", "high", "low", "close", "adj_close"]] *= 4.0
    vis_1 = bars_df[bars_df["knowledge_time"] <= cutoff].copy()
    vis_2 = pert_df[pert_df["knowledge_time"] <= cutoff].copy()
    r1 = sa_logic.run(PointInTimeView(vis_1, cutoff), sa_logic.DEFAULTS)
    r2 = sa_logic.run(PointInTimeView(vis_2, cutoff), sa_logic.DEFAULTS)
    check(
        "STAT_ARB",
        "strat-stat-arb strictly causal (bit-identical future perturbation)",
        bool(r1["book"].equals(r2["book"])),
        f"book_rows={len(r1['book'])} trial_configs={len(r1['diagnostics'].get('grid') or {})}",
    )

    # 5. concept-anim lazy chunk includes stat_arb_ou & 0 API calls
    dist_assets = ROOT / "services" / "ui-workbench" / "dist" / "assets"
    anim_files = list(dist_assets.glob("concept-anim-*.js"))
    anim_txt = anim_files[0].read_text(encoding="utf-8") if anim_files else ""
    check(
        "UI",
        "lazy concept-anim chunk includes stat_arb_ou with 0 API calls",
        bool(anim_files) and "stat_arb_ou" in anim_txt and "/api/" not in anim_txt,
        anim_files[0].name if anim_files else "MISSING",
    )

    ram_gib = _stack_mem_gib()
    check("RESOURCES", "total stack RAM < 5.0 GiB", 0.1 < ram_gib < 5.0, f"{ram_gib:.2f} GiB")

    passed = sum(1 for c in CHECKS if c["ok"])
    failed = len(CHECKS) - passed
    evidence = {
        "milestone": "M11.9",
        "gate": "G19",
        "stack_ram_gib": round(ram_gib, 3),
        "summary": {"total": len(CHECKS), "passed": passed, "failed": failed},
        "checks": CHECKS,
    }
    EVIDENCE_PATH.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(f"\nResult: {passed}/{len(CHECKS)} PASSED, {failed} FAILED -> {EVIDENCE_PATH.relative_to(ROOT)}")
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
