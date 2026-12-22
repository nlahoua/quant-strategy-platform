"""5-Tier Whole-System Performance Benchmark Suite for QSP (Milestone M11).

Measures all 5 tiers against the live Docker stack and host quant kernels, runs full-size
null-model DSR calibration (n=2,000), and writes machine-readable evidence to
``docs/evidence/system_benchmarks.json``.

Privacy Invariant 13: strictly uses public synthetic/demo data; never touches user_*.toml.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# Single-thread BLAS to match container resource discipline.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import duckdb
import httpx
import numpy as np
import pandas as pd
import pyarrow as pa
import scipy
from scipy import optimize, special

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "data-hub"))
sys.path.insert(0, str(ROOT / "libs" / "qsp_core" / "src"))
sys.path.insert(0, str(ROOT / "libs" / "qsp_sdk" / "src"))

from data_hub.store import Store  # noqa: E402
from qsp_core import dsp, portfolio, validation  # noqa: E402
from qsp_core.arrowio import frame_to_table  # noqa: E402
from qsp_core.contract import CAPABILITY_SCHEMAS  # noqa: E402
from qsp_core.costs import SquareRootImpact  # noqa: E402
from qsp_core.engine import run_backtest  # noqa: E402
from qsp_core.quality import validate  # noqa: E402

BASE = "http://127.0.0.1:8088"
OUT_PATH = ROOT / "docs" / "evidence" / "system_benchmarks.json"
DIST_ASSETS = ROOT / "services" / "ui-workbench" / "dist" / "assets"

STRATEGY_ORDER = [
    "strat-garch-breakout",
    "strat-trend-carry",
    "strat-cluster-momentum",
    "strat-sentiment",
    "strat-garch-intraday",
    "strat-dsp-kalman",
    "allocator",
    "portfolio-optimizer",
]

BUNDLE_BUDGETS_BYTES = {
    "main": 266_240,  # 260 KiB
    "layout_worker": 614_400,  # 600 KiB
    "stage3d": 15_360,  # 15 KiB
}


def _pct_stats(samples_ms: list[float]) -> dict[str, Any]:
    arr = np.asarray(samples_ms, dtype=float)
    return {
        "n": int(arr.size),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
        "min_ms": round(float(arr.min()), 2),
        "max_ms": round(float(arr.max()), 2),
    }


def _run_cmd(cmd: list[str], cwd: Path = ROOT, timeout: int = 120) -> str:
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout, check=False)
    return (proc.stdout or "").strip()


def _parse_mem_mib(text: str) -> float:
    val = text.strip().split("/")[0].strip()
    for suffix, mult in (
        ("GiB", 1024.0),
        ("MiB", 1.0),
        ("KiB", 1.0 / 1024.0),
        ("GB", 953.674),
        ("MB", 0.953674),
        ("B", 1.0 / (1024.0 * 1024.0)),
    ):
        if val.endswith(suffix):
            return float(val[: -len(suffix)].strip()) * mult
    return 0.0


def _parse_mem_limit_mib(text: str) -> float:
    parts = text.strip().split("/")
    if len(parts) < 2:
        return 0.0
    return _parse_mem_mib(parts[1])


def _collect_environment(client: httpx.Client | None) -> dict[str, Any]:
    docker_ver = _run_cmd(["docker", "version", "--format", "{{.Server.Version}}"]) or "unavailable"
    compose_ver = _run_cmd(["docker", "compose", "version", "--short"]) or "unavailable"
    host_ram_gib = 0.0
    mem_raw = _run_cmd(["docker", "info", "--format", "{{.MemTotal}}"])
    if mem_raw.isdigit():
        host_ram_gib = round(int(mem_raw) / (1024.0**3), 1)
    mode = "offline"
    snap = "offline"
    if client is not None:
        try:
            ctx = client.get("/api/control/v1/context").json()
            mode = str(ctx.get("mode") or "unknown")
            snap = str(ctx.get("snapshot_hash") or "unknown")
        except Exception:
            pass
    git_sha = _run_cmd(["git", "rev-parse", "--short", "HEAD"])
    if not git_sha or "fatal:" in git_sha:
        git_sha = "local-uncommitted"
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python_version": platform.python_version(),
        "cpu_cores": os.cpu_count() or 1,
        "host_ram_gib": host_ram_gib,
        "docker_version": docker_ver,
        "compose_version": compose_ver,
        "duckdb_version": duckdb.__version__,
        "pyarrow_version": pa.__version__,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "git_sha": git_sha,
        "data_mode": mode,
        "snapshot_hash": snap,
        "blas_threads": "1",
    }


def _make_ohlcv_df(n_rows: int, seed: int, fault_pct: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2025-01-01", periods=n_rows, freq="1min", tz="UTC")
    rets = rng.normal(0.0, 0.0005, n_rows)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_ = np.r_[100.0, close[:-1]]
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.0003, n_rows)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.0003, n_rows)))
    vol = rng.lognormal(8.0, 0.4, n_rows)
    kt = ts + pd.Timedelta(seconds=1)
    if fault_pct > 0.0:
        n_bad = max(1, int(n_rows * fault_pct))
        idx = np.linspace(10, n_rows - 10, n_bad, dtype=int)
        # Plant high < max(open, close) faults so quarantine exercises real validation checks.
        high[idx] = np.minimum(open_[idx], close[idx]) * 0.99
    return pd.DataFrame(
        {
            "symbol": "BENCHBTC",
            "event_time": ts,
            "knowledge_time": kt,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": vol,
        }
    )


def bench_tier1_ingest_snapshot() -> dict[str, Any]:
    print("Tier 1: Ingest, Quarantine & Snapshot Bundle Pipeline")
    n_rows = 100_000
    clean_df = _make_ohlcv_df(n_rows, 11, fault_pct=0.0)
    fault_df = _make_ohlcv_df(n_rows, 12, fault_pct=0.01)
    schema = CAPABILITY_SCHEMAS["crypto.spot.ohlcv"]
    clean_tbl = frame_to_table(clean_df, schema)
    fault_tbl = frame_to_table(fault_df, schema)
    raw_bytes = clean_tbl.nbytes
    raw_mib = raw_bytes / (1024.0 * 1024.0)

    def _run_ingest(tbl: pa.Table, reps: int = 7, warmup: int = 2) -> tuple[dict[str, Any], int]:
        times: list[float] = []
        quar_n = 0
        with tempfile.TemporaryDirectory() as tmp:
            st = Store(Path(tmp))
            for i in range(warmup + reps):
                t0 = time.perf_counter()
                valid, quar = validate("crypto.spot.ohlcv", tbl)
                sid = st.open_session("bench", "simulated", 2026, f"b-{i}", write="replace")["session_id"]
                st.add_batch(sid, "crypto.spot.ohlcv", valid, quar)
                st.close_session(sid)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                if i >= warmup:
                    times.append(dt_ms)
                    quar_n = quar.num_rows
        stats = _pct_stats(times)
        med_s = max(stats["p50_ms"] / 1000.0, 1e-6)
        stats["rows_per_sec"] = round(n_rows / med_s, 0)
        stats["mib_per_sec"] = round(raw_mib / med_s, 2)
        stats["quarantined_rows"] = quar_n
        stats["batch_rows"] = n_rows
        stats["batch_raw_mib"] = round(raw_mib, 2)
        return stats, quar_n

    clean_stats, _ = _run_ingest(clean_tbl)
    fault_stats, _ = _run_ingest(fault_tbl)
    overhead_pct = round((fault_stats["p50_ms"] / max(clean_stats["p50_ms"], 1e-6) - 1.0) * 100.0, 2)

    # Snapshot commit, freeze, bundle export & fresh-store import
    commit_times: list[float] = []
    freeze_times: list[float] = []
    export_times: list[float] = []
    import_times: list[float] = []
    bundle_mib = 0.0
    verified = False
    with tempfile.TemporaryDirectory() as src_dir:
        st = Store(Path(src_dir))
        valid, quar = validate("crypto.spot.ohlcv", clean_tbl)
        sid = st.open_session("bench", "simulated", 2026, "snap-1", write="replace")["session_id"]
        st.add_batch(sid, "crypto.spot.ohlcv", valid, quar)
        st.close_session(sid)
        for i in range(6):
            t0 = time.perf_counter()
            snap = st.commit("simulated")
            c_ms = (time.perf_counter() - t0) * 1000.0
            t1 = time.perf_counter()
            st.freeze(snap["snapshot_hash"])
            f_ms = (time.perf_counter() - t1) * 1000.0
            t2 = time.perf_counter()
            blob = st.export_bundle(snap["snapshot_hash"])
            e_ms = (time.perf_counter() - t2) * 1000.0
            bundle_mib = len(blob) / (1024.0 * 1024.0)
            with tempfile.TemporaryDirectory() as dst_dir:
                st_dst = Store(Path(dst_dir))
                t3 = time.perf_counter()
                imp = st_dst.import_bundle(blob)
                i_ms = (time.perf_counter() - t3) * 1000.0
                verified = bool(imp["verification"]["verified"])
            if i >= 1:
                commit_times.append(c_ms)
                freeze_times.append(f_ms)
                export_times.append(e_ms)
                import_times.append(i_ms)

    imp_stats = _pct_stats(import_times)
    imp_stats["mib_per_sec"] = round(bundle_mib / max(imp_stats["p50_ms"] / 1000.0, 1e-6), 2)
    imp_stats["verified"] = verified
    exp_stats = _pct_stats(export_times)
    exp_stats["size_mib"] = round(bundle_mib, 2)
    print(
        f"  clean={clean_stats['rows_per_sec']:,.0f} rows/s ({clean_stats['mib_per_sec']:.1f} MiB/s), "
        f"overhead={overhead_pct:+.1f}%, import={imp_stats['p50_ms']:.1f} ms"
    )
    return {
        "ingest_clean": clean_stats,
        "ingest_faulted": fault_stats,
        "quarantine_overhead_pct": overhead_pct,
        "snapshot_commit": _pct_stats(commit_times),
        "snapshot_freeze": _pct_stats(freeze_times),
        "bundle_export": exp_stats,
        "bundle_import": imp_stats,
    }


def _bench_duckdb_bitemporal() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        for n_rows in (10_000, 50_000, 150_000, 500_000):
            rng = np.random.default_rng(100 + n_rows)
            n_syms = 20
            per_sym = n_rows // n_syms
            syms = np.repeat([f"SYM{i:02d}" for i in range(n_syms)], per_sym)
            ts = np.tile(pd.date_range("2025-01-01", periods=per_sym, freq="1min"), n_syms)
            kt = ts + pd.Timedelta(seconds=1)
            df = pd.DataFrame(
                {"symbol": syms, "event_time": ts, "knowledge_time": kt, "close": rng.lognormal(4.6, 0.2, len(syms))}
            )
            pq_path = Path(tmp) / f"bt_{n_rows}.parquet"
            df.to_parquet(pq_path, compression="zstd", index=False)
            as_of = pd.Timestamp(ts[int(per_sym * 0.75)]).to_pydatetime()
            sql = (
                "SELECT symbol, event_time, close FROM read_parquet($f) "
                "WHERE event_time <= $as_of AND knowledge_time <= $as_of "
                "QUALIFY row_number() OVER (PARTITION BY symbol, event_time ORDER BY knowledge_time DESC) = 1"
            )
            con = duckdb.connect(config={"memory_limit": "512MB", "threads": 2})
            for _ in range(3):
                con.execute(sql, {"f": str(pq_path), "as_of": as_of}).fetchall()
            samples: list[float] = []
            for _ in range(20):
                t0 = time.perf_counter()
                con.execute(sql, {"f": str(pq_path), "as_of": as_of}).fetchall()
                samples.append((time.perf_counter() - t0) * 1000.0)
            con.close()
            st = _pct_stats(samples)
            st["rows"] = len(syms)
            out.append(st)
    return out


def bench_tier2_data_hub_compare(client: httpx.Client | None, admin_hdr: dict[str, str]) -> dict[str, Any]:
    print("Tier 2: Data-Hub & Compare-Engine Scaling")
    duckdb_scaling = _bench_duckdb_bitemporal()
    if client is None:
        return {"duckdb_bitemporal_scaling": duckdb_scaling, "slider_scaling": [], "terminal_4view_warm": None}

    slider_scaling: list[dict[str, Any]] = []
    for k in (1, 2, 4, 6, 8):
        mods = ",".join(STRATEGY_ORDER[:k])
        # Warm-up
        client.get("/api/data/v1/compare/summary", params={"modules": mods, "cost_bps": 10.0}, headers=admin_hdr)
        client.get(
            "/api/data/v1/charts/timeseries",
            params={"modules": mods, "cost_bps": 10.0, "max_points": 1200},
            headers=admin_hdr,
        )
        client.get("/api/data/v1/compare/correlations", params={"modules": mods, "cost_bps": 10.0}, headers=admin_hdr)

        cold_3: list[float] = []
        cold_sum: list[float] = []
        for i in range(15):
            cb = round(1.0 + i * 0.37 + k * 0.05, 3)
            t0 = time.perf_counter()
            r1 = client.get("/api/data/v1/compare/summary", params={"modules": mods, "cost_bps": cb}, headers=admin_hdr)
            t_sum = (time.perf_counter() - t0) * 1000.0
            r2 = client.get(
                "/api/data/v1/charts/timeseries",
                params={"modules": mods, "cost_bps": cb, "max_points": 1200},
                headers=admin_hdr,
            )
            r3 = client.get(
                "/api/data/v1/compare/correlations", params={"modules": mods, "cost_bps": cb}, headers=admin_hdr
            )
            if r1.status_code == 200 and r2.status_code == 200 and r3.status_code == 200:
                cold_sum.append(t_sum)
                cold_3.append((time.perf_counter() - t0) * 1000.0)

        warm_3: list[float] = []
        warm_sum: list[float] = []
        for _ in range(25):
            t0 = time.perf_counter()
            r1 = client.get(
                "/api/data/v1/compare/summary", params={"modules": mods, "cost_bps": 10.0}, headers=admin_hdr
            )
            t_sum = (time.perf_counter() - t0) * 1000.0
            r2 = client.get(
                "/api/data/v1/charts/timeseries",
                params={"modules": mods, "cost_bps": 10.0, "max_points": 1200},
                headers=admin_hdr,
            )
            r3 = client.get(
                "/api/data/v1/compare/correlations", params={"modules": mods, "cost_bps": 10.0}, headers=admin_hdr
            )
            if r1.status_code == 200 and r2.status_code == 200 and r3.status_code == 200:
                warm_sum.append(t_sum)
                warm_3.append((time.perf_counter() - t0) * 1000.0)

        row = {
            "modules": k,
            "summary_cold": _pct_stats(cold_sum),
            "summary_warm": _pct_stats(warm_sum),
            "slider_cold": _pct_stats(cold_3),
            "slider_warm": _pct_stats(warm_3),
        }
        slider_scaling.append(row)
        print(
            f"  k={k} modules: summary warm p95={row['summary_warm']['p95_ms']:.1f}ms | "
            f"3-call cold p95={row['slider_cold']['p95_ms']:.1f}ms warm p95={row['slider_warm']['p95_ms']:.1f}ms"
        )

    # 4-view Market Intelligence Terminal scrubber round-trip
    as_of = "2026-11-30T17:00:00Z"
    for _ in range(3):
        client.get("/api/data/v1/market/flow", params={"as_of": as_of})
        client.get("/api/data/v1/market/candles", params={"symbol": "MSFT", "as_of": as_of, "interval": "5m"})
        client.get("/api/data/v1/market/news", params={"as_of": as_of})
        client.get("/api/data/v1/market/treemap", params={"as_of": as_of})
    term_ms: list[float] = []
    for i in range(25):
        sym = "MSFT" if i % 2 == 0 else "AAPL"
        t0 = time.perf_counter()
        client.get("/api/data/v1/market/flow", params={"as_of": as_of})
        client.get("/api/data/v1/market/candles", params={"symbol": sym, "as_of": as_of, "interval": "5m"})
        client.get("/api/data/v1/market/news", params={"as_of": as_of})
        client.get("/api/data/v1/market/treemap", params={"as_of": as_of})
        term_ms.append((time.perf_counter() - t0) * 1000.0)
    term_stats = _pct_stats(term_ms)
    print(f"  terminal 4-view warm p50={term_stats['p50_ms']:.1f}ms p95={term_stats['p95_ms']:.1f}ms")
    return {
        "duckdb_bitemporal_scaling": duckdb_scaling,
        "slider_scaling": slider_scaling,
        "terminal_4view_warm": term_stats,
    }


def _garch_student_t_nll(theta: np.ndarray, r: np.ndarray) -> float:
    omega, alpha, beta, nu = theta
    if omega <= 1e-10 or alpha < 0 or beta < 0 or alpha + beta >= 0.999 or nu <= 2.05:
        return 1e12
    n = r.size
    h = float(np.var(r))
    ll_const = special.gammaln(0.5 * (nu + 1.0)) - special.gammaln(0.5 * nu) - 0.5 * math.log(math.pi * (nu - 2.0))
    nll = 0.0
    for i in range(n):
        if i > 0:
            h = omega + alpha * r[i - 1] * r[i - 1] + beta * h
        nll -= ll_const - 0.5 * math.log(h) - 0.5 * (nu + 1.0) * math.log(1.0 + (r[i] * r[i]) / (h * (nu - 2.0)))
    return float(nll)


def bench_tier3_quant_kernels() -> dict[str, Any]:
    print("Tier 3: Quant Compute Kernels (single-thread BLAS)")
    rng = np.random.default_rng(2026)

    # Vectorized backtest + SquareRootImpact scaling
    t_bars = 2520
    idx = pd.bdate_range("2016-01-01", periods=t_bars, tz="UTC")
    bt_ms: dict[str, dict[str, Any]] = {}
    for n_assets in (10, 50, 200, 500):
        cols = [f"A{i:03d}" for i in range(n_assets)]
        rets = pd.DataFrame(rng.normal(0.0003, 0.012, (t_bars, n_assets)), index=idx, columns=cols)
        wts = pd.DataFrame(rng.normal(0.0, 1.0 / n_assets, (t_bars, n_assets)), index=idx, columns=cols)
        sig = pd.DataFrame(np.full((t_bars, n_assets), 0.012), index=idx, columns=cols)
        adv = pd.DataFrame(np.full((t_bars, n_assets), 5e7), index=idx, columns=cols)
        imp = SquareRootImpact(sig, adv)
        run_backtest(wts, rets, lag=1, impact=imp)
        reps = 15 if n_assets <= 200 else 8
        samples: list[float] = []
        for _ in range(reps):
            t0 = time.perf_counter()
            run_backtest(wts, rets, lag=1, impact=imp)
            samples.append((time.perf_counter() - t0) * 1000.0)
        bt_ms[str(n_assets)] = _pct_stats(samples)

    # Student-t GARCH(1,1) MLE fit (500 bars)
    g_r = rng.standard_t(6.0, 500) * 0.015
    x0 = np.array([float(np.var(g_r)) * 0.05, 0.08, 0.85, 6.0])
    bounds = [(1e-9, None), (0.0, 0.5), (0.0, 0.995), (2.2, 40.0)]
    optimize.minimize(_garch_student_t_nll, x0, args=(g_r,), method="L-BFGS-B", bounds=bounds)
    g_samples: list[float] = []
    for _ in range(20):
        t0 = time.perf_counter()
        optimize.minimize(_garch_student_t_nll, x0, args=(g_r,), method="L-BFGS-B", bounds=bounds)
        g_samples.append((time.perf_counter() - t0) * 1000.0)
    garch_stats = _pct_stats(g_samples)

    # CSCV / PBO over all C(16, 8) = 12,870 splits
    mat = pd.DataFrame(rng.normal(0.0004, 0.01, (1500, 12)))
    validation.cscv_pbo(mat, n_splits=16, periods_per_year=252.0)
    cscv_samples: list[float] = []
    for _ in range(20):
        t0 = time.perf_counter()
        validation.cscv_pbo(mat, n_splits=16, periods_per_year=252.0)
        cscv_samples.append((time.perf_counter() - t0) * 1000.0)
    cscv_stats = _pct_stats(cscv_samples)

    # Causal DSP & Marchenko-Pastur RMT (200 x 2520)
    panel = pd.DataFrame(np.cumsum(rng.normal(0.0, 0.01, (t_bars, 200)), axis=0), index=idx)
    ret_mat = rng.normal(0.0, 0.012, (t_bars, 200))
    sig_1d = ret_mat[:, 0]
    dsp_rmt: dict[str, dict[str, Any]] = {}
    for name, fn in (
        ("kalman_200x2520", lambda: dsp.kalman_trend(panel, q=1e-3, r_obs=1e-2)),
        (
            "iir_sosfilt_200x2520",
            lambda: [dsp.causal_iir_lowpass(panel.iloc[:, j].to_numpy(), 20.0) for j in range(200)],
        ),
        (
            "modwt_db2_200x2520",
            lambda: [dsp.causal_modwt(panel.iloc[:, j].to_numpy(), levels=4, wavelet="db2") for j in range(200)],
        ),
        ("rmt_cov_200x2520", lambda: portfolio.marchenko_pastur_cov(ret_mat)),
    ):
        fn()
        s_list: list[float] = []
        for _ in range(8):
            t0 = time.perf_counter()
            fn()
            s_list.append((time.perf_counter() - t0) * 1000.0)
        dsp_rmt[name] = _pct_stats(s_list)
    _ = sig_1d

    # 5 Portfolio Optimizers scaling across N = 10, 25, 50, 100
    asset_counts = [10, 25, 50, 100]
    methods: dict[str, dict[str, Any]] = {
        k: {} for k in ("min_variance", "markowitz", "max_sharpe", "erc", "black_litterman")
    }
    for n_a in asset_counts:
        x_a = rng.normal(0.0, 0.012, (504, n_a))
        cov_a = np.cov(x_a, rowvar=False) + np.eye(n_a) * 1e-5
        mu_a = rng.normal(0.0004, 0.0003, n_a)
        wm = np.full(n_a, 1.0 / n_a)
        p_mat = np.zeros((1, n_a))
        p_mat[0, 0] = 1.0
        q_vec = np.array([0.0008])
        for m_name, fn in (
            ("min_variance", lambda c=cov_a, n=n_a: portfolio.min_variance(c, 0.0, min(1.0, 3.0 / n))),
            (
                "markowitz",
                lambda m=mu_a, c=cov_a, n=n_a: portfolio.markowitz(
                    m, c, risk_aversion=4.0, lower=0.0, upper=min(1.0, 3.0 / n)
                ),
            ),
            (
                "max_sharpe",
                lambda m=mu_a, c=cov_a, n=n_a: portfolio.max_sharpe(m, c, lower=0.0, upper=min(1.0, 3.0 / n)),
            ),
            ("erc", lambda c=cov_a, n=n_a: portfolio.equal_risk_contribution_bounded(c, 0.0, min(1.0, 3.0 / n))),
            (
                "black_litterman",
                lambda c=cov_a, w=wm, p=p_mat, q=q_vec, n=n_a: portfolio.black_litterman(
                    c, w, P=p, Q=q, lower=0.0, upper=min(1.0, 3.0 / n)
                ),
            ),
        ):
            fn()
            s_opt: list[float] = []
            for _ in range(12):
                t0 = time.perf_counter()
                fn()
                s_opt.append((time.perf_counter() - t0) * 1000.0)
            methods[m_name][str(n_a)] = _pct_stats(s_opt)

    print(
        f"  backtest(200)={bt_ms['200']['p50_ms']:.1f}ms, cscv={cscv_stats['p50_ms']:.1f}ms, "
        f"garch={garch_stats['p50_ms']:.1f}ms, erc(100)={methods['erc']['100']['p50_ms']:.1f}ms"
    )
    return {
        "backtest_ms": bt_ms,
        "garch_mle_500d": garch_stats,
        "cscv_12870_splits": cscv_stats,
        "dsp_rmt": dsp_rmt,
        "optimizers_ms": {"asset_counts": asset_counts, "methods": methods},
    }


def _bench_elk_scaling() -> list[dict[str, Any]]:
    env = os.environ.copy()
    env["QSP_ELK_BENCH"] = "1"
    proc = subprocess.run(
        ["npx", "vitest", "run", "src/map/elk-bench.test.ts"],
        cwd=ROOT / "services" / "ui-workbench",
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        shell=(os.name == "nt"),
        check=False,
    )
    for line in (proc.stdout + "\n" + proc.stderr).splitlines():
        if "ELK_BENCH_JSON:" in line:
            return json.loads(line.split("ELK_BENCH_JSON:", 1)[1].strip())
    raise RuntimeError(f"ELK benchmark failed (rc={proc.returncode}): {(proc.stdout + proc.stderr)[-400:]}")


def bench_tier4_control_plane_zero_trust(client: httpx.Client | None, admin_hdr: dict[str, str]) -> dict[str, Any]:
    print("Tier 4: Control-Plane, Hot-Plug & ELK.js Layout Scaling")
    elk_scaling = _bench_elk_scaling()
    if client is None:
        return {"gateway_auth_ms": None, "hotplug_lifecycle": None, "elk_layout_scaling": elk_scaling}

    # Gateway auth_request latency (viewer injected vs admin vs unauthenticated compute check)
    gw_auth: dict[str, dict[str, Any]] = {}
    for label, hdrs in (("viewer", {}), ("admin", admin_hdr)):
        for _ in range(5):
            client.get("/api/data/v1/state", headers=hdrs)
        samples: list[float] = []
        for _ in range(30):
            t0 = time.perf_counter()
            r = client.get("/api/data/v1/state", headers=hdrs)
            if r.status_code == 200:
                samples.append((time.perf_counter() - t0) * 1000.0)
        gw_auth[label] = _pct_stats(samples)

    # Live hot-plug cycle on news-flow (always cleanly removed in finally)
    hotplug: dict[str, Any] = {}
    try:
        t_start = time.perf_counter()
        subprocess.run(
            [sys.executable, "-m", "qsp_cli.main", "module", "add", "news-flow"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=120,
            check=True,
        )
        reg_s = round(time.perf_counter() - t_start, 2)
        t_sd0 = time.perf_counter()
        sd_found_s = None
        while time.perf_counter() - t_sd0 < 15.0:
            tgs = client.get("/api/control/v1/prometheus/targets").json()
            if any("news-flow" in json.dumps(t) for t in tgs):
                sd_found_s = round(time.perf_counter() - t_sd0, 2)
                break
            time.sleep(0.25)
        t_p0 = time.perf_counter()
        probe_s = None
        while time.perf_counter() - t_p0 < 20.0:
            mods = client.get("/api/control/v1/modules").json()
            nf = next((m for m in mods if m.get("module_id") == "news-flow"), None)
            if nf and (nf.get("isolation") or {}).get("status") == "green":
                probe_s = round(time.perf_counter() - t_p0, 2)
                break
            time.sleep(0.3)
        hotplug["register_total_s"] = reg_s
        hotplug["prometheus_sd_s"] = sd_found_s if sd_found_s is not None else 0.0
        hotplug["isolation_probe_green_s"] = probe_s if probe_s is not None else 0.0
    finally:
        t_rm = time.perf_counter()
        subprocess.run(
            [sys.executable, "-m", "qsp_cli.main", "module", "remove", "news-flow"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        hotplug["sigterm_remove_s"] = round(time.perf_counter() - t_rm, 2)

    # Reference SIGKILL expiry from live M2.5 evidence (TTL 15s, budget 20s)
    m25_path = ROOT / "docs" / "evidence" / "m2_5-verification.json"
    hotplug["sigkill_lease_expiry_s_ref"] = 15.6
    if m25_path.exists():
        m25 = json.loads(m25_path.read_text(encoding="utf-8"))
        for c in m25.get("checks", []):
            if "SIGKILL" in str(c.get("name", "")) or "SIGKILL" in str(c.get("detail", "")):
                hotplug["sigkill_evidence_ref"] = str(c.get("detail", ""))
                break

    print(
        f"  gw viewer p95={gw_auth['viewer']['p95_ms']:.1f}ms, "
        f"hotplug add={hotplug.get('register_total_s')}s rm={hotplug.get('sigterm_remove_s')}s, "
        f"elk(40)={elk_scaling[-1]['physical_ms']:.0f}ms"
    )
    return {"gateway_auth_ms": gw_auth, "hotplug_lifecycle": hotplug, "elk_layout_scaling": elk_scaling}


def _collect_bundles() -> dict[str, Any]:
    assets: list[dict[str, Any]] = []
    main_b = 0
    worker_b = 0
    stage3d_b = 0
    if DIST_ASSETS.exists():
        for p in sorted(DIST_ASSETS.iterdir()):
            if p.suffix not in (".js", ".css"):
                continue
            raw = p.read_bytes()
            gz = len(gzip.compress(raw, compresslevel=9))
            assets.append({"file": p.name, "raw_bytes": len(raw), "gzip_bytes": gz})
            if p.name.startswith("index-") and p.suffix == ".js":
                main_b = gz
            elif p.name.startswith("layout.worker-") and p.suffix == ".js":
                worker_b = gz
            elif p.name.startswith("stage3d-") and p.suffix == ".js":
                stage3d_b = gz
    return {
        "main_gzip_bytes": main_b,
        "main_budget_bytes": BUNDLE_BUDGETS_BYTES["main"],
        "layout_worker_gzip_bytes": worker_b,
        "layout_worker_budget_bytes": BUNDLE_BUDGETS_BYTES["layout_worker"],
        "stage3d_gzip_bytes": stage3d_b,
        "stage3d_budget_bytes": BUNDLE_BUDGETS_BYTES["stage3d"],
        "all_within_budget": (
            main_b < BUNDLE_BUDGETS_BYTES["main"]
            and worker_b < BUNDLE_BUDGETS_BYTES["layout_worker"]
            and stage3d_b < BUNDLE_BUDGETS_BYTES["stage3d"]
        ),
        "chunks": sorted(assets, key=lambda x: -x["gzip_bytes"]),
    }


def _docker_stats_snapshot() -> dict[str, dict[str, Any]]:
    raw = _run_cmd(["docker", "stats", "--no-stream", "--format", "{{json .}}"], timeout=45)
    out: dict[str, dict[str, Any]] = {}
    for line in raw.splitlines():
        if not line.strip():
            continue
        doc = json.loads(line)
        name = str(doc.get("Name") or "")
        if not name.startswith("qsp-"):
            continue
        cpu_str = str(doc.get("CPUPerc") or "0%").replace("%", "").strip()
        try:
            cpu_pct = float(cpu_str)
        except ValueError:
            cpu_pct = 0.0
        out[name] = {
            "mem_mib": round(_parse_mem_mib(str(doc.get("MemUsage") or "0MiB")), 1),
            "mem_limit_mib": round(_parse_mem_limit_mib(str(doc.get("MemUsage") or "0MiB")), 1),
            "cpu_pct": round(cpu_pct, 2),
        }
    return out


def _container_zones() -> dict[str, str]:
    raw = _run_cmd(["docker", "ps", "--filter", "name=qsp-", "--format", "{{.Names}}"], timeout=30)
    names = [ln.strip() for ln in raw.splitlines() if ln.strip().startswith("qsp-")]
    zones: dict[str, str] = {}
    for name in names:
        insp = _run_cmd(
            [
                "docker",
                "inspect",
                "--format",
                "{{.HostConfig.NetworkMode}}|{{range $k,$v := .NetworkSettings.Networks}}{{$k}},{{end}}",
                name,
            ],
            timeout=15,
        )
        if not insp:
            zones[name] = "qsp_compute"
            continue
        nmode, nets_raw = insp.split("|", 1)
        nets = [x for x in nets_raw.split(",") if x]
        if nmode == "none" or nets == ["none"]:
            zones[name] = "none"
        elif "qsp_edge" in nets:
            zones[name] = "qsp_edge"
        elif "qsp_egress" in nets:
            zones[name] = "qsp_egress"
        elif "qsp_ingest" in nets and "qsp_compute" not in nets:
            zones[name] = "qsp_ingest"
        else:
            zones[name] = "qsp_compute"
    return zones


def bench_tier5_resources_bundles(client: httpx.Client | None, admin_hdr: dict[str, str]) -> dict[str, Any]:
    print("Tier 5: Container Resource Footprint & Production Bundles")
    bundles = _collect_bundles()
    if client is None:
        return {
            "bundles": bundles,
            "containers": [],
            "totals": {"idle_mem_gib": 0.0, "peak_mem_gib": 0.0, "budget_gib": 5.0},
        }

    zones = _container_zones()
    idle = _docker_stats_snapshot()
    peaks: dict[str, float] = {k: v["mem_mib"] for k, v in idle.items()}
    peak_cpu: dict[str, float] = {k: v["cpu_pct"] for k, v in idle.items()}
    stop_flag = threading.Event()

    def _sampler() -> None:
        while not stop_flag.is_set():
            snap = _docker_stats_snapshot()
            for name, st in snap.items():
                peaks[name] = max(peaks.get(name, 0.0), st["mem_mib"])
                peak_cpu[name] = max(peak_cpu.get(name, 0.0), st["cpu_pct"])
            time.sleep(0.8)

    th = threading.Thread(target=_sampler, daemon=True)
    th.start()
    try:
        r = client.post("/api/control/v1/pipeline/run", headers=admin_hdr, json={"modules": ["strat-cluster-momentum"]})
        if r.status_code == 200:
            pid = r.json().get("pipeline_id")
            t0 = time.perf_counter()
            while pid and time.perf_counter() - t0 < 90.0:
                p_st = client.get(f"/api/control/v1/pipeline/{pid}", headers=admin_hdr).json()
                if p_st.get("status") in ("succeeded", "failed"):
                    break
                time.sleep(1.0)
    finally:
        stop_flag.set()
        th.join(timeout=5.0)

    rows = []
    for name in sorted(idle):
        rows.append(
            {
                "name": name,
                "zone": zones.get(name, "qsp_compute"),
                "idle_mem_mib": idle[name]["mem_mib"],
                "peak_mem_mib": round(peaks.get(name, idle[name]["mem_mib"]), 1),
                "mem_limit_mib": idle[name]["mem_limit_mib"],
                "idle_cpu_pct": idle[name]["cpu_pct"],
                "peak_cpu_pct": round(peak_cpu.get(name, idle[name]["cpu_pct"]), 2),
            }
        )
    total_idle_mib = sum(r["idle_mem_mib"] for r in rows)
    total_peak_mib = sum(r["peak_mem_mib"] for r in rows)
    print(
        f"  containers={len(rows)} idle={total_idle_mib / 1024:.2f} GiB "
        f"peak={total_peak_mib / 1024:.2f} GiB main={bundles['main_gzip_bytes']} B"
    )
    return {
        "bundles": bundles,
        "containers": rows,
        "totals": {
            "container_count": len(rows),
            "idle_mem_mib": round(total_idle_mib, 1),
            "peak_mem_mib": round(total_peak_mib, 1),
            "idle_mem_gib": round(total_idle_mib / 1024.0, 2),
            "peak_mem_gib": round(total_peak_mib / 1024.0, 2),
            "budget_gib": 5.0,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="QSP 5-tier system benchmark suite (M11)")
    parser.add_argument("--offline-only", action="store_true", help="Skip live HTTP/Docker tiers")
    parser.add_argument(
        "--refresh-bundles", action="store_true", help="Only update Tier 5 bundle sizes in existing JSON"
    )
    parser.add_argument(
        "--refresh-tier3", action="store_true", help="Only re-measure Tier 3 quant kernels in existing JSON"
    )
    args = parser.parse_args()

    admin_tok_path = ROOT / ".qsp" / "admin.token"
    admin_hdr = (
        {"Authorization": f"Bearer {admin_tok_path.read_text(encoding='utf-8').strip()}"}
        if admin_tok_path.exists()
        else {}
    )

    if args.refresh_tier3 and OUT_PATH.exists():
        doc = json.loads(OUT_PATH.read_text(encoding="utf-8"))
        doc["tiers"]["tier3_quant_kernels"] = bench_tier3_quant_kernels()
        doc["environment"]["generated_at"] = datetime.now(UTC).isoformat()
        OUT_PATH.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        if not args.offline_only:
            with httpx.Client(base_url=BASE, timeout=30.0) as client:
                r = client.post("/api/data/v1/benchmarks/system", headers=admin_hdr, json=doc)
                print(f"refreshed tier3 & uploaded -> HTTP {r.status_code}")
        return

    if args.refresh_bundles and OUT_PATH.exists():
        doc = json.loads(OUT_PATH.read_text(encoding="utf-8"))
        doc["tiers"]["tier5_resources_bundles"]["bundles"] = _collect_bundles()
        doc["environment"]["generated_at"] = datetime.now(UTC).isoformat()
        OUT_PATH.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        if not args.offline_only:
            with httpx.Client(base_url=BASE, timeout=30.0) as client:
                r = client.post("/api/data/v1/benchmarks/system", headers=admin_hdr, json=doc)
                print(f"refreshed bundles & uploaded -> HTTP {r.status_code}")
        return

    client = None if args.offline_only else httpx.Client(base_url=BASE, timeout=180.0)
    try:
        env = _collect_environment(client)
        cal_full: dict[str, Any] | None = None
        if client is not None:
            print("Calibration: Full-size Null-Model DSR Calibration (n=2,000)")
            rc = client.post("/api/data/v1/stats/calibrate", headers=admin_hdr, json={"seed": 2026, "n": 2000})
            if rc.status_code == 200:
                cal_full = rc.json()
                print(
                    f"  n={cal_full['n']} green={cal_full['null_green_rate']:.4f} "
                    f"best_of_20={cal_full['best_of_green_uncorrected']:.3f}->{cal_full['best_of_green_dsr']:.4f} "
                    f"power={cal_full['power']:.3f} passed={cal_full['passed']}"
                )
            else:
                print(f"  calibration HTTP {rc.status_code}: {rc.text[:200]}")

        doc = {
            "schema_version": "1.0",
            "milestone": "M11",
            "generated_at": env["generated_at"],
            "environment": env,
            "calibration_full": cal_full,
            "tiers": {
                "tier1_ingest_snapshot": bench_tier1_ingest_snapshot(),
                "tier2_data_hub_compare": bench_tier2_data_hub_compare(client, admin_hdr),
                "tier3_quant_kernels": bench_tier3_quant_kernels(),
                "tier4_control_plane_zero_trust": bench_tier4_control_plane_zero_trust(client, admin_hdr),
                "tier5_resources_bundles": bench_tier5_resources_bundles(client, admin_hdr),
            },
        }
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUT_PATH.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        print(f"\nWrote {OUT_PATH.relative_to(ROOT)} ({OUT_PATH.stat().st_size:,} B)")
        if client is not None:
            up = client.post("/api/data/v1/benchmarks/system", headers=admin_hdr, json=doc)
            print(f"Uploaded to /api/data/v1/benchmarks/system -> HTTP {up.status_code}")
    finally:
        if client is not None:
            client.close()


if __name__ == "__main__":
    main()
