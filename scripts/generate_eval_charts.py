"""Generate reproducible 300-DPI Matplotlib evaluation plots from ``docs/evidence/system_benchmarks.json``.

Zero live network access: reads only committed machine-readable JSON evidence.
Outputs:
  - docs/assets/eval_systems_overview.png
  - docs/assets/eval_compare_scaling.png
  - docs/assets/eval_quant_kernels.png
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BENCH_PATH = ROOT / "docs" / "evidence" / "system_benchmarks.json"
ASSETS_DIR = ROOT / "docs" / "assets"

# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"
C_SKY = "#56B4E9"
C_GREEN = "#009E73"
C_ORANGE = "#E69F00"
C_VERM = "#D55E00"
C_PURPLE = "#CC79A7"
C_GREY = "#64748B"
C_DARK = "#1E293B"


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.0,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.6,
            "grid.linestyle": "--",
            "axes.axisbelow": True,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 8.0,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#E2E8F0",
            "figure.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "savefig.dpi": 300,
        }
    )


def plot_systems_overview(data: dict[str, Any]) -> Path:
    t1 = data["tiers"]["tier1_ingest_snapshot"]
    t2 = data["tiers"]["tier2_data_hub_compare"]
    t4 = data["tiers"]["tier4_control_plane_zero_trust"]
    t5 = data["tiers"]["tier5_resources_bundles"]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.7), constrained_layout=True)

    # Panel A: Key API / UI Latency Percentiles vs SLA Budgets
    ax = axes[0]
    labels = [
        "Gateway auth\n(viewer)",
        "Gateway auth\n(admin)",
        "Compare summary\n(8 mod, warm)",
        "Slider 3-call\n(8 mod, warm)",
        "Terminal 4-view\n(scrubber warm)",
    ]
    warm_8 = t2["slider_scaling"][-1]["slider_warm"]
    sum_8 = t2["slider_scaling"][-1]["summary_warm"]
    term = t2["terminal_4view_warm"]
    p50s = [
        t4["gateway_auth_ms"]["viewer"]["p50_ms"],
        t4["gateway_auth_ms"]["admin"]["p50_ms"],
        sum_8["p50_ms"],
        warm_8["p50_ms"],
        term["p50_ms"],
    ]
    p95s = [
        t4["gateway_auth_ms"]["viewer"]["p95_ms"],
        t4["gateway_auth_ms"]["admin"]["p95_ms"],
        sum_8["p95_ms"],
        warm_8["p95_ms"],
        term["p95_ms"],
    ]
    y = np.arange(len(labels))
    h = 0.34
    b1 = ax.barh(y - h / 2, p50s, height=h, color=C_SKY, label="p50 (ms)")
    b2 = ax.barh(y + h / 2, p95s, height=h, color=C_BLUE, label="p95 (ms)")
    ax.axvline(200, color=C_ORANGE, linestyle=":", linewidth=1.3, label="Slider budget (200 ms)")
    ax.axvline(300, color=C_VERM, linestyle="--", linewidth=1.1, label="Terminal budget (300 ms)")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Latency (ms)")
    ax.set_title("A. Live API & UI Latency Percentiles")
    xmax = max(max(p95s) * 1.28, 330)
    ax.set_xlim(0, xmax)
    for rect in b1:
        val = rect.get_width()
        ax.text(val + xmax * 0.012, rect.get_y() + rect.get_height() / 2, f"{val:.1f}", va="center", fontsize=7.0)
    for rect in b2:
        val = rect.get_width()
        ax.text(
            val + xmax * 0.012,
            rect.get_y() + rect.get_height() / 2,
            f"{val:.1f}",
            va="center",
            fontsize=7.0,
            fontweight="bold",
        )
    ax.legend(loc="lower right", fontsize=7.2)

    # Panel B: Ingest & Snapshot Bundle Throughput
    ax = axes[1]
    ing_labels = ["Ingest\n(clean 100k)", "Ingest\n(1% faulted)", "Bundle\nimport"]
    mibs = [
        t1["ingest_clean"]["mib_per_sec"],
        t1["ingest_faulted"]["mib_per_sec"],
        t1["bundle_import"]["mib_per_sec"],
    ]
    colors_b = [C_GREEN, C_ORANGE, C_BLUE]
    bars = ax.bar(ing_labels, mibs, width=0.58, color=colors_b)
    ax.set_ylabel("Throughput (MiB/s)")
    ax.set_title("B. Ingest & Snapshot Bundle Throughput")
    ym = max(mibs) * 1.28 if mibs else 1.0
    ax.set_ylim(0, ym)
    sub_notes = [
        f"{t1['ingest_clean']['rows_per_sec']:,.0f} rows/s",
        f"{t1['ingest_faulted']['rows_per_sec']:,.0f} rows/s",
        f"{t1['bundle_import']['p50_ms']:.0f} ms / {t1['bundle_export']['size_mib']:.1f} MiB",
    ]
    for rect, note in zip(bars, sub_notes, strict=True):
        v = rect.get_height()
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            v + ym * 0.025,
            f"{v:.1f} MiB/s\n({note})",
            ha="center",
            va="bottom",
            fontsize=7.3,
        )

    # Panel C: Container RAM Footprint by Zero-Trust Zone (Idle vs Peak)
    ax = axes[2]
    containers = t5["containers"]
    zone_order = ["qsp_edge", "qsp_compute", "qsp_ingest", "qsp_egress", "none"]
    zone_label = {
        "qsp_edge": "edge\n(gateway)",
        "qsp_compute": "compute\n(core+strats)",
        "qsp_ingest": "ingest\n(simulator)",
        "qsp_egress": "egress+cmp\n(rnd-alpha)",
        "none": "no_network\n(sandbox)",
    }
    idle_z = {z: 0.0 for z in zone_order}
    peak_z = {z: 0.0 for z in zone_order}
    for c in containers:
        z = c["zone"] if c["zone"] in idle_z else "qsp_compute"
        idle_z[z] += float(c["idle_mem_mib"])
        peak_z[z] += float(c["peak_mem_mib"])
    zx = np.arange(len(zone_order))
    hw = 0.35
    ax.bar(zx - hw / 2, [idle_z[z] for z in zone_order], width=hw, color=C_SKY, label="Idle (MiB)")
    b_p = ax.bar(zx + hw / 2, [peak_z[z] for z in zone_order], width=hw, color=C_PURPLE, label="Peak run (MiB)")
    ax.set_xticks(zx, [zone_label[z] for z in zone_order])
    ax.set_ylabel("Memory Footprint (MiB)")
    total_idle_g = t5["totals"]["idle_mem_gib"]
    total_peak_g = t5["totals"]["peak_mem_gib"]
    ax.set_title(f"C. Container RAM by Zone ({total_idle_g:.2f} / {total_peak_g:.2f} GiB)")
    yp = max(max(peak_z.values()), 100.0) * 1.24
    ax.set_ylim(0, yp)
    for rect in b_p:
        v = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, v + yp * 0.02, f"{v:.0f}", ha="center", va="bottom", fontsize=7.0)
    ax.legend(loc="upper right", fontsize=7.4)

    env = data["environment"]
    fig.suptitle(
        f"QSP Whole-System Performance Overview  ·  {env['cpu_cores']} vCPU · {env['host_ram_gib']} GiB RAM · "
        f"Docker {env['docker_version']} · Snapshot {env['snapshot_hash'][:12]} [MEAS]",
        fontsize=11.2,
        fontweight="bold",
        color=C_DARK,
    )
    out = ASSETS_DIR / "eval_systems_overview.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_compare_scaling(data: dict[str, Any]) -> Path:
    t2 = data["tiers"]["tier2_data_hub_compare"]
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.5), constrained_layout=True)

    # Panel A: Cold vs Warm Slider 3-call Round-Trip Scaling (1 -> 8 modules)
    ax = axes[0]
    sc = t2["slider_scaling"]
    mods = [row["modules"] for row in sc]
    c_p50 = [row["slider_cold"]["p50_ms"] for row in sc]
    c_p95 = [row["slider_cold"]["p95_ms"] for row in sc]
    w_p50 = [row["slider_warm"]["p50_ms"] for row in sc]
    w_p95 = [row["slider_warm"]["p95_ms"] for row in sc]
    w_p99 = [row["slider_warm"]["p99_ms"] for row in sc]

    ax.plot(mods, c_p95, marker="s", linewidth=2.0, color=C_VERM, label="Cold cache p95")
    ax.plot(mods, c_p50, marker="s", linewidth=1.4, linestyle="--", color=C_ORANGE, label="Cold cache p50")
    ax.plot(mods, w_p95, marker="o", linewidth=2.0, color=C_BLUE, label="Warm cache p95")
    ax.plot(mods, w_p50, marker="o", linewidth=1.4, linestyle="--", color=C_GREEN, label="Warm cache p50")
    ax.fill_between(mods, w_p50, w_p99, color=C_SKY, alpha=0.18, label="Warm p50–p99 band")
    ax.axhline(200, color=C_DARK, linestyle=":", linewidth=1.3, label="Interactive budget (200 ms)")
    ax.set_xticks(mods)
    ax.set_xlabel("Active Strategy / Meta Modules")
    ax.set_ylabel("3-Call Slider Round-Trip (ms)")
    ax.set_title("A. Compare-Engine Slider Scaling (Cold vs Warm)")
    ax.set_ylim(0, max(max(c_p95), 240) * 1.16)
    for m, v_c, v_w in zip(mods, c_p95, w_p95, strict=True):
        ax.annotate(
            f"{v_c:.0f}", (m, v_c), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.2, color=C_VERM
        )
        dy_w = -16 if m in (2, 6) else (-16 if abs(v_c - v_w) < 12 else -13)
        dx_w = 10 if m == 2 else (-10 if m == 6 else 0)
        ax.annotate(
            f"{v_w:.0f}",
            (m, v_w),
            textcoords="offset points",
            xytext=(dx_w, dy_w),
            ha="center",
            fontsize=7.2,
            color=C_BLUE,
        )
    ax.legend(loc="upper left", fontsize=7.4)

    # Panel B: DuckDB Bitemporal Point-in-Time Query Scaling
    ax = axes[1]
    bq = t2["duckdb_bitemporal_scaling"]
    rows_k = [r["rows"] / 1000.0 for r in bq]
    b_p50 = [r["p50_ms"] for r in bq]
    b_p95 = [r["p95_ms"] for r in bq]
    b_p99 = [r["p99_ms"] for r in bq]
    x = np.arange(len(rows_k))
    w = 0.25
    ax.bar(x - w, b_p50, width=w, color=C_GREEN, label="p50")
    ax.bar(x, b_p95, width=w, color=C_BLUE, label="p95")
    ax.bar(x + w, b_p99, width=w, color=C_ORANGE, label="p99")
    ax.set_xticks(x, [f"{int(rk)}k rows" for rk in rows_k])
    ax.set_xlabel("Partition Size (Bitemporal Rows)")
    ax.set_ylabel("Query Latency (ms)")
    ax.set_title("B. DuckDB Bitemporal Point-in-Time Query")
    yb = max(b_p99) * 1.24 if b_p99 else 10.0
    ax.set_ylim(0, yb)
    for xi, v in zip(x, b_p95, strict=True):
        ax.text(xi, v + yb * 0.02, f"{v:.1f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.8)

    fig.suptitle(
        "QSP Data-Hub & Compare-Engine Scaling (DuckDB + NumPy Write-Once Frame Cache) [MEAS]",
        fontsize=11.0,
        fontweight="bold",
        color=C_DARK,
    )
    out = ASSETS_DIR / "eval_compare_scaling.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_quant_kernels(data: dict[str, Any]) -> Path:
    t3 = data["tiers"]["tier3_quant_kernels"]
    t4 = data["tiers"]["tier4_control_plane_zero_trust"]

    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.7), constrained_layout=True)

    # Panel A: Backtest, CSCV, GARCH & DSP/RMT Kernel Timings
    ax = axes[0]
    k_items = [
        ("Backtest (10×2520)", t3["backtest_ms"]["10"]["p50_ms"], C_SKY),
        ("Backtest (200×2520)", t3["backtest_ms"]["200"]["p50_ms"], C_BLUE),
        ("Backtest (500×2520)", t3["backtest_ms"]["500"]["p50_ms"], C_BLUE),
        ("CSCV/PBO (12,870 splits)", t3["cscv_12870_splits"]["p50_ms"], C_GREEN),
        ("GARCH(1,1)-t MLE (500d)", t3["garch_mle_500d"]["p50_ms"], C_VERM),
        ("Kalman 2-state (200×2520)", t3["dsp_rmt"]["kalman_200x2520"]["p50_ms"], C_PURPLE),
        ("IIR sosfilt (200×2520)", t3["dsp_rmt"]["iir_sosfilt_200x2520"]["p50_ms"], C_PURPLE),
        ("MODWT db2 (200×2520)", t3["dsp_rmt"]["modwt_db2_200x2520"]["p50_ms"], C_PURPLE),
        ("MP-RMT cov (200×2520)", t3["dsp_rmt"]["rmt_cov_200x2520"]["p50_ms"], C_ORANGE),
    ]
    y = np.arange(len(k_items))
    vals = [x[1] for x in k_items]
    bars = ax.barh(y, vals, color=[x[2] for x in k_items], height=0.62)
    ax.set_yticks(y, [x[0] for x in k_items])
    ax.invert_yaxis()
    ax.set_xlabel("Median Wall Time p50 (ms, single-thread BLAS)")
    ax.set_title("A. Core Quant & Causal DSP Kernels")
    xm = max(vals) * 1.28 if vals else 10.0
    ax.set_xlim(0, xm)
    for rect in bars:
        v = rect.get_width()
        ax.text(v + xm * 0.015, rect.get_y() + rect.get_height() / 2, f"{v:.1f} ms", va="center", fontsize=7.1)

    # Panel B: 5 Portfolio Optimizers across N = 10..100 assets
    ax = axes[1]
    opt = t3["optimizers_ms"]
    ns = [int(k) for k in opt["asset_counts"]]
    opt_series = [
        ("min_variance", "Min-Var", C_SKY, "o"),
        ("markowitz", "Markowitz", C_GREEN, "s"),
        ("max_sharpe", "Max-Sharpe", C_BLUE, "^"),
        ("erc", "ERC (Spinu)", C_ORANGE, "D"),
        ("black_litterman", "Black-Litterman", C_VERM, "P"),
    ]
    for key, label, col, mk in opt_series:
        ys = [opt["methods"][key][str(n)]["p50_ms"] for n in ns]
        ax.plot(ns, ys, marker=mk, linewidth=1.8, color=col, label=label)
    ax.set_xticks(ns)
    ax.set_xlabel("Number of Assets (N)")
    ax.set_ylabel("Median Solve Time p50 (ms)")
    ax.set_title("B. Five Portfolio Optimizers Scaling")
    ax.set_yscale("log")
    ax.legend(loc="upper left", fontsize=7.3)

    # Panel C: ELK.js Layout Worker Scaling (4 -> 40 modules)
    ax = axes[2]
    elk_rows = t4["elk_layout_scaling"]
    en = [r["modules"] for r in elk_rows]
    ep = [r["physical_ms"] for r in elk_rows]
    el = [r["logical_ms"] for r in elk_rows]
    ax.plot(en, ep, marker="o", linewidth=2.0, color=C_BLUE, label="Physical (Docker zones)")
    ax.plot(en, el, marker="s", linewidth=2.0, color=C_GREEN, label="Logical (Capability DAG)")
    ax.set_xticks(en)
    ax.set_xlabel("Topology Size (Modules)")
    ax.set_ylabel("ELK.js Layout Time (ms)")
    ax.set_title("C. Network Map v2 ELK.js Layout Scaling")
    ax.set_ylim(0, max(max(ep), 100.0) * 1.25)
    for n_val, v in zip(en, ep, strict=True):
        ax.annotate(
            f"{v:.0f}", (n_val, v), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.3, color=C_BLUE
        )
    ax.legend(loc="upper left", fontsize=7.6)

    fig.suptitle(
        "QSP Quant Compute Kernels, Optimizers & ELK.js Layout Complexity [MEAS]",
        fontsize=11.0,
        fontweight="bold",
        color=C_DARK,
    )
    out = ASSETS_DIR / "eval_quant_kernels.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def main() -> None:
    _setup_style()
    data = json.loads(BENCH_PATH.read_text(encoding="utf-8"))
    paths = [
        plot_systems_overview(data),
        plot_compare_scaling(data),
        plot_quant_kernels(data),
    ]
    for p in paths:
        print(f"wrote {p.relative_to(ROOT)} ({p.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
