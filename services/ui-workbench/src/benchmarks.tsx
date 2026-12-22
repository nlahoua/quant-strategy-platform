// Lazy-loaded 5-Tier System Performance Benchmarks View (M11, PLAN.md §11.1).
// Renders machine-readable evidence from GET /api/data/v1/benchmarks/system strictly in
// orthogonal 2D layout (zero 3D tilt on tables or bars per GEMINI.md §5).

import { useEffect, useState } from "preact/hooks";
import { api, type BenchPercentile, type SystemBenchmarksDoc } from "./api";

// ---- Pure helper functions (unit-tested in benchmarks.test.ts) ----------------------------------------

export function fmtMs(value: number | null | undefined, digits = 1): string {
  if (value == null || !Number.isFinite(value)) return "—";
  if (value >= 1000) return `${(value / 1000).toFixed(2)} s`;
  return `${value.toFixed(digits)} ms`;
}

export function fmtBytesKiB(bytes: number | null | undefined): string {
  if (bytes == null || !Number.isFinite(bytes)) return "—";
  return `${(bytes / 1024).toFixed(1)} KiB`;
}

export function fmtThroughput(rowsPerSec: number | null | undefined, mibPerSec?: number | null): string {
  if (rowsPerSec == null || !Number.isFinite(rowsPerSec)) return "—";
  const r = `${Math.round(rowsPerSec).toLocaleString("en-US")} rows/s`;
  if (mibPerSec != null && Number.isFinite(mibPerSec)) return `${r} (${mibPerSec.toFixed(1)} MiB/s)`;
  return r;
}

export function budgetPct(value: number | null | undefined, budget: number): number {
  if (value == null || !Number.isFinite(value) || budget <= 0) return 0;
  return Math.max(0, Math.min(100, (value / budget) * 100));
}

function MeterBar(props: { value: number; budget: number; label: string; valueText: string }) {
  const pct = budgetPct(props.value, props.budget);
  const ok = props.value <= props.budget;
  return (
    <div class="bm-meter">
      <div class="bm-meter-head">
        <span>{props.label}</span>
        <b class={ok ? "up-txt" : "down-txt"}>{props.valueText}</b>
      </div>
      <div class="bm-meter-track" role="progressbar" aria-valuenow={Math.round(pct)} aria-valuemin={0} aria-valuemax={100}>
        <div class={`bm-meter-fill ${ok ? "ok" : "over"}`} style={{ width: `${Math.min(pct, 100)}%` }} />
      </div>
    </div>
  );
}

function PctCells(props: { p?: BenchPercentile | null }) {
  const p = props.p;
  if (!p) {
    return (
      <>
        <td class="n">—</td>
        <td class="n">—</td>
        <td class="n">—</td>
      </>
    );
  }
  return (
    <>
      <td class="n">{fmtMs(p.p50_ms)}</td>
      <td class="n"><b>{fmtMs(p.p95_ms)}</b></td>
      <td class="n sub">{fmtMs(p.p99_ms)}</td>
    </>
  );
}

export default function SystemBenchmarks() {
  const [doc, setDoc] = useState<SystemBenchmarksDoc | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    api
      .systemBenchmarks()
      .then((res) => {
        if (!alive) return;
        setDoc(res);
        setErr(null);
      })
      .catch((e: any) => {
        if (!alive) return;
        setErr(e?.message ?? "System benchmarks unavailable");
      });
    return () => {
      alive = false;
    };
  }, []);

  if (err && !doc) return <div class="banner">{err}</div>;
  if (!doc) return <div class="card"><div class="empty">Loading 5-tier system benchmarks…</div></div>;

  const env = doc.environment;
  const cal = doc.calibration_full;
  const t1 = doc.tiers.tier1_ingest_snapshot;
  const t2 = doc.tiers.tier2_data_hub_compare;
  const t3 = doc.tiers.tier3_quant_kernels;
  const t4 = doc.tiers.tier4_control_plane_zero_trust;
  const t5 = doc.tiers.tier5_resources_bundles;
  const lastSlider = t2.slider_scaling[t2.slider_scaling.length - 1];
  const optNs = t3.optimizers_ms.asset_counts;

  return (
    <div class="bm-shell">
      <section class="card wide bm-env-bar">
        <div class="card-head">
          <div>
            <h2>5-Tier Whole-System Performance Benchmarks <span class="badge badge-simulated">[MEAS]</span></h2>
            <span class="sub">
              {env.cpu_cores} vCPU · {env.host_ram_gib.toFixed(1)} GiB RAM · Docker {env.docker_version} ·
              DuckDB {env.duckdb_version} · Python {env.python_version} · snapshot <code>{env.snapshot_hash.slice(0, 12)}</code>
            </span>
          </div>
          <span class="sub">
            source: <code>docs/evidence/system_benchmarks.json</code> · BLAS threads={env.blas_threads}
          </span>
        </div>

        <div class="banner warn" style={{ marginTop: 8, marginBottom: 4, fontSize: "12px", borderLeftColor: "var(--accent)" }}>
          <b>Scope note:</b> This report comes from the deterministic <b>{t5.totals.container_count}-container CI reference suite</b> (<code>docs/evidence/system_benchmarks.json</code>). Live runtime telemetry for all active containers (e.g. 34 online-mode services) is shown in <a href="#/map">#/map</a> above.
        </div>

        <div class="kpi-strip bm-kpi-ribbon">
          <div class="stat-tile">
            <div class="sub">Stack RAM (Idle / Peak)</div>
            <div class="stat-val">{t5.totals.idle_mem_gib.toFixed(2)} / {t5.totals.peak_mem_gib.toFixed(2)} GiB</div>
            <div class="sub">budget &lt; {t5.totals.budget_gib.toFixed(1)} GiB ({t5.totals.container_count} containers)</div>
          </div>
          <div class="stat-tile">
            <div class="sub">{lastSlider?.modules ?? 8}-Module Warm Slider p95</div>
            <div class="stat-val">{fmtMs(lastSlider?.slider_warm.p95_ms)}</div>
            <div class="sub">summary {fmtMs(lastSlider?.summary_warm.p95_ms)} · budget 200 ms</div>
          </div>
          <div class="stat-tile">
            <div class="sub">4-View Terminal Scrubber p95</div>
            <div class="stat-val">{fmtMs(t2.terminal_4view_warm?.p95_ms)}</div>
            <div class="sub">p50 {fmtMs(t2.terminal_4view_warm?.p50_ms)} · budget 300 ms</div>
          </div>
          <div class="stat-tile">
            <div class="sub">Main Bundle Gzip</div>
            <div class="stat-val">{fmtBytesKiB(t5.bundles.main_gzip_bytes)}</div>
            <div class="sub">budget &lt; {fmtBytesKiB(t5.bundles.main_budget_bytes)}</div>
          </div>
          <div class="stat-tile">
            <div class="sub">DSR Null Calibration (n={cal?.n ?? 0})</div>
            <div class="stat-val">{cal ? `${(cal.null_green_rate * 100).toFixed(2)}%` : "—"}</div>
            <div class="sub">
              {cal
                ? `best-of-20 ${(cal.best_of_green_uncorrected * 100).toFixed(1)}% → ${(cal.best_of_green_dsr * 100).toFixed(2)}%`
                : "not recorded"}
            </div>
          </div>
        </div>
      </section>

      <div class="bm-grid">
        {/* Tier 1 */}
        <section class="card">
          <div class="card-head">
            <h2>Tier 1 · Ingest &amp; Snapshot Bundles</h2>
            <span class="sub">100,000-row Arrow batches</span>
          </div>
          <div class="table-wrap">
            <table class="mini full">
              <thead>
                <tr>
                  <th>Operation</th>
                  <th class="n">Throughput / Size</th>
                  <th class="n">p50</th>
                  <th class="n">p95</th>
                  <th class="n">p99</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>Ingest (clean)</td>
                  <td class="n">{fmtThroughput(t1.ingest_clean.rows_per_sec, t1.ingest_clean.mib_per_sec)}</td>
                  <PctCells p={t1.ingest_clean} />
                </tr>
                <tr>
                  <td>Ingest (1% faulted, {t1.ingest_faulted.quarantined_rows} quar.)</td>
                  <td class="n">{fmtThroughput(t1.ingest_faulted.rows_per_sec, t1.ingest_faulted.mib_per_sec)}</td>
                  <PctCells p={t1.ingest_faulted} />
                </tr>
                <tr>
                  <td>Snapshot commit (Merkle)</td>
                  <td class="n sub">overhead {t1.quarantine_overhead_pct >= 0 ? "+" : ""}{t1.quarantine_overhead_pct.toFixed(1)}%</td>
                  <PctCells p={t1.snapshot_commit} />
                </tr>
                <tr>
                  <td>Bundle export</td>
                  <td class="n">{t1.bundle_export.size_mib.toFixed(2)} MiB</td>
                  <PctCells p={t1.bundle_export} />
                </tr>
                <tr>
                  <td>Bundle import (Merkle verified)</td>
                  <td class="n">{t1.bundle_import.mib_per_sec.toFixed(1)} MiB/s</td>
                  <PctCells p={t1.bundle_import} />
                </tr>
              </tbody>
            </table>
          </div>
        </section>

        {/* Tier 2 */}
        <section class="card">
          <div class="card-head">
            <h2>Tier 2 · Data-Hub &amp; Compare-Engine Scaling</h2>
            <span class="sub">cold vs. warm cache · DuckDB bitemporal</span>
          </div>
          <div class="table-wrap">
            <table class="mini full">
              <thead>
                <tr>
                  <th>Active Modules</th>
                  <th class="n">Summary Warm p95</th>
                  <th class="n">3-Call Cold p95</th>
                  <th class="n">3-Call Warm p50</th>
                  <th class="n">3-Call Warm p95</th>
                  <th class="n">p99</th>
                </tr>
              </thead>
              <tbody>
                {t2.slider_scaling.map((row) => (
                  <tr key={row.modules}>
                    <td><b>{row.modules}</b> module{row.modules > 1 ? "s" : ""}</td>
                    <td class="n">{fmtMs(row.summary_warm.p95_ms)}</td>
                    <td class="n">{fmtMs(row.slider_cold.p95_ms)}</td>
                    <td class="n">{fmtMs(row.slider_warm.p50_ms)}</td>
                    <td class={`n ${row.slider_warm.p95_ms <= 200 ? "up-txt" : ""}`}><b>{fmtMs(row.slider_warm.p95_ms)}</b></td>
                    <td class="n sub">{fmtMs(row.slider_warm.p99_ms)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div class="sub" style={{ marginTop: "8px", marginBottom: "4px" }}>DuckDB Bitemporal Point-in-Time Query (ZSTD Parquet)</div>
          <div class="table-wrap">
            <table class="mini full">
              <thead>
                <tr>
                  <th>Rows</th>
                  <th class="n">p50</th>
                  <th class="n">p95</th>
                  <th class="n">p99</th>
                </tr>
              </thead>
              <tbody>
                {t2.duckdb_bitemporal_scaling.map((r) => (
                  <tr key={r.rows}>
                    <td>{r.rows.toLocaleString("en-US")}</td>
                    <PctCells p={r} />
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        {/* Tier 3 */}
        <section class="card">
          <div class="card-head">
            <h2>Tier 3 · Quant &amp; Causal DSP Compute Kernels</h2>
            <span class="sub">single-thread BLAS</span>
          </div>
          <div class="table-wrap">
            <table class="mini full">
              <thead>
                <tr>
                  <th>Kernel</th>
                  <th class="n">p50</th>
                  <th class="n">p95</th>
                  <th class="n">p99</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(t3.backtest_ms).map(([nA, st]) => (
                  <tr key={`bt-${nA}`}>
                    <td>Backtest + √Impact ({nA}×2,520)</td>
                    <PctCells p={st} />
                  </tr>
                ))}
                <tr>
                  <td>GARCH(1,1)-t MLE (500 bars)</td>
                  <PctCells p={t3.garch_mle_500d} />
                </tr>
                <tr>
                  <td>CSCV / PBO (12,870 splits)</td>
                  <PctCells p={t3.cscv_12870_splits} />
                </tr>
                <tr>
                  <td>Kalman 2-state (200×2,520)</td>
                  <PctCells p={t3.dsp_rmt.kalman_200x2520} />
                </tr>
                <tr>
                  <td>IIR Butterworth sosfilt (200×2,520)</td>
                  <PctCells p={t3.dsp_rmt.iir_sosfilt_200x2520} />
                </tr>
                <tr>
                  <td>MODWT db2 (200×2,520)</td>
                  <PctCells p={t3.dsp_rmt.modwt_db2_200x2520} />
                </tr>
                <tr>
                  <td>Marchenko–Pastur RMT cov (200×2,520)</td>
                  <PctCells p={t3.dsp_rmt.rmt_cov_200x2520} />
                </tr>
              </tbody>
            </table>
          </div>
          <div class="sub" style={{ marginTop: "8px", marginBottom: "4px" }}>Five Portfolio Optimizers (p50 ms)</div>
          <div class="table-wrap">
            <table class="mini full">
              <thead>
                <tr>
                  <th>Optimizer</th>
                  {optNs.map((n) => <th key={n} class="n">N={n}</th>)}
                </tr>
              </thead>
              <tbody>
                {Object.entries(t3.optimizers_ms.methods).map(([mName, byN]) => (
                  <tr key={mName}>
                    <td><code>{mName}</code></td>
                    {optNs.map((n) => <td key={n} class="n">{fmtMs(byN[String(n)]?.p50_ms)}</td>)}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        {/* Tier 4 */}
        <section class="card">
          <div class="card-head">
            <h2>Tier 4 · Control-Plane, Hot-Plug &amp; ELK.js</h2>
            <span class="sub">zero-socket lifecycle &amp; layout determinism</span>
          </div>
          <div class="table-wrap">
            <table class="mini full">
              <thead>
                <tr>
                  <th>Probe / Lifecycle Metric</th>
                  <th class="n">p50 / Value</th>
                  <th class="n">p95</th>
                  <th class="n">p99</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>Gateway auth_request (viewer)</td>
                  <PctCells p={t4.gateway_auth_ms?.viewer} />
                </tr>
                <tr>
                  <td>Gateway auth_request (admin)</td>
                  <PctCells p={t4.gateway_auth_ms?.admin} />
                </tr>
                <tr>
                  <td>Hot-plug register (<code>news-flow</code>)</td>
                  <td class="n"><b>{t4.hotplug_lifecycle?.register_total_s?.toFixed(2) ?? "—"} s</b></td>
                  <td class="n sub">SD {t4.hotplug_lifecycle?.prometheus_sd_s?.toFixed(2) ?? "—"} s</td>
                  <td class="n sub">probes {t4.hotplug_lifecycle?.isolation_probe_green_s?.toFixed(2) ?? "—"} s</td>
                </tr>
                <tr>
                  <td>Graceful SIGTERM remove</td>
                  <td class="n"><b>{t4.hotplug_lifecycle?.sigterm_remove_s?.toFixed(2) ?? "—"} s</b></td>
                  <td class="n sub" colSpan={2}>SIGKILL expiry ref: {t4.hotplug_lifecycle?.sigkill_lease_expiry_s_ref ?? 15.6} s (TTL 15 s)</td>
                </tr>
              </tbody>
            </table>
          </div>
          <div class="sub" style={{ marginTop: "8px", marginBottom: "4px" }}>ELK.js Map Layout Scaling (0 rule violations, deterministic)</div>
          <div class="table-wrap">
            <table class="mini full">
              <thead>
                <tr>
                  <th>Modules</th>
                  <th class="n">Physical</th>
                  <th class="n">Logical</th>
                  <th class="n">Violations</th>
                  <th>Det.</th>
                </tr>
              </thead>
              <tbody>
                {t4.elk_layout_scaling.map((r) => (
                  <tr key={r.modules}>
                    <td><b>{r.modules}</b></td>
                    <td class="n">{fmtMs(r.physical_ms)}</td>
                    <td class="n">{fmtMs(r.logical_ms)}</td>
                    <td class="n">{r.physical_violations + r.logical_violations}</td>
                    <td>{r.deterministic ? "✓" : "✕"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        {/* Tier 5 */}
        <section class="card wide">
          <div class="card-head">
            <h2>Tier 5 · Bundle Budgets &amp; Container Resource Footprint</h2>
            <span class="sub">gzip-9 production assets · docker stats idle vs. peak run</span>
          </div>
          <div class="bm-meters">
            <MeterBar
              value={t5.bundles.main_gzip_bytes}
              budget={t5.bundles.main_budget_bytes}
              label="Main index-*.js (gzip)"
              valueText={`${fmtBytesKiB(t5.bundles.main_gzip_bytes)} / ${fmtBytesKiB(t5.bundles.main_budget_bytes)}`}
            />
            <MeterBar
              value={t5.bundles.layout_worker_gzip_bytes}
              budget={t5.bundles.layout_worker_budget_bytes}
              label="layout.worker-*.js (gzip, lazy)"
              valueText={`${fmtBytesKiB(t5.bundles.layout_worker_gzip_bytes)} / ${fmtBytesKiB(t5.bundles.layout_worker_budget_bytes)}`}
            />
            <MeterBar
              value={t5.bundles.stage3d_gzip_bytes}
              budget={t5.bundles.stage3d_budget_bytes}
              label="stage3d-*.js (gzip, lazy)"
              valueText={`${fmtBytesKiB(t5.bundles.stage3d_gzip_bytes)} / ${fmtBytesKiB(t5.bundles.stage3d_budget_bytes)}`}
            />
            <MeterBar
              value={t5.totals.peak_mem_gib}
              budget={t5.totals.budget_gib}
              label="Total Stack Peak RAM"
              valueText={`${t5.totals.peak_mem_gib.toFixed(2)} GiB / ${t5.totals.budget_gib.toFixed(1)} GiB`}
            />
          </div>
          <div class="table-wrap" style={{ marginTop: "10px" }}>
            <table class="mini full">
              <thead>
                <tr>
                  <th>Container</th>
                  <th>Zero-Trust Zone</th>
                  <th class="n">Idle RAM</th>
                  <th class="n">Peak RAM</th>
                  <th class="n">Limit</th>
                  <th class="n">Idle CPU</th>
                  <th class="n">Peak CPU</th>
                </tr>
              </thead>
              <tbody>
                {t5.containers.map((c) => (
                  <tr key={c.name}>
                    <td><code>{c.name}</code></td>
                    <td><span class="chip">{c.zone}</span></td>
                    <td class="n">{c.idle_mem_mib.toFixed(1)} MiB</td>
                    <td class="n"><b>{c.peak_mem_mib.toFixed(1)} MiB</b></td>
                    <td class="n sub">{c.mem_limit_mib > 0 ? `${c.mem_limit_mib.toFixed(0)} MiB` : "—"}</td>
                    <td class="n sub">{c.idle_cpu_pct.toFixed(1)}%</td>
                    <td class="n">{c.peak_cpu_pct.toFixed(1)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </div>
    </div>
  );
}
