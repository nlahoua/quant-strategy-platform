// Architecture & Network Map v2 (PLAN 3.17) – live, without a Docker socket.
//
// Source: GET /api/control/v1/topology (registry, manifests, heartbeats, probes, core health, the host-side
// shadow-container report of `qsp doctor`). Geometry: src/map (model → ELK layout in a worker → checked →
// SVG). The layout is recomputed only when the structure changes (a module comes or goes); TTL rings and
// status seals update every 250 ms from the latest topology. Status is never colour alone: icon + text.

import { useEffect, useMemo, useRef, useState } from "preact/hooks";
import { topologyApi, type CoreNode, type TopoModule, type Topology } from "./api";
import { checkLayout } from "./map/check";
import { layoutInWorker } from "./map/client";
import { exportPng, exportSvg, standaloneSvg } from "./map/export";
import { focusOf } from "./map/focus";
import type { MapLayout } from "./map/layout";
import { buildLogical, buildPhysical, type EdgeStyle, type MapGraph, structureKey } from "./map/model";
import { coreStatus, type Layers, MapSvgContent, moduleStatus } from "./map/render";
import { seriesColor, type Theme } from "./theme";

type ViewBox = { x: number; y: number; w: number; h: number };
const LAYER_LABEL: Record<EdgeStyle, string> = {
  egress: "Egress HTTPS",
  ingest: "Raw ingest",
  causal: "Causal as_of",
  gateway: "Gateway HTTP",
  lease: "Show heartbeats",
};

export function NetworkMap(props: { theme: Theme; liveTick: number; compareLatencyMs?: number | null }) {
  const [topo, setTopo] = useState<Topology | null>(null);
  const [fetchedAt, setFetchedAt] = useState(0);
  const [now, setNow] = useState(Date.now());
  const [view, setView] = useState<"physical" | "logical">("physical");
  const [iso, setIso] = useState(false);
  const [asTable, setAsTable] = useState(false);
  const [layers, setLayers] = useState<Layers>({ egress: true, ingest: true, causal: true, gateway: true, lease: true });
  const [focusId, setFocusId] = useState<string | null>(null);
  const [hover, setHover] = useState<{ id: string; x: number; y: number } | null>(null);
  const [vb, setVb] = useState<ViewBox | null>(null);
  const [layouts, setLayouts] = useState<{ physical: MapLayout | null; logical: MapLayout | null }>({
    physical: null,
    logical: null,
  });
  const [layoutInfo, setLayoutInfo] = useState<{ ms: number; violations: number } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const svgRef = useRef<SVGSVGElement>(null);
  const wrapRef = useRef<HTMLDivElement>(null);
  const request = useRef(0);
  const drag = useRef<{ x: number; y: number; box: ViewBox; moved: boolean } | null>(null);

  const refresh = async () => {
    try {
      // `import.meta.env.DEV && …` is statically false in a production build: the demo chunk is not even emitted
      setTopo(import.meta.env.DEV && new URLSearchParams(location.search).has("demo")
        ? (await import("./map/demo")).demoTopology(new URLSearchParams(location.search).get("demo") ?? "m2")
        : await topologyApi.get());
      setFetchedAt(Date.now());
      setError(null);
    } catch (e) {
      setError(String((e as Error).message ?? e));
    }
  };
  useEffect(() => { refresh(); const h = setInterval(refresh, 2000); return () => clearInterval(h); }, []);
  useEffect(() => { refresh(); }, [props.liveTick]);
  useEffect(() => { const h = setInterval(() => setNow(Date.now()), 250); return () => clearInterval(h); }, []);

  const graphs = useMemo(() => (topo ? { physical: buildPhysical(topo), logical: buildLogical(topo) } : null), [topo]);
  const graph: MapGraph | null = graphs ? graphs[view] : null;
  const key = graph ? structureKey(graph) : "";

  const topoKey = graphs ? `${structureKey(graphs.physical)}||${structureKey(graphs.logical)}` : "";
  const layout = layouts[view];

  useEffect(() => {
    if (!graphs) return;
    const id = ++request.current;
    const primary = view;
    const secondary: "physical" | "logical" = view === "physical" ? "logical" : "physical";
    const t0 = performance.now();
    layoutInWorker(graphs[primary])
      .then((l) => {
        if (id !== request.current) return;
        const violations = checkLayout(l);
        if (violations.length) console.warn("network map layout violations", violations);
        setLayoutInfo({ ms: Math.round(performance.now() - t0), violations: violations.length });
        setLayouts((prev) => ({ ...prev, [primary]: l }));
        // Precompute the alternate view in the background worker so switching tabs is instant.
        return layoutInWorker(graphs[secondary]).then((l2) => {
          if (id !== request.current) return;
          setLayouts((prev) => ({ ...prev, [secondary]: l2 }));
        });
      })
      .catch((e) => id === request.current && setError(`layout: ${String((e as Error).message ?? e)}`));
  }, [topoKey]);
  useEffect(() => { setVb(null); setFocusId(null); }, [view]);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") setFocusId(null); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  // wheel zoom around the pointer (non-passive listener, so the page does not scroll)
  useEffect(() => {
    const svg = svgRef.current;
    if (!svg || !layout) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      zoomAt(e.deltaY > 0 ? 1.15 : 1 / 1.15, e.clientX, e.clientY);
    };
    svg.addEventListener("wheel", onWheel, { passive: false });
    return () => svg.removeEventListener("wheel", onWheel);
  });

  if (error && !topo) return <div class="banner">Topology unavailable: {error}</div>;
  if (!topo || !graphs || !graph) return <div class="empty">Loading topology…</div>;
  // Unused single-view structureKey preserved for test compatibility.
  void key;
  const L = layout && layout.view === view ? layout : null;
  const fit: ViewBox | null = L ? { x: 0, y: 0, w: L.width, h: L.height } : null;
  const box = vb ?? fit;

  const toSvg = (cx: number, cy: number) => {
    const svg = svgRef.current!;
    const m = svg.getScreenCTM();
    if (!m) return { x: 0, y: 0 };
    const p = new DOMPoint(cx, cy).matrixTransform(m.inverse());
    return { x: p.x, y: p.y };
  };
  function zoomAt(k: number, cx?: number, cy?: number) {
    if (!box || !fit) return;
    const w = Math.min(fit.w * 2, Math.max(fit.w / 8, box.w * k));
    const kk = w / box.w;
    const c = cx !== undefined && cy !== undefined ? toSvg(cx, cy) : { x: box.x + box.w / 2, y: box.y + box.h / 2 };
    setVb({ x: c.x - (c.x - box.x) * kk, y: c.y - (c.y - box.y) * kk, w, h: box.h * kk });
  }
  const onPointerDown = (e: PointerEvent) => {
    if (!box || e.button !== 0) return;
    drag.current = { x: e.clientX, y: e.clientY, box, moved: false };
  };
  const onPointerMove = (e: PointerEvent) => {
    const d = drag.current;
    const svg = svgRef.current;
    if (!d || !svg) return;
    const scale = svg.getScreenCTM()?.a ?? 1;
    const dx = (e.clientX - d.x) / scale, dy = (e.clientY - d.y) / scale;
    if (!d.moved && Math.hypot(dx, dy) * scale < 4) return;
    if (!d.moved) svg.setPointerCapture(e.pointerId);
    d.moved = true;
    setVb({ ...d.box, x: d.box.x - dx, y: d.box.y - dy });
  };
  const onPointerUp = (e: PointerEvent) => {
    const d = drag.current;
    drag.current = null;
    if (d?.moved) svgRef.current?.releasePointerCapture(e.pointerId);
    else if (d && e.target === svgRef.current) setFocusId(null); // click on empty canvas clears the focus
  };

  const focus = focusId && graph.nodes.some((n) => n.id === focusId) ? focusOf(graph, graphs.logical, focusId) : null;
  const elapsed = (now - fetchedAt) / 1000;
  const grafana = topo.modules.some((m) => m.module_id === "grafana-observability");
  const s = topo.summary;
  const isoGreen = topo.modules.filter((m) => m.isolation.status === "green").length;
  const confPassed = topo.modules.filter((m) => m.conformance.status === "passed").length;
  const onEgress = topo.modules.filter((m) => m.topology.networks.includes("qsp_egress"));
  const allowlisted = onEgress.filter((m) => m.topology.egress?.allow?.length);
  const stamp = topo.generated_at.slice(0, 19).replace(/[:T]/g, "-");

  const doExport = async (kind: "svg" | 2 | 3) => {
    const svg = svgRef.current;
    if (!svg || !L) return;
    setBusy(kind === "svg" ? "SVG" : `PNG ${kind}×`);
    try {
      const text = standaloneSvg(svg, L.width, L.height, getComputedStyle(document.body).getPropertyValue("--surface").trim() || "#fff");
      const name = `qsp-${view}-map-${stamp}`;
      if (kind === "svg") exportSvg(text, name);
      else await exportPng(text, L.width, L.height, kind, name);
    } catch (e) {
      setError(`export: ${String((e as Error).message ?? e)}`);
    } finally {
      setBusy(null);
    }
  };

  const selModule = focusId ? topo.modules.find((m) => m.module_id === focusId) : undefined;
  const selCore = focusId ? topo.core.find((c) => c.name === focusId) : undefined;
  const hovered = hover ? graph.nodes.find((n) => n.id === hover.id) : undefined;

  return (
    <div class={`map-page${iso ? " map-iso" : ""}`}>
      <div class="telemetry-strip" role="region" aria-label="System runtime and telemetry">
        <div class="tele-item">
          <span class="sub">Compare round-trip</span>
          <b>{props.compareLatencyMs != null ? `${props.compareLatencyMs.toFixed(0)} ms` : "–"}</b>
        </div>
        <div class="tele-item">
          <span class="sub">Registered modules</span>
          <b>{s.modules}</b>
        </div>
        <div class="tele-item">
          <span class="sub">Isolation probes green</span>
          <b class={isoGreen === s.modules && s.modules > 0 ? "ok-text" : s.probe_violations > 0 ? "bad-text" : ""}>
            {isoGreen}/{s.modules}
          </b>
        </div>
        <div class="tele-item">
          <span class="sub">Conformance passed</span>
          <b class={confPassed === s.modules && s.modules > 0 ? "ok-text" : s.conformance_failures > 0 ? "bad-text" : ""}>
            {confPassed}/{s.modules}
          </b>
        </div>
        {layoutInfo && (
          <div class="tele-item">
            <span class="sub">Map layout</span>
            <b>{layoutInfo.ms} ms</b>
          </div>
        )}
      </div>
      <div class="map-toolbar">
        <div class="seg" role="tablist" aria-label="Map view">
          <button role="tab" aria-selected={view === "physical"} class={view === "physical" ? "on" : ""} onClick={() => setView("physical")}>Physical</button>
          <button role="tab" aria-selected={view === "logical"} class={view === "logical" ? "on" : ""} onClick={() => setView("logical")}>Logical (capabilities)</button>
        </div>
        <div class="seg" role="group" aria-label="Map projection">
          <button type="button" class={!iso ? "on" : ""} aria-pressed={!iso} disabled={asTable} onClick={() => setIso(false)}>2D</button>
          <button type="button" class={iso ? "on" : ""} aria-pressed={iso} disabled={asTable} onClick={() => setIso(true)}>Iso 3D</button>
        </div>
        <div class="layer-toggles" role="group" aria-label="Edge layers">
          {(Object.keys(LAYER_LABEL) as EdgeStyle[]).map((st) => (
            <label key={st} class={`chk layer-${st}`}>
              <input type="checkbox" checked={layers[st]} disabled={asTable}
                onChange={(e) => setLayers({ ...layers, [st]: (e.target as HTMLInputElement).checked })} />
              <svg width="22" height="8" aria-hidden="true" class={`edge-${st}`}><line x1="0" y1="4" x2="22" y2="4" class="edge-path" /></svg>
              {LAYER_LABEL[st]}
            </label>
          ))}
        </div>
        <div class="zoom" role="group" aria-label="Zoom">
          <button class="ghost" onClick={() => zoomAt(1 / 1.25)} disabled={asTable} aria-label="Zoom in">+</button>
          <button class="ghost" onClick={() => zoomAt(1.25)} disabled={asTable} aria-label="Zoom out">−</button>
          <button class="ghost" onClick={() => setVb(null)} disabled={asTable}>Fit</button>
        </div>
        <div class="zoom" role="group" aria-label="Export">
          <button class="ghost" onClick={() => doExport("svg")} disabled={asTable || !L || !!busy}>SVG</button>
          <button class="ghost" onClick={() => doExport(2)} disabled={asTable || !L || !!busy}>PNG 2×</button>
          <button class="ghost" onClick={() => doExport(3)} disabled={asTable || !L || !!busy}>PNG 3×</button>
        </div>
        <label class="chk"><input type="checkbox" checked={asTable} onChange={(e) => setAsTable((e.target as HTMLInputElement).checked)} /> Table view</label>
        <div class="map-summary">
          <Pill ok label={`${s.modules} modules`} />
          <Pill ok={s.zone_mismatches === 0} label={`${s.zone_mismatches} zone mismatches`} />
          <Pill ok={s.probe_violations === 0} label={`${s.probe_violations} probe violations`} />
          <Pill ok={s.conformance_failures === 0} label={`${s.conformance_failures} contract failures`} />
          <Pill ok={allowlisted.length === onEgress.length}
            label={`${allowlisted.length}/${onEgress.length} egress · ${onEgress.some((m) => m.topology.egress?.enforced_by === "network_stage_2") ? "Network-enforced (Stage 2)" : "SDK-enforced (Stage 1)"}`}
            title="E19: Stage 1 enforces egress.allow inside the SDK HTTP client; Stage 2 adds the opt-in egress proxy overlay on qsp_egress." />
          <Pill ok={topo.shadow.checked_at ? s.shadow_containers === 0 : null} label={topo.shadow.checked_at ? `${s.shadow_containers} shadow containers` : "shadow check: run qsp doctor"}
            title={topo.shadow.checked_at ? `qsp doctor, ${topo.shadow.checked_at}` : "The map cannot see unregistered containers; qsp doctor reconciles from the host."} />
        </div>
      </div>

      {asTable ? <TopologyTable topo={topo} /> : (
        <div class="map-wrap" ref={wrapRef}>
          {!L && <div class="empty map-loading">Computing layout…</div>}
          {L && box && (
            <svg ref={svgRef} viewBox={`${box.x} ${box.y} ${box.w} ${box.h}`} class={`map map-${view}`} role="img"
              aria-label={`${view === "physical" ? "Physical network" : "Capability"} map of the platform`}
              preserveAspectRatio="xMidYMid meet"
              style={{ aspectRatio: `${L.width} / ${L.height}`, maxWidth: `${Math.round(L.width * 1.15)}px`, margin: "0 auto" }}
              onPointerDown={onPointerDown} onPointerMove={onPointerMove} onPointerUp={onPointerUp}>
              <MapSvgContent layout={L} topo={topo} layers={layers} focus={focus} elapsed={elapsed}
                colorOf={(m) => (m.kind === "strategy" || m.kind === "allocator" ? seriesColor(m.module_id, m.ui.color, props.theme) : undefined)}
                onSelect={(id) => setFocusId(id === focusId ? null : id)}
                onHover={(id, ev) => {
                  const r = wrapRef.current?.getBoundingClientRect();
                  setHover(id && ev && r ? { id, x: ev.clientX - r.left, y: ev.clientY - r.top } : null);
                }} />
            </svg>
          )}
          {hover && hovered && !focusId && <HoverTip label={hovered.label} sub={hovered.sub} x={hover.x} y={hover.y} />}
          {(selModule || selCore) && (
            <Inspector module={selModule} core={selCore} topo={topo} elapsed={elapsed} grafana={grafana}
              onFocus={(id) => setFocusId(id)} onClose={() => setFocusId(null)} />
          )}
        </div>
      )}

      <div class="map-foot">
        <Legend />
        <div class="sub">
          {layoutInfo && `ELK layout ${layoutInfo.ms} ms in a worker · ${layoutInfo.violations === 0 ? "✓ all layout rules hold" : `✕ ${layoutInfo.violations} layout rule violations (console)`}`}
          {busy && ` · exporting ${busy}…`}
          {error && topo && <span class="bad-text"> · {error}</span>}
        </div>
        {topo.shadow.containers.length > 0 && (
          <div class="shadow-box">
            <b>✕ Containers the map cannot attribute</b> <span class="sub">(qsp doctor, {topo.shadow.checked_at?.slice(11, 19)} UTC)</span>
            <ul>{topo.shadow.containers.map((c) => <li key={c.name}><code>{c.name}</code> {c.class} on {c.networks.join(", ")}</li>)}</ul>
          </div>
        )}
      </div>
    </div>
  );
}

function Pill(props: { ok: boolean | null; label: string; title?: string }) {
  const cls = props.ok === null ? "pill-pending" : props.ok ? "pill-ok" : "pill-bad";
  return (
    <span class={`pill ${cls}`} title={props.title}>
      <span aria-hidden="true">{props.ok === null ? "…" : props.ok ? "✓" : "✕"}</span> {props.label}
    </span>
  );
}

function HoverTip(props: { label: string; sub: string; x: number; y: number }) {
  return (
    <div class="map-tip" style={{ left: `${props.x + 14}px`, top: `${props.y + 14}px` }}>
      <b>{props.label}</b>
      <div class="sub">{props.sub} · click for details</div>
    </div>
  );
}

function Inspector(props: {
  module?: TopoModule; core?: CoreNode; topo: Topology; elapsed: number; grafana: boolean;
  onFocus: (id: string) => void; onClose: () => void;
}) {
  const { module: m, core: c } = props;
  if (c) {
    const st = coreStatus(c);
    return (
      <aside class="inspector" aria-label={`Details of ${c.name}`}>
        <div class="card-head"><h2>{c.component}</h2><button class="ghost" onClick={props.onClose} aria-label="Close details">✕</button></div>
        <div class="sub"><code>{c.name}</code> · core</div>
        <div class={`seal seal-${st.level}`}>{st.icon} {st.text}</div>
        <p class="sub">{c.detail}</p>
        <h3>Networks</h3>
        <div class="pills">{c.networks.map((n) => <span key={n} class="pill">{n}</span>)}</div>
        {c.listeners && (
          <>
            <h3>Listeners</h3>
            <table class="mini">
              <tbody>
                {c.listeners.map((l) => (
                  <tr key={l.network}><td>{l.network}</td><td><code>{l.address}</code></td><td>{l.scope}{l.paths ? ` (${l.paths.join(", ")})` : ""}</td></tr>
                ))}
              </tbody>
            </table>
          </>
        )}
      </aside>
    );
  }
  if (!m) return null;
  const st = moduleStatus(m);
  const remaining = Math.max(0, m.ttl_remaining - props.elapsed);
  const since = Math.max(0, m.ttl_seconds - remaining);
  const minutes = Math.max(1 / 60, (Date.now() - Date.parse(m.registered_at)) / 60000);
  const rate = m.heartbeats / minutes;
  const egress = m.topology.networks.includes("qsp_egress");
  const passthrough = egress && m.kind !== "source";
  return (
    <aside class="inspector" aria-label={`Details of ${m.module_id}`}>
      <div class="card-head"><h2>{m.ui.label || m.module_id}</h2><button class="ghost" onClick={props.onClose} aria-label="Close details">✕</button></div>
      <div class="sub"><code>{m.module_id}</code> · {m.kind} · v{m.version} · contract {m.contract}</div>
      <div class={`seal seal-${st.level}`}>{st.icon} {st.text}</div>
      {m.description && <p class="sub">{m.description}</p>}

      <h3>Capabilities</h3>
      <div class="cap-rows">
        <div><span class="sub">provides</span> {m.capabilities_provided.length ? m.capabilities_provided.map((x) => <code key={x} class="chip">{x}</code>) : "–"}</div>
        <div><span class="sub">reads</span> {m.capabilities_required.length ? m.capabilities_required.map((x) => <code key={x} class="chip">{x}</code>) : "–"}</div>
      </div>

      <h3>Networks</h3>
      <div class="pills">
        {m.topology.networks.map((n) => <span key={n} class="pill">{n}{passthrough && n === "qsp_egress" ? " · crosses qsp_ingest, no attachment" : ""}</span>)}
      </div>
      <div class="sub">observed from {m.topology.observed_zone ?? "?"} ({m.topology.source_ip ?? "?"}) {m.topology.zone_ok === false ? "✕ mismatch" : "✓ matches"}</div>
      {egress && (
        <div class="egress-box">
          <b>Egress allowlist</b> <span class="pill pill-pending">SDK</span>
          {m.topology.egress?.allow?.length
            ? <ul>{m.topology.egress.allow.map((h) => <li key={h}><code>{h}</code></li>)}</ul>
            : <div class="bad-text">✕ none declared</div>}
          <div class="sub">Enforced by the SDK's HTTP client for every request and redirect (contract 1.2), not by the network.</div>
        </div>
      )}

      <h3>Lease</h3>
      <table class="mini">
        <tbody>
          <tr><td>last heartbeat</td><td>{since.toFixed(1)} s ago</td></tr>
          <tr><td>TTL left</td><td>{remaining.toFixed(1)} s of {m.ttl_seconds} s</td></tr>
          <tr><td>throughput</td><td>{m.heartbeats} heartbeats · {rate.toFixed(1)}/min <span class="sub">(control-plane counter)</span></td></tr>
          <tr><td>contract</td><td>{m.conformance.status === "passed" ? "✓ passed" : m.conformance.status === "failed" ? "✕ failed" : "… pending"}</td></tr>
          <tr><td>probes</td><td>{m.isolation.status === "green" ? "✓ green" : m.isolation.status === "red" ? "✕ red" : "… pending"}{m.isolation.checked_at ? ` · ${m.isolation.checked_at.slice(11, 19)}` : ""}</td></tr>
        </tbody>
      </table>
      {m.isolation.results.length > 0 && (
        <ul class="probe-list">
          {m.isolation.results.map((r) => (
            <li key={r.name}>{r.ok ? "✓" : "✕"} {r.name} <span class="sub">{r.host}:{r.port} {r.expect}</span></li>
          ))}
        </ul>
      )}

      <h3>Lineage</h3>
      <div>upstream: {m.topology.upstream.length ? m.topology.upstream.map((u) => <button key={u} class="link" onClick={() => props.onFocus(u)}>{u}</button>) : <span class="sub">data-hub only</span>}</div>
      <div>downstream: {m.topology.downstream.length ? m.topology.downstream.map((u) => <button key={u} class="link" onClick={() => props.onFocus(u)}>{u}</button>) : <span class="sub">results store</span>}</div>
      <div class="sub">containers: {m.topology.containers.map((x) => `${x.name} (${x.role})`).join(", ")}</div>
      {props.grafana && (
        <a href={`/api/modules/grafana-observability/d/${m.kind === "source" ? "qsp-data-hub" : "qsp-runs"}?var-module=${m.module_id}`}
          target="_blank" rel="noreferrer">Throughput in Grafana ↗</a>
      )}
    </aside>
  );
}

function Legend() {
  const line = (style: EdgeStyle, arrow = false) => (
    <svg width="34" height="10" aria-hidden="true" class={`edge-${style}`}>
      <line x1="0" y1="5" x2={arrow ? 28 : 34} y2="5" class="edge-path" />
      {arrow && <path d="M27,1 L34,5 L27,9 z" class={`arrow-${style}`} />}
    </svg>
  );
  return (
    <div class="legend">
      <span>{line("egress")} egress HTTPS (allowlisted hosts)</span>
      <span>{line("ingest")} raw bitemporal ingest</span>
      <span>{line("causal", true)} causal as_of read</span>
      <span>{line("gateway", true)} gateway HTTP</span>
      <span>{line("lease")} lease heartbeat · http_sd</span>
      <span><svg width="18" height="18" aria-hidden="true"><circle cx="9" cy="9" r="6" class="ring-track" /><circle cx="9" cy="9" r="6" class="ring-fill" stroke-dasharray="25 38" transform="rotate(-90 9 9)" /></svg> lease TTL left</span>
      <span><svg width="14" height="18" aria-hidden="true"><rect x="1" y="1" width="12" height="16" fill="url(#qsp-hatch)" class="hatch-box" /></svg> crosses a network without attaching</span>
      <span>A card on a band line is attached to exactly those two networks; tabs name one anchor per network.</span>
    </div>
  );
}

function TopologyTable(props: { topo: Topology }) {
  const t = props.topo;
  return (
    <div class="table-wrap">
      <table class="scorecard topo-table">
        <thead>
          <tr><th>Container</th><th>Module</th><th>Kind</th><th>Networks</th><th>Egress allowlist</th><th>Observed zone</th><th class="n">Lease TTL</th><th>Probes</th><th>Contract</th></tr>
        </thead>
        <tbody>
          {t.core.map((c) => (
            <tr key={c.name}><td><code>{c.name}</code></td><td>core</td><td>{c.component}</td><td>{c.networks.join(", ")}</td><td>–</td><td>–</td><td class="n">–</td><td>–</td><td>{c.status}</td></tr>
          ))}
          {t.modules.flatMap((m) => m.topology.containers.map((c) => (
            <tr key={c.name}>
              <td><code>{c.name}</code> <span class="sub">{c.role}</span></td><td>{m.module_id}</td><td>{m.kind}</td>
              <td>{c.networks.join(", ") || "none"}</td>
              <td>{m.topology.egress?.allow?.join(", ") ?? (c.networks.includes("qsp_egress") ? "✕ none" : "–")}</td>
              <td>{m.topology.observed_zone ?? "?"} {m.topology.zone_ok === false ? "✕" : "✓"}</td>
              <td class="n">{m.ttl_remaining.toFixed(1)} s</td>
              <td>{m.isolation.status === "green" ? "✓ green" : m.isolation.status === "red" ? "✕ red" : "… pending"}</td>
              <td>{m.conformance.status === "passed" ? "✓ passed" : m.conformance.status === "failed" ? "✕ failed" : "… pending"}</td>
            </tr>
          )))}
        </tbody>
      </table>
    </div>
  );
}
