// Lightweight lazy-loaded Canvas-2D 3D perspective engine (M8.5 / M11.5).
// Supports 5 analytical 3D scenes strictly where depth carries information:
//   - "risk":    Calibrated 3D Risk · Return · Cost Cube with gridded walls & numeric ticks
//   - "radar":   Extruded 6-axis Committee KPI Prism (1/N proxy vs Best Single vs Allocator S4)
//   - "surface": Topographic Ridge / Elevation Map (MODWT Time×Scale or Market Cap Landscape)
//   - "graph3d": 3D Mantegna MST & Graph-Laplacian Potential Network
//   - "vault":   Zero-Trust Network Zone Stack (egress → ingest → compute → edge)
// Zero external 3D/WebGL dependencies — stays far below the 15 KiB gzip budget.

import type { Theme } from "./theme";

export type StagePoint = {
  id: string;
  label: string;
  x: number;
  y: number;
  z: number;
  size: number;
  color: string;
  meta?: string;
};

export type StagePlane = {
  id: string;
  label: string;
  level: number;
  nodes: { id: string; label: string; ok: boolean }[];
};

export type StageRadarLayer = {
  id: string;
  label: string;
  zLevel: number;
  values: number[];
  color: string;
  meta?: string;
};

export type StageSurfacePin = {
  id: string;
  label: string;
  row: number;
  col: number;
  z: number;
  color: string;
  meta?: string;
};

export type StageGraphNode = {
  id: string;
  label: string;
  x: number;
  y: number;
  z: number;
  size: number;
  color: string;
  meta?: string;
};

export type StageHover = {
  id: string;
  title: string;
  subtitle: string;
  x: number;
  y: number;
};

export type StageScene =
  | {
      kind: "risk";
      axes: [string, string, string];
      points: StagePoint[];
      tickLabels?: { x: string[]; y: string[]; z: string[] };
    }
  | { kind: "radar"; axes: string[]; layers: StageRadarLayer[] }
  | {
      kind: "surface";
      axes: [string, string, string];
      rowLabels: string[];
      grid: number[][];
      pins?: StageSurfacePin[];
    }
  | {
      kind: "graph3d";
      nodes: StageGraphNode[];
      edges: { a: string; b: string; weight: number }[];
      planeLabel?: string;
    }
  | { kind: "vault"; planes: StagePlane[] };

export function normalize(values: number[]): number[] {
  if (!values.length) return [];
  const finite = values.filter((v) => Number.isFinite(v));
  if (!finite.length) return values.map(() => 0);
  const lo = Math.min(...finite);
  const hi = Math.max(...finite);
  const span = hi - lo;
  if (span <= 1e-12) return values.map(() => 0);
  return values.map((v) => (Number.isFinite(v) ? ((v - lo) / span) * 2 - 1 : 0));
}

export function project(
  p: [number, number, number],
  yaw: number,
  pitch: number,
  w: number,
  h: number,
  dist = 3.2,
): [number, number, number] {
  const [x, y, z] = p;
  const cy = Math.cos(yaw);
  const sy = Math.sin(yaw);
  const x1 = x * cy + z * sy;
  const z1 = -x * sy + z * cy;
  const cx = Math.cos(pitch);
  const sx = Math.sin(pitch);
  const y2 = y * cx - z1 * sx;
  const z2 = y * sx + z1 * cx;
  const denom = Math.max(0.3, dist - z2);
  const f = (h * 0.9) / denom;
  return [w * 0.5 + x1 * f, h * 0.5 - y2 * f, z2];
}

const CUBE_VERTS: [number, number, number][] = [
  [-1, -1, -1], [1, -1, -1], [1, -1, 1], [-1, -1, 1],
  [-1, 1, -1], [1, 1, -1], [1, 1, 1], [-1, 1, 1],
];
const CUBE_EDGES: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 0],
  [4, 5], [5, 6], [6, 7], [7, 4],
  [0, 4], [1, 5], [2, 6], [3, 7],
];

function palette(theme: Theme) {
  return theme === "dark"
    ? {
        ink: "#efefef",
        ink2: "#a8b3c2",
        wire: "rgba(255,255,255,0.16)",
        grid: "rgba(255,255,255,0.08)",
        wall: "rgba(30,41,59,0.22)",
        floor: "rgba(51,140,237,0.09)",
        drop: "rgba(255,255,255,0.26)",
        planeFill: "rgba(51,140,237,0.11)",
        planeStroke: "rgba(116,178,247,0.42)",
        halo: "rgba(14,18,27,0.88)",
        ok: "#53c556",
        bad: "#eb6263",
        surfNeg: [220, 68, 76],
        surfMid: [51, 65, 85],
        surfPos: [16, 185, 129],
        surfHi: [56, 189, 248],
      }
    : {
        ink: "#0f172a",
        ink2: "#475569",
        wire: "rgba(15,23,42,0.18)",
        grid: "rgba(15,23,42,0.09)",
        wall: "rgba(226,232,240,0.34)",
        floor: "rgba(37,125,224,0.08)",
        drop: "rgba(15,23,42,0.25)",
        planeFill: "rgba(37,125,224,0.09)",
        planeStroke: "rgba(37,125,224,0.40)",
        halo: "rgba(255,255,255,0.92)",
        ok: "#0aac23",
        bad: "#dc3c3d",
        surfNeg: [220, 38, 38],
        surfMid: [203, 213, 225],
        surfPos: [5, 150, 105],
        surfHi: [2, 132, 199],
      };
}

function mixRgb(a: number[], b: number[], t: number, alpha: number): string {
  const k = Math.max(0, Math.min(1, t));
  const r = Math.round(a[0] + (b[0] - a[0]) * k);
  const g = Math.round(a[1] + (b[1] - a[1]) * k);
  const bl = Math.round(a[2] + (b[2] - a[2]) * k);
  return `rgba(${r},${g},${bl},${alpha})`;
}

function surfaceColor(z: number, pal: ReturnType<typeof palette>): string {
  if (z < 0) return mixRgb(pal.surfMid, pal.surfNeg, Math.min(1, -z), 0.88);
  if (z < 0.65) return mixRgb(pal.surfMid, pal.surfPos, z / 0.65, 0.86);
  return mixRgb(pal.surfPos, pal.surfHi, Math.min(1, (z - 0.65) / 0.35), 0.92);
}

function drawSphere(
  ctx: CanvasRenderingContext2D,
  px: number,
  py: number,
  r: number,
  color: string,
  strokeColor: string,
  active: boolean,
) {
  const grad = ctx.createRadialGradient(px - r * 0.32, py - r * 0.32, r * 0.12, px, py, r);
  grad.addColorStop(0, "rgba(255,255,255,0.72)");
  grad.addColorStop(0.28, color);
  grad.addColorStop(1, "rgba(0,0,0,0.45)");
  ctx.beginPath();
  ctx.arc(px, py, active ? r + 1.5 : r, 0, Math.PI * 2);
  ctx.fillStyle = grad;
  ctx.fill();
  ctx.lineWidth = active ? 2 : 1.2;
  ctx.strokeStyle = active ? "#f59e0b" : strokeColor;
  ctx.stroke();
}

function drawHaloLabel(
  ctx: CanvasRenderingContext2D,
  text: string,
  x: number,
  y: number,
  w: number,
  h: number,
  ink: string,
  halo: string,
  align: CanvasTextAlign = "left",
) {
  const tw = ctx.measureText(text).width;
  const rawX = align === "center" ? x - tw * 0.5 : align === "right" ? x - tw : x;
  const lx = Math.max(4, Math.min(w - tw - 6, rawX));
  const ly = Math.max(13, Math.min(h - 6, y));
  ctx.fillStyle = halo;
  ctx.fillRect(lx - 3, ly - 10, tw + 6, 13);
  ctx.fillStyle = ink;
  ctx.textAlign = "left";
  ctx.fillText(text, lx, ly);
}

export type StageHandle = {
  update: (scene: StageScene) => void;
  setTheme: (theme: Theme) => void;
  destroy: () => void;
};

type PickTarget = { id: string; title: string; subtitle: string; x: number; y: number; r: number };

export function mountStage(
  canvas: HTMLCanvasElement,
  initialScene: StageScene,
  opts: {
    theme: Theme;
    reducedMotion: boolean;
    onPick?: (id: string) => void;
    onHover?: (info: StageHover | null) => void;
  },
): StageHandle {
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    throw new Error("2D canvas context unavailable");
  }

  let scene = initialScene;
  let theme = opts.theme;
  let yaw = initialScene.kind === "surface" ? 0.58 : initialScene.kind === "radar" ? 0.48 : 0.62;
  let pitch = initialScene.kind === "surface" ? 0.48 : initialScene.kind === "radar" ? 0.42 : 0.36;
  let dragging = false;
  let dragMoved = false;
  let lastX = 0;
  let lastY = 0;
  let lastTs = performance.now();
  let visible = true;
  let destroyed = false;
  let rafId = 0;
  let hoveredId: string | null = null;
  let pickTargets: PickTarget[] = [];

  const resize = () => {
    const rect = canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(200, Math.round(rect.width));
    const h = Math.max(180, Math.round(rect.height));
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    return { w, h, dpr };
  };

  const drawWalls = (w: number, h: number, pal: ReturnType<typeof palette>, dist = 3.25) => {
    const walls: [number, number, number][][] = [
      [[-1, -1, -1], [1, -1, -1], [1, -1, 1], [-1, -1, 1]], // floor
      [[-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], // back
      [[-1, -1, -1], [-1, -1, 1], [-1, 1, 1], [-1, 1, -1]], // left
    ];
    walls.forEach((quad, qi) => {
      const pr = quad.map((c) => project(c, yaw, pitch, w, h, dist));
      ctx.beginPath();
      pr.forEach(([px, py], i) => (i === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py)));
      ctx.closePath();
      ctx.fillStyle = qi === 0 ? pal.floor : pal.wall;
      ctx.fill();
    });
    // 4x4 gridlines across floor, back, and left walls
    ctx.strokeStyle = pal.grid;
    ctx.lineWidth = 1;
    for (let s = -0.5; s <= 0.51; s += 0.5) {
      const segs: [[number, number, number], [number, number, number]][] = [
        [[s, -1, -1], [s, -1, 1]],
        [[-1, -1, s], [1, -1, s]],
        [[s, -1, 1], [s, 1, 1]],
        [[-1, s, 1], [1, s, 1]],
        [[-1, -1, s], [-1, 1, s]],
        [[-1, s, -1], [-1, s, 1]],
      ];
      for (const [a, b] of segs) {
        const p0 = project(a, yaw, pitch, w, h, dist);
        const p1 = project(b, yaw, pitch, w, h, dist);
        ctx.beginPath();
        ctx.moveTo(p0[0], p0[1]);
        ctx.lineTo(p1[0], p1[1]);
        ctx.stroke();
      }
    }
    ctx.strokeStyle = pal.wire;
    ctx.lineWidth = 1;
    for (const [a, b] of CUBE_EDGES) {
      const p0 = project(CUBE_VERTS[a], yaw, pitch, w, h, dist);
      const p1 = project(CUBE_VERTS[b], yaw, pitch, w, h, dist);
      ctx.beginPath();
      ctx.moveTo(p0[0], p0[1]);
      ctx.lineTo(p1[0], p1[1]);
      ctx.stroke();
    }
  };

  const draw = () => {
    const { w, h, dpr } = resize();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const pal = palette(theme);
    const strokeDot = theme === "dark" ? "#0e1015" : "#ffffff";
    pickTargets = [];

    if (scene.kind === "risk") {
      const dist = 3.3;
      drawWalls(w, h, pal, dist);

      // Axis ticks (when provided)
      if (scene.tickLabels) {
        ctx.font = "500 9.5px ui-monospace, Consolas, monospace";
        ctx.fillStyle = pal.ink2;
        const placeTicks = (labels: string[], fn: (u: number) => [number, number, number]) => {
          const n = Math.max(1, labels.length - 1);
          const pick = labels.length > 2 && w < 460 ? [0, labels.length - 1] : labels.map((_, i) => i);
          pick.forEach((i) => {
            const u = labels.length === 1 ? 0 : -0.9 + (i / n) * 1.8;
            const [tx, ty] = project(fn(u), yaw, pitch, w, h, dist);
            ctx.textAlign = "center";
            ctx.fillText(labels[i], tx, ty);
          });
        };
        placeTicks(scene.tickLabels.x, (u) => [u, -1.16, -1.06]);
        placeTicks(scene.tickLabels.y, (u) => [-1.18, u, 1.0]);
        placeTicks(scene.tickLabels.z, (u) => [1.18, -1.10, u]);
      }

      // Axis titles positioned clearly outside cube wireframe
      ctx.font = "600 10.5px system-ui, -apple-system, sans-serif";
      ctx.fillStyle = pal.ink;
      const ax: [string, [number, number, number]][] = [
        [scene.axes[0], [0, -1.52, -1.24]],
        [scene.axes[1], [-1.52, 0.14, 1.04]],
        [scene.axes[2], [1.54, -1.32, 0]],
      ];
      for (const [label, pos] of ax) {
        const [lx, ly] = project(pos, yaw, pitch, w, h, dist);
        drawHaloLabel(ctx, label, lx, ly + 4, w, h, pal.ink, pal.halo, "center");
      }

      const proj = scene.points
        .map((pt) => {
          const p3 = project([pt.x, pt.y, pt.z], yaw, pitch, w, h, dist);
          const floor = project([pt.x, -1, pt.z], yaw, pitch, w, h, dist);
          return { pt, px: p3[0], py: p3[1], depth: p3[2], fx: floor[0], fy: floor[1] };
        })
        .sort((a, b) => a.depth - b.depth);

      for (const item of proj) {
        const r = Math.max(5, Math.min(13, item.pt.size));
        ctx.fillStyle = "rgba(0,0,0,0.28)";
        ctx.beginPath();
        ctx.ellipse(item.fx, item.fy, r * 0.72, r * 0.34, 0, 0, Math.PI * 2);
        ctx.fill();

        ctx.strokeStyle = pal.drop;
        ctx.lineWidth = 1;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(item.px, item.py);
        ctx.lineTo(item.fx, item.fy);
        ctx.stroke();
        ctx.setLineDash([]);

        drawSphere(ctx, item.px, item.py, r, item.pt.color, strokeDot, hoveredId === item.pt.id);
        pickTargets.push({
          id: item.pt.id,
          title: item.pt.label,
          subtitle: item.pt.meta ?? `${scene.axes[0]} / ${scene.axes[1]} / ${scene.axes[2]}`,
          x: item.px,
          y: item.py,
          r: r + 7,
        });
      }

      ctx.font = "600 10px system-ui, -apple-system, sans-serif";
      const rBoxes: { x0: number; y0: number; x1: number; y1: number }[] = [];
      const order = [...proj].sort((a, b) => {
        const ah = hoveredId === a.pt.id ? 1 : 0;
        const bh = hoveredId === b.pt.id ? 1 : 0;
        if (ah !== bh) return bh - ah;
        if (Math.abs(b.pt.size - a.pt.size) > 0.8) return b.pt.size - a.pt.size;
        return b.depth - a.depth;
      });
      for (const item of order) {
        const isHov = hoveredId === item.pt.id;
        if (!isHov && rBoxes.length >= 10) continue;
        const r = Math.max(5, Math.min(13, item.pt.size));
        const tw = ctx.measureText(item.pt.label).width + 8;
        let lx = item.px + r + 7;
        let align: CanvasTextAlign = "left";
        if (lx + tw + 6 > w) {
          lx = item.px - r - 7;
          align = "right";
        }
        const x0 = align === "right" ? lx - tw : lx;
        const y0 = item.py - 9;
        const x1 = x0 + tw;
        const y1 = y0 + 14;
        const hits = rBoxes.some((b) => x0 < b.x1 + 5 && b.x0 < x1 + 5 && y0 < b.y1 + 4 && b.y0 < y1 + 4);
        if (isHov || (!hits && x0 >= 2 && x1 <= w - 2 && y0 >= 2 && y1 <= h - 2)) {
          rBoxes.push({ x0, y0, x1, y1 });
          drawHaloLabel(ctx, item.pt.label, lx, item.py + 4, w, h, pal.ink, pal.halo, align);
        }
      }
      return;
    }

    if (scene.kind === "radar") {
      const k = Math.max(3, scene.axes.length);
      const dist = 3.45;
      const baseY = -0.58;
      const topY = 0.62;
      const yFor = (lv: number) => baseY + Math.max(0, Math.min(1, lv)) * (topY - baseY);
      const rad = 1.02;
      const ptAt = (ai: number, mag: number, y: number): [number, number, number] => {
        const a = (Math.PI * 2 * ai) / k - Math.PI / 2;
        return [Math.cos(a) * rad * mag, y, Math.sin(a) * rad * mag];
      };

      // Concentric web rings on base plane
      ctx.strokeStyle = pal.grid;
      ctx.lineWidth = 1;
      for (const ring of [0.25, 0.5, 0.75, 1.0]) {
        ctx.beginPath();
        for (let i = 0; i <= k; i++) {
          const [px, py] = project(ptAt(i % k, ring, baseY), yaw, pitch, w, h, dist);
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
      }
      // Spokes + outer axis labels
      ctx.font = "600 10.5px system-ui, -apple-system, sans-serif";
      for (let i = 0; i < k; i++) {
        const p0 = project([0, baseY, 0], yaw, pitch, w, h, dist);
        const p1 = project(ptAt(i, 1.0, baseY), yaw, pitch, w, h, dist);
        ctx.strokeStyle = pal.wire;
        ctx.beginPath();
        ctx.moveTo(p0[0], p0[1]);
        ctx.lineTo(p1[0], p1[1]);
        ctx.stroke();
        const [lx, ly] = project(ptAt(i, 1.24, baseY), yaw, pitch, w, h, dist);
        drawHaloLabel(ctx, scene.axes[i], lx, ly + 4, w, h, pal.ink, pal.halo, "center");
      }

      // Draw stacked extruded radar prism layers bottom-to-top
      const radarAxes = scene.axes;
      const layers = [...scene.layers].sort((a, b) => a.zLevel - b.zLevel);
      layers.forEach((layer, li) => {
        const yy = yFor(layer.zLevel);
        const pts3: [number, number, number][] = layer.values
          .slice(0, k)
          .map((v, i) => ptAt(i, Math.max(0.06, Math.min(1, v)), yy));
        const pr = pts3.map((c) => project(c, yaw, pitch, w, h, dist));

        // Vertical prism ribs down to base plane
        ctx.strokeStyle = layer.color;
        ctx.globalAlpha = 0.24;
        ctx.lineWidth = 1;
        pts3.forEach((c, i) => {
          const [bx, by] = project([c[0], baseY, c[2]], yaw, pitch, w, h, dist);
          ctx.beginPath();
          ctx.moveTo(bx, by);
          ctx.lineTo(pr[i][0], pr[i][1]);
          ctx.stroke();
        });
        ctx.globalAlpha = 1;

        // Filled polygon layer
        ctx.beginPath();
        pr.forEach(([px, py], i) => (i === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py)));
        ctx.closePath();
        ctx.fillStyle = layer.color;
        ctx.globalAlpha = li === layers.length - 1 ? 0.26 : 0.14;
        ctx.fill();
        ctx.globalAlpha = 1;
        ctx.strokeStyle = layer.color;
        ctx.lineWidth = li === layers.length - 1 ? 2.2 : 1.4;
        ctx.stroke();

        // Vertex beacons + hover hit-targets
        pr.forEach(([px, py], i) => {
          const valPct = `${Math.round(Math.max(0, Math.min(1, layer.values[i] ?? 0)) * 100)}%`;
          drawSphere(ctx, px, py, li === layers.length - 1 ? 4.8 : 3.5, layer.color, strokeDot, hoveredId === `${layer.id}:${i}`);
          pickTargets.push({
            id: `${layer.id}:${i}`,
            title: `${layer.label} · ${radarAxes[i]}`,
            subtitle: `Score ${valPct}${layer.meta ? ` · ${layer.meta}` : ""}`,
            x: px,
            y: py,
            r: 9,
          });
        });

        // Layer badge on right edge
        const anchor = project([1.15, yy, 0], yaw, pitch, w, h, dist);
        drawHaloLabel(ctx, layer.label, anchor[0] + 4, anchor[1] + 4, w, h, layer.color, pal.halo, "left");
      });
      return;
    }

    if (scene.kind === "surface") {
      const dist = 3.5;
      const rows = scene.grid.length;
      const cols = rows ? scene.grid[0].length : 0;
      if (rows < 2 || cols < 2) return;
      drawWalls(w, h, pal, dist);

      const xAt = (c: number) => -0.92 + (c / (cols - 1)) * 1.84;
      const zAt = (r: number) => -0.92 + (r / (rows - 1)) * 1.84;
      const yAt = (v: number) => -0.78 + ((Math.max(-1, Math.min(1, v)) + 1) * 0.5) * 1.56;

      // Painter's depth-sorted surface quads
      const quads: { depth: number; zAvg: number; pts: [number, number, number][] }[] = [];
      for (let r = 0; r < rows - 1; r++) {
        for (let c = 0; c < cols - 1; c++) {
          const z00 = scene.grid[r][c];
          const z10 = scene.grid[r][c + 1];
          const z11 = scene.grid[r + 1][c + 1];
          const z01 = scene.grid[r + 1][c];
          const p00 = project([xAt(c), yAt(z00), zAt(r)], yaw, pitch, w, h, dist);
          const p10 = project([xAt(c + 1), yAt(z10), zAt(r)], yaw, pitch, w, h, dist);
          const p11 = project([xAt(c + 1), yAt(z11), zAt(r + 1)], yaw, pitch, w, h, dist);
          const p01 = project([xAt(c), yAt(z01), zAt(r + 1)], yaw, pitch, w, h, dist);
          quads.push({
            depth: (p00[2] + p10[2] + p11[2] + p01[2]) * 0.25,
            zAvg: (z00 + z10 + z11 + z01) * 0.25,
            pts: [p00, p10, p11, p01],
          });
        }
      }
      quads.sort((a, b) => a.depth - b.depth);
      for (const q of quads) {
        ctx.beginPath();
        q.pts.forEach(([px, py], i) => (i === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py)));
        ctx.closePath();
        ctx.fillStyle = surfaceColor(q.zAvg, pal);
        ctx.fill();
        ctx.strokeStyle = theme === "dark" ? "rgba(255,255,255,0.16)" : "rgba(15,23,42,0.14)";
        ctx.lineWidth = 0.65;
        ctx.stroke();
      }

      // Axis labels placed outside the bounding box first so row labels never collide with them.
      const curScene = scene;
      ctx.font = "600 10.5px system-ui, -apple-system, sans-serif";
      const ax: [string, [number, number, number]][] = [
        [curScene.axes[0], [-0.42, -1.48, -1.24]],
        [curScene.axes[1], [-1.44, 0.3, 1.02]],
        [curScene.axes[2], [1.54, -1.32, 0.55]],
      ];
      const drawnBoxes: { x0: number; y0: number; x1: number; y1: number }[] = [];
      for (const [label, pos] of ax) {
        const [lx, ly] = project(pos, yaw, pitch, w, h, dist);
        const tw = ctx.measureText(label).width;
        const bx = Math.max(4, Math.min(w - tw - 6, lx - tw * 0.5));
        const by = Math.max(13, Math.min(h - 6, ly + 4));
        drawnBoxes.push({ x0: bx - 4, y0: by - 12, x1: bx + tw + 4, y1: by + 4 });
        drawHaloLabel(ctx, label, lx, ly + 4, w, h, pal.ink, pal.halo, "center");
      }

      // Row labels cleanly anchored along front-right floor edge (de-collided against axis titles)
      ctx.font = "600 9.5px ui-monospace, Consolas, monospace";
      const nRow = scene.rowLabels.length;
      if (nRow) {
        const stride = nRow > 6 ? Math.ceil(nRow / 5) : 1;
        for (let i = 0; i < nRow; i += stride) {
          const rz = -0.92 + (nRow === 1 ? 0.5 : i / (nRow - 1)) * 1.84;
          const [rx, ry] = project([1.18, -0.94, rz], yaw, pitch, w, h, dist);
          const lbl = scene.rowLabels[i];
          const tw = ctx.measureText(lbl).width;
          const bx = Math.max(4, Math.min(w - tw - 6, rx + 4));
          const by = Math.max(13, Math.min(h - 6, ry + 3));
          const box = { x0: bx - 3, y0: by - 11, x1: bx + tw + 3, y1: by + 3 };
          if (drawnBoxes.some((b) => box.x0 < b.x1 + 3 && b.x0 < box.x1 + 3 && box.y0 < b.y1 + 2 && b.y0 < box.y1 + 2)) {
            continue;
          }
          drawnBoxes.push(box);
          drawHaloLabel(ctx, lbl, rx + 4, ry + 3, w, h, pal.ink2, pal.halo, "left");
        }
      }

      // Optional vertical stem-pinned beacons with pairwise label de-collision
      if (scene.pins?.length) {
        const pinsProj = scene.pins
          .map((pin) => {
            const top = project([xAt(pin.col), yAt(pin.z) + 0.14, zAt(pin.row)], yaw, pitch, w, h, dist);
            const bot = project([xAt(pin.col), yAt(pin.z), zAt(pin.row)], yaw, pitch, w, h, dist);
            return { pin, tx: top[0], ty: top[1], bx: bot[0], by: bot[1], depth: top[2] };
          })
          .sort((a, b) => a.depth - b.depth);
        ctx.font = "600 9.5px ui-monospace, Consolas, monospace";
        const boxes: { x0: number; y0: number; x1: number; y1: number }[] = [];
        for (let pi = 0; pi < pinsProj.length; pi++) {
          const p = pinsProj[pi];
          ctx.strokeStyle = p.pin.color;
          ctx.lineWidth = 1.4;
          ctx.beginPath();
          ctx.moveTo(p.bx, p.by);
          ctx.lineTo(p.tx, p.ty);
          ctx.stroke();
          drawSphere(ctx, p.tx, p.ty, 4.8, p.pin.color, strokeDot, hoveredId === p.pin.id);
          const isHov = hoveredId === p.pin.id;
          const tw = ctx.measureText(p.pin.label).width + 6;
          const x0 = p.tx - tw * 0.5;
          const y0 = p.ty - 20;
          const hits = boxes.some((b) => x0 < b.x1 + 3 && b.x0 < x0 + tw + 3 && y0 < b.y1 + 2 && b.y0 < y0 + 13);
          if (isHov || (!hits && pi >= pinsProj.length - 7)) {
            boxes.push({ x0, y0, x1: x0 + tw, y1: y0 + 13 });
            drawHaloLabel(ctx, p.pin.label, p.tx, p.ty - 9, w, h, pal.ink, pal.halo, "center");
          }
          pickTargets.push({
            id: p.pin.id,
            title: p.pin.label,
            subtitle: p.pin.meta ?? "",
            x: p.tx,
            y: p.ty,
            r: 10,
          });
        }
      }
      return;
    }

    if (scene.kind === "graph3d") {
      const dist = 3.35;
      // Y = 0 equilibrium correlation plane
      const planeCorners: [number, number, number][] = [
        [-1, 0, -1], [1, 0, -1], [1, 0, 1], [-1, 0, 1],
      ];
      const pl = planeCorners.map((c) => project(c, yaw, pitch, w, h, dist));
      ctx.beginPath();
      pl.forEach(([px, py], i) => (i === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py)));
      ctx.closePath();
      ctx.fillStyle = pal.floor;
      ctx.fill();
      ctx.strokeStyle = pal.wire;
      ctx.lineWidth = 1;
      ctx.stroke();
      for (let s = -0.5; s <= 0.51; s += 0.5) {
        const a = project([s, 0, -1], yaw, pitch, w, h, dist);
        const b = project([s, 0, 1], yaw, pitch, w, h, dist);
        const c = project([-1, 0, s], yaw, pitch, w, h, dist);
        const d = project([1, 0, s], yaw, pitch, w, h, dist);
        ctx.strokeStyle = pal.grid;
        ctx.beginPath();
        ctx.moveTo(a[0], a[1]);
        ctx.lineTo(b[0], b[1]);
        ctx.moveTo(c[0], c[1]);
        ctx.lineTo(d[0], d[1]);
        ctx.stroke();
      }
      ctx.font = "600 9.5px ui-monospace, Consolas, monospace";
      const eqText = scene.planeLabel ?? "Laplacian y=0 (equilibrium)";
      const eqLbl = project([-0.94, 0.04, 0.94], yaw, pitch, w, h, dist);
      const eqW = ctx.measureText(eqText).width + 8;
      drawHaloLabel(ctx, eqText, eqLbl[0], eqLbl[1], w, h, pal.ink2, pal.halo, "left");

      const byId = new Map(scene.nodes.map((n) => [n.id, n]));
      for (const e of scene.edges) {
        const na = byId.get(e.a);
        const nb = byId.get(e.b);
        if (!na || !nb) continue;
        const pa = project([na.x, na.y, na.z], yaw, pitch, w, h, dist);
        const pb = project([nb.x, nb.y, nb.z], yaw, pitch, w, h, dist);
        ctx.strokeStyle = pal.planeStroke;
        ctx.lineWidth = Math.max(1, Math.min(3, 1 + e.weight * 2));
        ctx.beginPath();
        ctx.moveTo(pa[0], pa[1]);
        ctx.lineTo(pb[0], pb[1]);
        ctx.stroke();
      }

      const nodesProj = scene.nodes
        .map((n) => {
          const p3 = project([n.x, n.y, n.z], yaw, pitch, w, h, dist);
          const p0 = project([n.x, 0, n.z], yaw, pitch, w, h, dist);
          return { n, px: p3[0], py: p3[1], bx: p0[0], by: p0[1], depth: p3[2], r: Math.max(5.5, Math.min(13, n.size)) };
        })
        .sort((a, b) => a.depth - b.depth);
      // Pass 1: draw all drop-lines and spheres cleanly before any label.
      for (const item of nodesProj) {
        ctx.strokeStyle = pal.drop;
        ctx.setLineDash([2, 2]);
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(item.bx, item.by);
        ctx.lineTo(item.px, item.py);
        ctx.stroke();
        ctx.setLineDash([]);
        drawSphere(ctx, item.px, item.py, item.r, item.n.color, strokeDot, hoveredId === item.n.id);
        pickTargets.push({
          id: item.n.id,
          title: item.n.label,
          subtitle: item.n.meta ?? "",
          x: item.px,
          y: item.py,
          r: item.r + 11,
        });
      }
      // Pass 2: collision-free labels ordered by hovered -> largest -> frontmost.
      ctx.font = "600 9.5px ui-monospace, Consolas, monospace";
      const gBoxes: { x0: number; y0: number; x1: number; y1: number }[] = [
        { x0: eqLbl[0] - 4, y0: eqLbl[1] - 12, x1: eqLbl[0] + eqW, y1: eqLbl[1] + 5 },
      ];
      const lblOrder = [...nodesProj].sort((a, b) => {
        const ah = hoveredId === a.n.id ? 1 : 0;
        const bh = hoveredId === b.n.id ? 1 : 0;
        if (ah !== bh) return bh - ah;
        if (Math.abs(b.r - a.r) > 1.2) return b.r - a.r;
        return b.depth - a.depth;
      });
      for (const item of lblOrder) {
        const tw = ctx.measureText(item.n.label).width + 6;
        const x0 = item.px - tw * 0.5;
        const y0 = item.py - item.r - 15;
        const x1 = x0 + tw;
        const y1 = y0 + 12;
        const outOfBounds = x0 < 2 || x1 > w - 2 || y0 < 2 || y1 > h - 2;
        const hits = gBoxes.some((b) => x0 < b.x1 + 4 && b.x0 < x1 + 4 && y0 < b.y1 + 3 && b.y0 < y1 + 3);
        if (hoveredId === item.n.id || (!hits && !outOfBounds && gBoxes.length < 13)) {
          gBoxes.push({ x0, y0, x1, y1 });
          drawHaloLabel(ctx, item.n.label, item.px, item.py - item.r - 5, w, h, pal.ink, pal.halo, "center");
        }
      }
      return;
    }

    // 3D Zero-Trust Vault stack: 4 translucent planes (egress=0 .. edge=3)
    const planes = [...scene.planes].sort((a, b) => a.level - b.level);
    const maxLvl = Math.max(3, ...planes.map((p) => p.level));
    const yFor = (lvl: number) => -0.94 + (lvl / maxLvl) * 1.88;

    for (const pl of planes) {
      const y = yFor(pl.level);
      const corners: [number, number, number][] = [
        [-1.08, y, -0.78], [1.08, y, -0.78], [1.08, y, 0.78], [-1.08, y, 0.78],
      ];
      const pr = corners.map((c) => project(c, yaw, pitch, w, h, 3.8));
      ctx.beginPath();
      pr.forEach(([px, py], i) => (i === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py)));
      ctx.closePath();
      ctx.fillStyle = pal.planeFill;
      ctx.fill();
      ctx.strokeStyle = pal.planeStroke;
      ctx.lineWidth = 1.2;
      ctx.stroke();

      const lblPos = project([-1.32, y + 0.02, 0.0], yaw, pitch, w, h, 3.8);
      ctx.font = "650 11px ui-monospace, Consolas, monospace";
      drawHaloLabel(ctx, `${pl.label} (${pl.nodes.length})`, lblPos[0], lblPos[1], w, h, pal.ink, pal.halo, "right");

      const cols = Math.max(1, Math.ceil(Math.sqrt(pl.nodes.length)));
      const rows = Math.max(1, Math.ceil(pl.nodes.length / cols));
      pl.nodes.forEach((n, idx) => {
        const c = idx % cols;
        const r = Math.floor(idx / cols);
        const nx = cols === 1 ? 0 : -0.78 + (c / (cols - 1)) * 1.56;
        const nz = rows === 1 ? 0 : -0.46 + (r / (rows - 1)) * 0.92;
        const [px, py] = project([nx, y + 0.04, nz], yaw, pitch, w, h, 3.8);
        drawSphere(ctx, px, py, 5, n.ok ? pal.ok : pal.bad, strokeDot, hoveredId === n.id);
        if (pl.nodes.length <= 4 || hoveredId === n.id) {
          ctx.font = "500 10px ui-monospace, Consolas, monospace";
          drawHaloLabel(ctx, n.label, px + 8, py + 3, w, h, pal.ink2, pal.halo, "left");
        }
        pickTargets.push({
          id: n.id,
          title: n.label,
          subtitle: `${pl.label} · ${n.ok ? "isolated ok" : "check probe"}`,
          x: px,
          y: py,
          r: 10,
        });
      });
    }
  };

  const loop = (ts: number) => {
    if (destroyed) return;
    const dt = Math.min(0.1, (ts - lastTs) / 1000);
    lastTs = ts;
    if (!opts.reducedMotion && !dragging && visible && !hoveredId && document.visibilityState === "visible") {
      yaw += dt * 0.14;
    }
    if (visible && document.visibilityState === "visible") {
      draw();
      rafId = requestAnimationFrame(loop);
    } else {
      rafId = 0;
    }
  };

  const ensureLoop = () => {
    if (destroyed || rafId) return;
    lastTs = performance.now();
    if (opts.reducedMotion) {
      draw();
    } else if (visible && document.visibilityState === "visible") {
      rafId = requestAnimationFrame(loop);
    }
  };

  const hitTest = (e: PointerEvent): PickTarget | null => {
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    let best: { t: PickTarget; d: number } | null = null;
    for (const t of pickTargets) {
      const d = Math.hypot(mx - t.x, my - t.y);
      if (d <= t.r && (!best || d < best.d)) best = { t, d };
    }
    return best ? best.t : null;
  };

  const onDown = (e: PointerEvent) => {
    dragging = true;
    dragMoved = false;
    lastX = e.clientX;
    lastY = e.clientY;
    canvas.setPointerCapture?.(e.pointerId);
  };
  const onMove = (e: PointerEvent) => {
    if (dragging) {
      const dx = e.clientX - lastX;
      const dy = e.clientY - lastY;
      if (Math.abs(dx) + Math.abs(dy) > 2) dragMoved = true;
      lastX = e.clientX;
      lastY = e.clientY;
      yaw += dx * 0.008;
      pitch = Math.max(-1.2, Math.min(1.2, pitch + dy * 0.008));
      draw();
      return;
    }
    if (opts.onHover) {
      const hit = hitTest(e);
      const nextId = hit?.id ?? null;
      if (nextId !== hoveredId) {
        hoveredId = nextId;
        canvas.style.cursor = hit ? "pointer" : "grab";
        opts.onHover(hit ? { id: hit.id, title: hit.title, subtitle: hit.subtitle, x: hit.x, y: hit.y } : null);
        draw();
      }
    }
  };
  const onLeave = () => {
    if (hoveredId !== null) {
      hoveredId = null;
      canvas.style.cursor = "grab";
      opts.onHover?.(null);
      draw();
    }
  };
  const onUp = (e: PointerEvent) => {
    const wasMoved = dragMoved;
    dragging = false;
    canvas.releasePointerCapture?.(e.pointerId);
    if (!wasMoved && opts.onPick) {
      const hit = hitTest(e);
      if (hit) opts.onPick(hit.id);
    }
  };

  const onVis = () => {
    if (document.visibilityState === "visible") ensureLoop();
  };
  const onResize = () => draw();

  let io: IntersectionObserver | null = null;
  if (typeof IntersectionObserver !== "undefined") {
    io = new IntersectionObserver((entries) => {
      visible = entries.some((en) => en.isIntersecting);
      if (visible) ensureLoop();
    });
    io.observe(canvas);
  }

  canvas.style.cursor = "grab";
  canvas.addEventListener("pointerdown", onDown);
  canvas.addEventListener("pointerleave", onLeave);
  window.addEventListener("pointermove", onMove);
  window.addEventListener("pointerup", onUp);
  document.addEventListener("visibilitychange", onVis);
  window.addEventListener("resize", onResize);

  draw();
  if (!opts.reducedMotion) {
    rafId = requestAnimationFrame(loop);
  }

  return {
    update(next: StageScene) {
      const kindChanged = next.kind !== scene.kind;
      scene = next;
      if (kindChanged) {
        hoveredId = null;
        yaw = next.kind === "surface" ? 0.58 : next.kind === "radar" ? 0.48 : 0.62;
        pitch = next.kind === "surface" ? 0.48 : next.kind === "radar" ? 0.42 : 0.36;
      }
      draw();
    },
    setTheme(next: Theme) {
      theme = next;
      draw();
    },
    destroy() {
      destroyed = true;
      if (rafId) cancelAnimationFrame(rafId);
      io?.disconnect();
      canvas.removeEventListener("pointerdown", onDown);
      canvas.removeEventListener("pointerleave", onLeave);
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      document.removeEventListener("visibilitychange", onVis);
      window.removeEventListener("resize", onResize);
    },
  };
}
