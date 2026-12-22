// Validated reference palette (dataviz skill, references/palette.md). Categorical slots are assigned in
// fixed order and follow the entity: a strategy keeps its colour when others are filtered out.

export const CATEGORICAL_LIGHT = [
  "#257de0", "#f47230", "#00b894", "#c98a00", "#d9468f", "#008a17",
  "#6a4ce2", "#dc2626", "#0891b2", "#7c3aed", "#65a30d", "#b45309",
];
export const CATEGORICAL_DARK = [
  "#38bdf8", "#fb923c", "#2dd4bf", "#facc15", "#f472b6", "#4ade80",
  "#a78bfa", "#f87171", "#22d3ee", "#c084fc", "#a3e635", "#fbbf24",
];

export type Theme = "light" | "dark";

export function readWindowTheme(): Theme | null {
  if (typeof window === "undefined") return null;
  const m = /(?:^|;)qsp_theme=(light|dark)(?:;|$)/.exec(window.name || "");
  return m ? (m[1] as Theme) : null;
}

export function writeWindowTheme(t: Theme): void {
  if (typeof window === "undefined") return;
  const cleaned = (window.name || "").replace(/(?:^|;)qsp_theme=(?:light|dark)/g, "").replace(/^;+|;+$/g, "");
  window.name = cleaned ? `${cleaned};qsp_theme=${t}` : `qsp_theme=${t}`;
}

export function currentTheme(): Theme {
  const forced = document.documentElement.dataset.theme as Theme | undefined;
  if (forced === "light" || forced === "dark") return forced;
  const saved = readWindowTheme();
  if (saved) return saved;
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

const slotByModule = new Map<string, number>();

/** Colour of a strategy: its manifest colour if it is a palette slot, else the next free slot (stable). */
export function seriesColor(moduleId: string, manifestColor: string | null, theme: Theme): string {
  let slot = slotByModule.get(moduleId);
  if (slot === undefined) {
    const declared = manifestColor ? CATEGORICAL_LIGHT.indexOf(manifestColor.toLowerCase()) : -1;
    const used = new Set(slotByModule.values());
    slot = declared >= 0 && !used.has(declared) ? declared : CATEGORICAL_LIGHT.findIndex((_, i) => !used.has(i));
    if (slot < 0) slot = slotByModule.size % CATEGORICAL_LIGHT.length;
    slotByModule.set(moduleId, slot);
  }
  return (theme === "dark" ? CATEGORICAL_DARK : CATEGORICAL_LIGHT)[slot];
}

export function chrome(theme: Theme) {
  return theme === "dark"
    ? { surface: "#191919", ink: "#efefef", ink2: "#9c9c9c", grid: "#303030", axis: "#474747", mid: "#383838" }
    : { surface: "#ffffff", ink: "#191919", ink2: "#666666", grid: "#e7e7e7", axis: "#c2c2c2", mid: "#efefef" };
}

// Diverging blue <-> red with a neutral grey midpoint (correlation -1 .. +1).
export function divergingStops(theme: Theme): string[] {
  const c = chrome(theme);
  return ["#1757ac", "#519ced", c.mid, "#f18a8a", "#c42f30"];
}
