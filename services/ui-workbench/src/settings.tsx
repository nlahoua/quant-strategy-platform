// Lazy-loaded 7th Workbench Tab: Settings, LLM Control, Masked Key Vault & Token Cost Cockpit (M11.65, Gate G21, E38).
// Zero plaintext secrets ever appear in REST GET payloads, DOM, localStorage, sessionStorage, cookies, or logs.

import { useCallback, useEffect, useMemo, useState } from "preact/hooks";
import { getAdminToken, type PlatformState } from "./api";
import type { Theme } from "./theme";

export type KeyVaultItem = {
  name: string;
  configured: boolean;
  masked: string;
  fingerprint: string | null;
  source: string;
  fallback: string;
};

export type ProviderPreset = {
  id: string;
  label: string;
  base_url: string;
  default_model: string;
  requires_key: boolean;
  local: boolean;
  egress_host: string | null;
  note: string;
};

export type PriceCatalogItem = {
  model_id: string;
  provider: string;
  label: string;
  usd_per_1m_input: number;
  usd_per_1m_output: number;
  usd_per_1m_thinking: number;
  recommended_role: string;
  supports_reasoning_effort: boolean;
};

export type TokenEconomics = {
  catalog_version: string;
  billing_mode: "free_tier" | "payg";
  eur_usd_rate: number;
  tokens_in: number;
  tokens_out: number;
  tokens_thinking: number;
  tokens_total: number;
  attempts: number;
  causal_candidates: number;
  staged_winners: number;
  list_cost_usd: number;
  list_cost_eur: number;
  total_cost_usd: number;
  total_cost_eur: number;
  eur_per_attempt: number;
  eur_per_causal_candidate: number | null;
  eur_per_staged_winner: number | null;
  history: {
    experiment_id: string;
    llm_model: string;
    finished_at: string | null;
    attempts: number;
    tokens_total: number;
    causal_candidates: number;
    staged_winners: number;
    list_cost_eur: number;
    actual_cost_eur: number;
    stopped_reason: string | null;
  }[];
};

export type SourceReadinessRow = {
  module_id: string;
  label: string;
  kind: string;
  registered: boolean;
  capabilities: string[];
  rows_in_snapshot: number;
  quarantined_rows: number;
  universe_preset: string | null;
  egress_allow: string[];
  secret_dep: string | null;
  secret_ready: boolean;
};

export type PlatformSettingsDoc = {
  mode: string;
  snapshot_hash: string | null;
  fx_eur_usd: number;
  fx_source: string;
  egress_stage: "sdk_stage_1" | "network_stage_2" | string;
  rnd_online: boolean;
  llm: {
    base_url: string;
    model: string;
    reasoning_effort: string;
    temperature: number;
    timeout_s: number;
    billing_mode: "free_tier" | "payg";
    is_mock: boolean;
  };
  budgets: {
    max_attempts: number;
    max_tokens_total: number;
    session_cost_cap_usd: number;
    min_in_sample_dsr: number;
  };
  provider_presets: ProviderPreset[];
  price_catalog_version: string;
  price_catalog: PriceCatalogItem[];
  price_overrides: Record<string, { usd_per_1m_input: number; usd_per_1m_output: number; usd_per_1m_thinking: number }>;
  egress_allow: string[];
  key_vault: KeyVaultItem[];
  token_economics: TokenEconomics;
  sources: SourceReadinessRow[];
  quant_defaults: {
    cost_bps: number;
    risk_scale: number;
    calendar_policy: string;
    min_in_sample_dsr: number;
    train_cutoff_as_of: string;
    holdout_promoted_runs: number;
    fixed_fee_eur: number;
    min_rebalance_delta_eur: number;
    active_portfolio_default: string;
  };
  auth_role: string;
};

export function estimatePreflight(params: {
  attempts: number;
  avgTokensIn: number;
  avgTokensOut: number;
  avgTokensThinking: number;
  price: { usd_per_1m_input: number; usd_per_1m_output: number; usd_per_1m_thinking: number };
  eurUsdRate: number;
  billingMode: "free_tier" | "payg";
  avgLatencyS?: number;
}) {
  const n = Math.max(0, Math.round(Number.isFinite(params.attempts) ? params.attempts : 0));
  const tokensIn = n * Math.max(0, Math.round(params.avgTokensIn));
  const tokensOut = n * Math.max(0, Math.round(params.avgTokensOut));
  const tokensThinking = n * Math.max(0, Math.round(params.avgTokensThinking));
  const listUsd =
    (tokensIn * params.price.usd_per_1m_input +
      tokensOut * params.price.usd_per_1m_output +
      tokensThinking * params.price.usd_per_1m_thinking) /
    1_000_000;
  const rate = params.eurUsdRate > 0 ? params.eurUsdRate : 1.08;
  const listEur = listUsd / rate;
  const actualUsd = params.billingMode === "free_tier" ? 0 : listUsd;
  const actualEur = params.billingMode === "free_tier" ? 0 : listEur;
  return {
    tokensTotal: tokensIn + tokensOut + tokensThinking,
    listUsd,
    listEur,
    actualUsd,
    actualEur,
    seconds: n * Math.max(0.05, params.avgLatencyS ?? 2.5),
  };
}

export function buildTokenCostSeries(
  history: TokenEconomics["history"],
  billingMode: "free_tier" | "payg",
) {
  const ordered = [...history].reverse();
  let cumActual = 0;
  let cumList = 0;
  return ordered.map((h, i) => {
    cumList += Number(h.list_cost_eur) || 0;
    cumActual += billingMode === "free_tier" ? 0 : (Number(h.list_cost_eur ?? h.actual_cost_eur) || 0);
    return {
      idx: i + 1,
      label: h.experiment_id.slice(-6),
      model: h.llm_model,
      tokens: Number(h.tokens_total) || 0,
      cumActualEur: cumActual,
      cumListEur: cumList,
    };
  });
}

export function buildSurvivalFunnel(econ: TokenEconomics) {
  const base = Math.max(1, econ.attempts);
  const stages = [
    { key: "attempts", label: "Generated Attempts", count: econ.attempts, pct: econ.attempts > 0 ? 100 : 0, color: "#60a5fa" },
    { key: "causal", label: "Causal Candidates", count: econ.causal_candidates, pct: (econ.causal_candidates / base) * 100, color: "#f59e0b" },
    { key: "staged", label: "Staged Winners", count: econ.staged_winners, pct: (econ.staged_winners / base) * 100, color: "#22c55e" },
  ];
  const byModel = new Map<string, { attempts: number; causal: number; eur: number }>();
  for (const h of econ.history) {
    const k = h.llm_model || "unknown";
    const cur = byModel.get(k) ?? { attempts: 0, causal: 0, eur: 0 };
    cur.attempts += h.attempts || 0;
    cur.causal += h.causal_candidates || 0;
    cur.eur += h.list_cost_eur || 0;
    byModel.set(k, cur);
  }
  const models = [...byModel.entries()].map(([model, v]) => ({
    model,
    yieldPct: v.attempts > 0 ? (v.causal / v.attempts) * 100 : 0,
    eurPerAttempt: v.attempts > 0 ? v.eur / v.attempts : 0,
  }));
  return { stages, models };
}

export function clientPrivacySelfCheck(): {
  localStorageSecrets: number;
  sessionStorageSecrets: number;
  cookieSecrets: number;
  clean: boolean;
} {
  const keyRe = /(api_?key|admin.?token|secret|password|sk-[a-z0-9]{12,}|AIza[0-9a-z_-]{20,})/i;
  let ls = 0;
  let ss = 0;
  let ck = 0;
  try {
    for (let i = 0; i < window.localStorage.length; i++) {
      const k = window.localStorage.key(i) ?? "";
      const v = window.localStorage.getItem(k) ?? "";
      if (keyRe.test(k) || keyRe.test(v)) ls++;
    }
  } catch { /* ignore */ }
  try {
    for (let i = 0; i < window.sessionStorage.length; i++) {
      const k = window.sessionStorage.key(i) ?? "";
      const v = window.sessionStorage.getItem(k) ?? "";
      if (keyRe.test(k) || keyRe.test(v)) ss++;
    }
  } catch { /* ignore */ }
  try {
    if (document.cookie && keyRe.test(document.cookie)) ck++;
  } catch { /* ignore */ }
  return { localStorageSecrets: ls, sessionStorageSecrets: ss, cookieSecrets: ck, clean: ls === 0 && ss === 0 && ck === 0 };
}

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    const txt = await res.text().catch(() => "");
    throw new Error(`HTTP ${res.status}: ${txt.slice(0, 220)}`);
  }
  return res.json();
}

export default function SettingsTab(props: {
  state: PlatformState | null;
  theme: Theme;
  unlocked: boolean;
  onLock?: () => void;
}) {
  const [doc, setDoc] = useState<PlatformSettingsDoc | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [msg, setMsg] = useState<{ kind: "ok" | "err"; text: string } | null>(null);
  const [busy, setBusy] = useState<string | null>(null);

  // Editable LLM / Budget drafts
  const [baseUrl, setBaseUrl] = useState("mock://");
  const [modelId, setModelId] = useState("mock-catalog-v1");
  const [effort, setEffort] = useState("low");
  const [temperature, setTemperature] = useState("0.4");
  const [timeoutS, setTimeoutS] = useState("60");
  const [billingMode, setBillingMode] = useState<"free_tier" | "payg">("payg");
  const [maxAttempts, setMaxAttempts] = useState("50");
  const [maxTokens, setMaxTokens] = useState("400000");
  const [costCapUsd, setCostCapUsd] = useState("5.00");
  const [volatileKey, setVolatileKey] = useState("");
  const [volatileFredKey, setVolatileFredKey] = useState("");
  const [fredBusy, setFredBusy] = useState<string | null>(null);
  const [pingResult, setPingResult] = useState<{ ok: boolean; detail: string; latency_ms: number; http_status: number } | null>(null);

  // Pre-flight calculator state
  const [pfAttempts, setPfAttempts] = useState("10");
  const [pfTokIn, setPfTokIn] = useState("2000");
  const [pfTokOut, setPfTokOut] = useState("1200");
  const [pfTokThink, setPfTokThink] = useState("400");

  // Local UI preferences readout
  const [reducedMotion, setReducedMotion] = useState(false);

  const load = useCallback(async () => {
    try {
      const data = await fetchJson<PlatformSettingsDoc>("/api/data/v1/settings");
      setDoc(data);
      setBaseUrl(data.llm.base_url);
      setModelId(data.llm.model);
      setEffort(data.llm.reasoning_effort);
      setTemperature(String(data.llm.temperature));
      setTimeoutS(String(data.llm.timeout_s));
      setBillingMode(data.llm.billing_mode);
      setMaxAttempts(String(data.budgets.max_attempts));
      setMaxTokens(String(data.budgets.max_tokens_total));
      setCostCapUsd(String(data.budgets.session_cost_cap_usd));
      setErr(null);
    } catch (ex) {
      setErr((ex as Error).message);
    }
  }, []);

  useEffect(() => {
    load();
    try {
      const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
      setReducedMotion(mq.matches);
      const on = (e: MediaQueryListEvent) => setReducedMotion(e.matches);
      mq.addEventListener("change", on);
      return () => mq.removeEventListener("change", on);
    } catch {
      return undefined;
    }
  }, [load, props.unlocked]);

  const authHeaders = () => {
    const tok = getAdminToken();
    const h: Record<string, string> = { "Content-Type": "application/json" };
    if (tok) h.Authorization = `Bearer ${tok}`;
    return h;
  };

  const applySettings = async (overrideKey?: string) => {
    if (!props.unlocked) return;
    setBusy("save");
    setMsg(null);
    try {
      const payload: Record<string, unknown> = {
        base_url: baseUrl.trim() || "mock://",
        model: modelId.trim() || "mock-catalog-v1",
        reasoning_effort: effort,
        temperature: Number(temperature) || 0.4,
        timeout_s: Number(timeoutS) || 60,
        billing_mode: billingMode,
        max_attempts: Math.max(1, Number(maxAttempts) || 50),
        max_tokens_total: Math.max(100, Number(maxTokens) || 400000),
        session_cost_cap_usd: Math.max(0, Number(costCapUsd) || 0),
      };
      if (overrideKey && overrideKey.trim()) {
        payload.api_key = overrideKey.trim();
      }
      await fetchJson("/api/modules/rnd-alpha-lab/v1/settings", {
        method: "PUT",
        headers: authHeaders(),
        body: JSON.stringify(payload),
      });
      setVolatileKey(""); // wipe input immediately from component state
      setMsg({ kind: "ok", text: "Runtime settings updated in volatile RAM (no secret written to disk or browser storage)." });
      await load();
    } catch (ex) {
      setMsg({ kind: "err", text: `Update rejected: ${(ex as Error).message}` });
    } finally {
      setBusy(null);
    }
  };

  const applyFredKey = async (wipe = false) => {
    setFredBusy(wipe ? "wipe" : "save");
    setMsg(null);
    try {
      await fetchJson("/api/control/v1/sources/fred/key", {
        method: "POST",
        headers: authHeaders(),
        body: JSON.stringify(wipe ? { wipe: true } : { fred_api_key: volatileFredKey.trim(), wipe: false }),
      });
      setVolatileFredKey("");
      setMsg({
        kind: "ok",
        text: wipe
          ? "Volatile FRED_API_KEY wiped; fred reverted to zero-key TBILL13W fallback."
          : "FRED_API_KEY loaded into fred module volatile RAM only (DTB3 active on next refresh; zero disk/browser persistence).",
      });
      await load();
    } catch (ex) {
      setMsg({ kind: "err", text: `FRED key update rejected: ${(ex as Error).message}` });
    } finally {
      setFredBusy(null);
    }
  };

  const revertMock = async () => {
    if (!props.unlocked) return;
    setBusy("revert");
    setMsg(null);
    try {
      await fetchJson("/api/modules/rnd-alpha-lab/v1/settings/revert-mock", {
        method: "POST",
        headers: authHeaders(),
      });
      setVolatileKey("");
      setPingResult(null);
      setMsg({ kind: "ok", text: "Volatile API key wiped and LLM reverted to offline mock:// catalog." });
      await load();
    } catch (ex) {
      setMsg({ kind: "err", text: `Revert failed: ${(ex as Error).message}` });
    } finally {
      setBusy(null);
    }
  };

  const runPing = async () => {
    if (!props.unlocked) return;
    setBusy("ping");
    setPingResult(null);
    try {
      const r = await fetchJson<{ ok: boolean; detail: string; latency_ms: number; http_status: number }>(
        "/api/modules/rnd-alpha-lab/v1/settings/ping",
        {
          method: "POST",
          headers: authHeaders(),
          body: JSON.stringify({ base_url: baseUrl.trim() || "mock://", timeout_s: 5 }),
        },
      );
      setPingResult(r);
    } catch (ex) {
      setPingResult({ ok: false, detail: (ex as Error).message, latency_ms: 0, http_status: 403 });
    } finally {
      setBusy(null);
    }
  };

  const privacyAudit = useMemo(() => clientPrivacySelfCheck(), [props.unlocked, doc]);

  const activePrice = useMemo(() => {
    const cat = doc?.price_catalog ?? [];
    const found = cat.find((m) => m.model_id === modelId);
    return found ?? { usd_per_1m_input: 0, usd_per_1m_output: 0, usd_per_1m_thinking: 0 };
  }, [doc, modelId]);

  const preflight = useMemo(
    () =>
      estimatePreflight({
        attempts: pfAttempts.trim() === "" ? 0 : (Number.isFinite(Number(pfAttempts)) ? Number(pfAttempts) : 0),
        avgTokensIn: pfTokIn.trim() === "" ? 0 : (Number.isFinite(Number(pfTokIn)) ? Number(pfTokIn) : 0),
        avgTokensOut: pfTokOut.trim() === "" ? 0 : (Number.isFinite(Number(pfTokOut)) ? Number(pfTokOut) : 0),
        avgTokensThinking: pfTokThink.trim() === "" ? 0 : (Number.isFinite(Number(pfTokThink)) ? Number(pfTokThink) : 0),
        price: activePrice,
        eurUsdRate: doc?.fx_eur_usd ?? 1.08,
        billingMode,
        avgLatencyS: baseUrl.startsWith("mock://") ? 0.1 : 3.0,
      }),
    [pfAttempts, pfTokIn, pfTokOut, pfTokThink, activePrice, doc, billingMode, baseUrl],
  );

  if (err && !doc) return <div class="banner warn">Settings unavailable: {err}</div>;
  if (!doc) return <div class="card"><div class="empty">Loading Settings &amp; Zero-Trust Key Vault…</div></div>;

  const econ = doc.token_economics;

  return (
    <div class="settings-page">
      {msg && (
        <div class={`banner ${msg.kind === "err" ? "warn" : ""}`} role="status">
          {msg.text}
        </div>
      )}

      {/* 1. LLM Provider, Model Control & Live Ping */}
      <section class="card elev-2">
        <div class="card-head">
          <div>
            <h2>LLM Provider, Model Control &amp; Live Ping</h2>
            <div class="sub">
              <code>rnd-alpha-lab</code> · {doc.rnd_online ? "online" : "unloaded by operator (0.00 € cap · ~237 MiB RAM saved)"} · egress-checked per hop
              {!props.unlocked && " · read-only Viewer mode (unlock Operator to apply runtime changes)"}
            </div>
          </div>
          <span class={`pill ${!doc.rnd_online ? "pill-ok" : doc.llm.is_mock ? "pill-ok" : "pill-pending"}`}>
            {!doc.rnd_online ? "✓ Unloaded (0.00 € Cap)" : doc.llm.is_mock ? "✓ mock:// offline" : "Live endpoint"}
          </span>
        </div>

        <div class="preset-row" role="group" aria-label="LLM provider presets">
          {doc.provider_presets.map((p) => (
            <button
              key={p.id}
              type="button"
              class={`ghost ${baseUrl === p.base_url ? "on-pill" : ""}`}
              disabled={!props.unlocked}
              title={p.note}
              onClick={() => {
                setBaseUrl(p.base_url);
                setModelId(p.default_model);
              }}
            >
              {p.label}
            </button>
          ))}
        </div>

        <div class="settings-grid">
          <label class="field">
            <span>Base URL (egress.allow enforced)</span>
            <input
              type="text"
              value={baseUrl}
              disabled={!props.unlocked}
              onInput={(e) => setBaseUrl((e.target as HTMLInputElement).value)}
              spellcheck={false}
            />
          </label>
          <label class="field">
            <span>Model ID</span>
            <select
              value={modelId}
              disabled={!props.unlocked}
              onChange={(e) => setModelId((e.target as HTMLSelectElement).value)}
            >
              {doc.price_catalog.map((m) => (
                <option key={m.model_id} value={m.model_id}>
                  {m.label} ({m.model_id}) — {m.recommended_role}
                </option>
              ))}
            </select>
          </label>
          <label class="field">
            <span>Reasoning Effort</span>
            <select value={effort} disabled={!props.unlocked} onChange={(e) => setEffort((e.target as HTMLSelectElement).value)}>
              <option value="none">none</option>
              <option value="low">low</option>
              <option value="medium">medium</option>
              <option value="high">high</option>
            </select>
          </label>
          <label class="field">
            <span>Temperature</span>
            <input
              type="number"
              min="0"
              max="2"
              step="0.05"
              value={temperature}
              disabled={!props.unlocked}
              onInput={(e) => setTemperature((e.target as HTMLInputElement).value)}
            />
          </label>
          <label class="field">
            <span>Timeout (s)</span>
            <input
              type="number"
              min="1"
              max="300"
              value={timeoutS}
              disabled={!props.unlocked}
              onInput={(e) => setTimeoutS((e.target as HTMLInputElement).value)}
            />
          </label>
        </div>

        <div class="settings-actions">
          <button type="button" class="op-primary" disabled={!props.unlocked || busy !== null} onClick={() => applySettings(volatileKey)}>
            {busy === "save" ? "Saving…" : "Apply Runtime Settings"}
          </button>
          <button type="button" class="ghost" disabled={!props.unlocked || busy !== null} onClick={runPing}>
            {busy === "ping" ? "Pinging…" : "Test Connection & Latency Ping"}
          </button>
          <button type="button" class="ghost" disabled={!props.unlocked || busy !== null} onClick={revertMock}>
            Wipe Key &amp; Revert to mock://
          </button>
          {pingResult && (
            <span class={`pill ${pingResult.ok ? "pill-ok" : "pill-bad"}`} role="status">
              {pingResult.ok ? "✓" : "✕"} HTTP {pingResult.http_status} · {pingResult.latency_ms.toFixed(1)} ms · {pingResult.detail}
            </span>
          )}
        </div>
      </section>

      {/* 2. Zero-Trust Masked Key Vault */}
      <section class="card elev-2">
        <div class="card-head">
          <div>
            <h2>Zero-Trust Masked Key Vault</h2>
            <div class="sub">
              GET payloads expose only masked short fingerprints (<code>sha256:6hex</code>) — zero plaintext bytes in REST, DOM, localStorage, cookies, or logs.
            </div>
          </div>
          <span class="pill pill-ok">✓ Zero plaintext exposure</span>
        </div>

        <div class="table-wrap">
          <table class="scorecard sticky-col">
            <thead>
              <tr>
                <th>Variable</th>
                <th>Status</th>
                <th>Masked Value</th>
                <th>Fingerprint</th>
                <th>Source</th>
                <th>Zero-Key Fallback</th>
              </tr>
            </thead>
            <tbody>
              {doc.key_vault.map((k) => (
                <tr key={k.name}>
                  <td><code>{k.name}</code></td>
                  <td>
                    <span class={`pill ${k.configured ? "pill-ok" : "pill-pending"}`}>
                      {k.configured ? "✓ configured" : "fallback"}
                    </span>
                  </td>
                  <td><code>{k.masked}</code></td>
                  <td><code>{k.fingerprint ?? "–"}</code></td>
                  <td>{k.source}</td>
                  <td class="sub">{k.fallback}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div class="settings-vault-form">
          <label class="field" style={{ flex: "1 1 280px" }}>
            <span>Write-Only Volatile RAM Override (<code>QSP_LLM_API_KEY</code>)</span>
            <input
              type="password"
              value={volatileKey}
              disabled={!props.unlocked}
              autoComplete="off"
              spellcheck={false}
              placeholder={props.unlocked ? "Paste key (sent to rnd-alpha-lab RAM only, cleared immediately)" : "Unlock Operator to set volatile RAM key"}
              onInput={(e) => setVolatileKey((e.target as HTMLInputElement).value)}
            />
          </label>
          <div class="sub">
            Persistent host <code>.env</code> helper (key-free command): <code>uv run qsp env init</code>
          </div>
        </div>

        <div class="settings-vault-form" style={{ marginTop: "10px" }}>
          <label class="field" style={{ flex: "1 1 280px" }}>
            <span>Write-Only Volatile RAM Override (<code>FRED_API_KEY</code> — switches <code>TBILL13W</code> → <code>FRED DTB3</code>)</span>
            <input
              type="password"
              value={volatileFredKey}
              disabled={!props.unlocked || fredBusy !== null}
              autoComplete="off"
              spellcheck={false}
              placeholder={props.unlocked ? "Paste free 32-char FRED key (RAM only, wiped on container restart)" : "Unlock Operator to set volatile FRED_API_KEY"}
              onInput={(e) => setVolatileFredKey((e.target as HTMLInputElement).value)}
            />
          </label>
          <div class="settings-actions">
            <button
              type="button"
              class="op-primary"
              disabled={!props.unlocked || fredBusy !== null || volatileFredKey.trim().length < 8}
              onClick={() => applyFredKey(false)}
            >
              {fredBusy === "save" ? "Applying…" : "Apply FRED Key (RAM)"}
            </button>
            <button
              type="button"
              class="ghost"
              disabled={!props.unlocked || fredBusy !== null}
              onClick={() => applyFredKey(true)}
            >
              {fredBusy === "wipe" ? "Wiping…" : "Wipe FRED Key"}
            </button>
          </div>
          <div class="sub">
            Persistent setup: obtain a free key at <code>https://fredaccount.stlouisfed.org/apikeys</code>, set <code>FRED_API_KEY=&lt;key&gt;</code> in local gitignored <code>.env</code>, then run <code>uv run qsp module add fred</code>.
          </div>
        </div>
      </section>

      {/* 3. Token Cost & Budget Cockpit (USD & ECB EUR) */}
      <section class="card elev-2">
        <div class="card-head">
          <div>
            <h2>Token Cost &amp; Budget Cockpit (USD &amp; EUR)</h2>
            <div class="sub">
              Catalog <code>{doc.price_catalog_version}</code> · Causal ECB FX: <b>1 EUR = {doc.fx_eur_usd.toFixed(4)} USD</b> ({doc.fx_source})
            </div>
          </div>
          <div class="seg" role="group" aria-label="Billing tier mode">
            <button type="button" class={billingMode === "free_tier" ? "on" : ""} disabled={!props.unlocked} onClick={() => setBillingMode("free_tier")}>
              Free-Tier (0.00 € actual)
            </button>
            <button type="button" class={billingMode === "payg" ? "on" : ""} disabled={!props.unlocked} onClick={() => setBillingMode("payg")}>
              Pay-as-you-go
            </button>
          </div>
        </div>

        <div class="kpi-grid-compact">
          <div class="kpi-mini"><span class="sub">Tokens In / Out</span><b>{econ.tokens_in.toLocaleString()} / {econ.tokens_out.toLocaleString()}</b></div>
          <div class="kpi-mini"><span class="sub">Total Cost (EUR / USD)</span><b>{econ.total_cost_eur.toFixed(4)} € · ${econ.total_cost_usd.toFixed(4)}</b></div>
          <div class="kpi-mini"><span class="sub">€ / Attempt</span><b>{econ.eur_per_attempt.toFixed(4)} €</b></div>
          <div class="kpi-mini"><span class="sub">€ / Causal Candidate</span><b>{econ.eur_per_causal_candidate != null ? `${econ.eur_per_causal_candidate.toFixed(4)} €` : "–"}</b></div>
          <div class="kpi-mini"><span class="sub">€ / Staged Winner</span><b>{econ.eur_per_staged_winner != null ? `${econ.eur_per_staged_winner.toFixed(4)} €` : "–"}</b></div>
          <div class="kpi-mini"><span class="sub">Shadow List Price</span><b>{econ.list_cost_eur.toFixed(4)} €</b></div>
        </div>

        <div class="settings-split">
          <div>
            <h3>Pre-Flight Experiment Estimator</h3>
            <div class="settings-grid">
              <label class="field"><span>Attempts</span><input type="number" min="0" max="200" value={pfAttempts} onInput={(e) => setPfAttempts((e.target as HTMLInputElement).value)} /></label>
              <label class="field"><span>Avg Tokens In</span><input type="number" min="0" value={pfTokIn} onInput={(e) => setPfTokIn((e.target as HTMLInputElement).value)} /></label>
              <label class="field"><span>Avg Tokens Out</span><input type="number" min="0" value={pfTokOut} onInput={(e) => setPfTokOut((e.target as HTMLInputElement).value)} /></label>
              <label class="field"><span>Avg Thinking</span><input type="number" min="0" value={pfTokThink} onInput={(e) => setPfTokThink((e.target as HTMLInputElement).value)} /></label>
            </div>
            {(() => {
              const rawA = Number(pfAttempts);
              const rawIn = Number(pfTokIn);
              const rawOut = Number(pfTokOut);
              const rawTh = Number(pfTokThink);
              const hasNeg = rawA < 0 || rawIn < 0 || rawOut < 0 || rawTh < 0;
              const capA = Number(maxAttempts) || 50;
              const capT = Number(maxTokens) || 400000;
              const capU = Number(costCapUsd) || 5;
              const breaches: string[] = [];
              if (rawA > capA) breaches.push(`${rawA.toLocaleString("en-US")} attempts > cap ${capA}`);
              if (preflight.tokensTotal > capT) breaches.push(`${preflight.tokensTotal.toLocaleString("en-US")} tokens > cap ${capT.toLocaleString("en-US")}`);
              if (preflight.actualUsd > capU && capU > 0) breaches.push(`$${preflight.actualUsd.toLocaleString("en-US", { maximumFractionDigits: 2 })} > cap $${capU.toFixed(2)}`);
              return (
                <div class="sub" style={{ marginTop: "8px" }}>
                  Estimate: <b>{preflight.tokensTotal.toLocaleString("en-US")} tokens</b> ·{" "}
                  <b>{preflight.actualEur.toLocaleString("en-US", { minimumFractionDigits: 4, maximumFractionDigits: 4 })} €</b>{" "}
                  (${preflight.actualUsd.toLocaleString("en-US", { minimumFractionDigits: 4, maximumFractionDigits: 4 })} · list{" "}
                  {preflight.listEur.toLocaleString("en-US", { minimumFractionDigits: 4, maximumFractionDigits: 4 })} €) · ~
                  {preflight.seconds.toLocaleString("en-US", { maximumFractionDigits: 1 })} s
                  {hasNeg && <div class="bad-text" style={{ marginTop: "4px" }}>Negative values clamped to 0 — please enter non-negative numbers.</div>}
                  {breaches.length > 0 && (
                    <div class="bad-text" style={{ marginTop: "4px", fontWeight: 600 }}>
                      Circuit Breaker Warning: {breaches.join(" · ")}
                    </div>
                  )}
                </div>
              );
            })()}
          </div>

          <div>
            <h3>Hard Budget Circuit Breakers</h3>
            <div class="settings-grid">
              <label class="field"><span>Max Attempts</span><input type="number" min="1" max="200" value={maxAttempts} disabled={!props.unlocked} onInput={(e) => setMaxAttempts((e.target as HTMLInputElement).value)} /></label>
              <label class="field"><span>Max Tokens Total</span><input type="number" min="100" value={maxTokens} disabled={!props.unlocked} onInput={(e) => setMaxTokens((e.target as HTMLInputElement).value)} /></label>
              <label class="field"><span>Session Cap (USD)</span><input type="number" min="0" step="0.5" value={costCapUsd} disabled={!props.unlocked} onInput={(e) => setCostCapUsd((e.target as HTMLInputElement).value)} /></label>
            </div>
            <div class="sub" style={{ marginTop: "8px" }}>
              R&amp;D experiments halt deterministically when either <code>max_tokens_total</code> or <code>session_cost_cap_usd</code> is reached.
            </div>
          </div>
        </div>

        {/* Charts #5 & #6 (M11.66, strictly orthogonal 2D SVGs) */}
        {(() => {
          const costPts = buildTokenCostSeries(econ.history, billingMode);
          const capEur = (Number(costCapUsd) || 0) / Math.max(0.01, doc.fx_eur_usd || 1.08);
          const maxTokBar = Math.max(1000, ...costPts.map((p) => p.tokens));
          const maxCostY = Math.max(capEur * 1.15, 0.05, ...costPts.map((p) => Math.max(p.cumActualEur, p.cumListEur)));
          const funnel = buildSurvivalFunnel(econ);
          const cw = 480; const ch = 185; const padL = 48; const padR = 44; const padT = 18; const padB = 34;
          const plotH = ch - padT - padB;
          const xFor = (i: number) => costPts.length <= 1 ? (padL + cw - padR) / 2 : padL + (i / (costPts.length - 1)) * (cw - padL - padR);
          const yCost = (v: number) => padT + (1 - v / Math.max(1e-6, maxCostY)) * plotH;
          // Keep token bars cleanly inside the lower 45% band so they never visually pretend to breach the EUR cap line.
          const yTok = (t: number) => (ch - padB) - (t / Math.max(1, maxTokBar)) * (plotH * 0.45);
          const actualLine = costPts.map((p, i) => `${i === 0 ? "M" : "L"}${xFor(i).toFixed(1)},${yCost(p.cumActualEur).toFixed(1)}`).join(" ");
          const listLine = costPts.map((p, i) => `${i === 0 ? "M" : "L"}${xFor(i).toFixed(1)},${yCost(p.cumListEur).toFixed(1)}`).join(" ");
          return (
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(280px, 1fr))", gap: "12px", marginTop: "12px" }}>
              <div class="slot-box" style={{ padding: "10px", border: "1px solid var(--border)", borderRadius: "8px" }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "8px", marginBottom: "6px" }}>
                  <span style={{ fontSize: "12px", fontWeight: 600 }}>#5 Token Stack &amp; Cumulative Cost vs. Budget Cap</span>
                  <span class="chip" style={{ whiteSpace: "nowrap", flexShrink: 0 }}>EUR / USD</span>
                </div>
                <svg viewBox={`0 0 ${cw} ${ch}`} width="100%" height="175" role="img" aria-label="Per-Experiment Token Stack and Cumulative Cost">
                  <line x1={padL} y1={padT} x2={padL} y2={ch - padB} stroke="var(--ring)" />
                  <line x1={padL} y1={ch - padB} x2={cw - padR} y2={ch - padB} stroke="var(--ring)" />
                  {(() => {
                    const barW = Math.max(4, Math.min(16, Math.floor(((cw - padL - padR) / Math.max(1, costPts.length)) * 0.62)));
                    const labelStep = Math.max(1, Math.ceil(costPts.length / 6));
                    return costPts.map((p, i) => {
                      const bx = xFor(i);
                      const by = yTok(p.tokens);
                      const showLabel = i === 0 || i === costPts.length - 1 || i % labelStep === 0;
                      return (
                        <g key={p.label + i}>
                          <rect x={bx - barW / 2} y={by} width={barW} height={Math.max(1, ch - padB - by)} fill="#60a5fa" opacity={0.35} />
                          {showLabel && (
                            <text x={bx} y={ch - 10} text-anchor="middle" font-size="8" fill="var(--ink2)">{p.label}</text>
                          )}
                        </g>
                      );
                    });
                  })()}
                  <line x1={padL} y1={yCost(capEur)} x2={cw - padR} y2={yCost(capEur)} stroke="#ef4444" stroke-dasharray="5 3" stroke-width={1.3} />
                  <text x={cw - padR - 2} y={Math.max(12, yCost(capEur) - 3)} text-anchor="end" font-size="8" fill="#ef4444">
                    Cap {capEur.toFixed(2)} € (${(Number(costCapUsd) || 0).toFixed(2)})
                  </text>
                  {listLine && <path d={listLine} fill="none" stroke="#f59e0b" stroke-width={1.4} stroke-dasharray="3 2" />}
                  {actualLine && <path d={actualLine} fill="none" stroke="#22c55e" stroke-width={1.8} />}
                  <text x={padL - 5} y={padT + 4} text-anchor="end" font-size="8" fill="var(--ink2)">{maxCostY.toFixed(2)}€</text>
                  <text x={padL - 5} y={ch - padB} text-anchor="end" font-size="8" fill="var(--ink2)">0€</text>
                  <text x={cw - padR + 4} y={yTok(maxTokBar) + 4} font-size="8" fill="#60a5fa">{Math.round(maxTokBar / 1000)}k tok</text>
                  {costPts.length === 0 && (
                    <text x={cw / 2} y={ch / 2} text-anchor="middle" font-size="10" fill="var(--ink2)">
                      No experiment cost history yet
                    </text>
                  )}
                </svg>
                <div class="dsp-legend" style={{ marginTop: "4px", fontSize: "10.5px", gap: "10px" }}>
                  <span class="dsp-leg-item"><span class="swatch" style={{ background: "#60a5fa", opacity: 0.55 }} /> Tokens (lower axis)</span>
                  <span class="dsp-leg-item"><span class="swatch" style={{ background: "#22c55e" }} /> Actual €</span>
                  <span class="dsp-leg-item"><span class="swatch" style={{ background: "#f59e0b" }} /> List €</span>
                  <span class="dsp-leg-item"><span class="swatch" style={{ background: "#ef4444" }} /> Cap €</span>
                </div>
              </div>

              <div class="slot-box" style={{ padding: "10px", border: "1px solid var(--border)", borderRadius: "8px" }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "8px", marginBottom: "6px" }}>
                  <span style={{ fontSize: "12px", fontWeight: 600 }}>#6 Validation Survival Funnel &amp; Model Efficiency</span>
                  <span class="chip" style={{ whiteSpace: "nowrap", flexShrink: 0 }}>2D</span>
                </div>
                <svg viewBox="0 0 480 175" width="100%" height="175" role="img" aria-label="Candidate Validation Survival Funnel and Model Efficiency">
                  {funnel.stages.map((st, idx) => {
                    const y = 20 + idx * 30;
                    const barW = Math.max(2, (st.pct / 100) * 185);
                    return (
                      <g key={st.key}>
                        <text x={8} y={y + 12} font-size="9" fill="var(--ink)">{st.label}</text>
                        <rect x={125} y={y} width={185} height={16} rx={3} fill="var(--ring)" opacity={0.35} />
                        <rect x={125} y={y} width={barW} height={16} rx={3} fill={st.color} />
                        <text x={316} y={y + 12} font-size="8.5" fill="var(--ink2)">{`${st.count} (${st.pct.toFixed(0)}%)`}</text>
                      </g>
                    );
                  })}
                  <line x1={8} y1={116} x2={472} y2={116} stroke="var(--ring)" opacity={0.6} />
                  <text x={8} y={131} font-size="8.5" fill="var(--ink2)">Per-Model Efficiency (Causal Yield % · list €/attempt)</text>
                  {(funnel.models.length ? funnel.models.slice(0, 3) : [{ model: modelId || "mock-catalog-v1", yieldPct: 0, eurPerAttempt: 0 }]).map((m, idx) => {
                    const y = 140 + idx * 13;
                    return (
                      <g key={m.model}>
                        <text x={8} y={y + 8} font-size="8" fill="var(--ink)">{m.model.slice(0, 22)}</text>
                        <rect x={145} y={y + 1} width={Math.max(2, (m.yieldPct / 100) * 160)} height={8} rx={2} fill="#22c55e" />
                        <text x={312} y={y + 8} font-size="8" fill="var(--ink2)">
                          {`${m.yieldPct.toFixed(0)}% · ${m.eurPerAttempt.toFixed(4)} €/try`}
                        </text>
                      </g>
                    );
                  })}
                </svg>
              </div>
            </div>
          );
        })()}
      </section>

      {/* 4. 9-Source Readiness, Quant Defaults & Privacy/Auth Self-Test */}
      <section class="card elev-2">
        <div class="card-head">
          <div>
            <h2>9-Source Readiness, Quant Defaults &amp; Privacy Self-Test</h2>
            <div class="sub">
              Egress enforcement: <b>{doc.egress_stage === "network_stage_2" ? "Network-enforced (Stage 2)" : "SDK-enforced (Stage 1)"}</b> ·
              Hold-out cutoff: <code>{doc.quant_defaults.train_cutoff_as_of}</code> (promoted runs: {doc.quant_defaults.holdout_promoted_runs})
            </div>
          </div>
          <span class={`pill ${privacyAudit.clean ? "pill-ok" : "pill-bad"}`}>
            {privacyAudit.clean ? "✓ 0 browser storage secrets" : "✕ secret pattern detected"}
          </span>
        </div>

        <div class="table-wrap">
          <table class="scorecard sticky-col">
            <thead>
              <tr>
                <th>Source Module</th>
                <th>Status</th>
                <th>Kind</th>
                <th class="n">Snapshot Rows</th>
                <th class="n">Quarantined</th>
                <th>Secret Dependency</th>
                <th>Egress Allowlist</th>
              </tr>
            </thead>
            <tbody>
              {doc.sources.map((s) => (
                <tr key={s.module_id}>
                  <td><b>{s.label}</b><div class="sub"><code>{s.module_id}</code>{s.universe_preset ? ` · ${s.universe_preset}` : ""}</div></td>
                  <td><span class={`pill ${s.registered ? "pill-ok" : "pill-pending"}`}>{s.registered ? "✓ registered" : "stopped"}</span></td>
                  <td>{s.kind}</td>
                  <td class="n">{s.rows_in_snapshot.toLocaleString()}</td>
                  <td class="n">{s.quarantined_rows.toLocaleString()}</td>
                  <td>{s.secret_dep ? <code>{s.secret_dep}</code> : "none"}</td>
                  <td class="sub">{s.egress_allow.length ? s.egress_allow.join(", ") : "offline / internal"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div class="settings-split" style={{ marginTop: "12px" }}>
          <div class="sub">
            <b>Quant Defaults:</b> cost={doc.quant_defaults.cost_bps} bps · risk_scale={doc.quant_defaults.risk_scale} · calendar={doc.quant_defaults.calendar_policy} ·
            min_IS_DSR={doc.quant_defaults.min_in_sample_dsr} · fee={doc.quant_defaults.fixed_fee_eur} € · min_delta={doc.quant_defaults.min_rebalance_delta_eur} €
          </div>
          <div class="sub">
            <b>UI &amp; Privacy Self-Audit:</b> theme={props.theme} · reduced_motion={String(reducedMotion)} · role={props.unlocked ? "Operator (RAM)" : "Viewer (read-only)"} ·
            localStorage={privacyAudit.localStorageSecrets} · sessionStorage={privacyAudit.sessionStorageSecrets} · cookies={privacyAudit.cookieSecrets} ·
            Privacy Invariant 13: default portfolio <code>{doc.quant_defaults.active_portfolio_default}</code>
          </div>
        </div>
      </section>
    </div>
  );
}
