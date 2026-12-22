// Typed client for the gateway routes. Everything goes through /api/* – the workbench never talks to a
// module or a source directly.
//
// Operator token is stored strictly in volatile module RAM (never persisted in browser storage or cookies).

let adminTokenRam: string | null = null;

export function getAdminToken(): string | null {
  return adminTokenRam;
}

const getCache = new Map<string, { exp: number; data: unknown }>();
const inFlight = new Map<string, Promise<unknown>>();
const MAX_CACHE_ENTRIES = 128;

export function invalidateApiCache(prefix?: string): void {
  if (!prefix) {
    getCache.clear();
    inFlight.clear();
    return;
  }
  for (const k of [...getCache.keys()]) {
    if (k.includes(prefix)) getCache.delete(k);
  }
  for (const k of [...inFlight.keys()]) {
    if (k.includes(prefix)) inFlight.delete(k);
  }
}

function getCacheTtlMs(path: string): number {
  if (path.includes("/auth/whoami") || path.includes("/pipeline/")) return 0;
  if (path.startsWith("/api/control/v1/modules") || path.startsWith("/api/control/v1/topology")) return 2_000;
  if (path.startsWith("/api/control/v1/context") || path.startsWith("/api/data/v1/state")) return 2_000;
  return 12_000;
}

export function setAdminToken(t: string | null): void {
  const trimmed = t?.trim();
  const next = trimmed ? trimmed : null;
  if (next !== adminTokenRam) {
    adminTokenRam = next;
    // Privacy Invariant 13: immediately wipe all cached responses on lock/unlock boundary.
    invalidateApiCache();
  }
}

export function isOperatorUnlocked(): boolean {
  return adminTokenRam !== null;
}

export type Provenance = {
  data_mode: string;
  data_origin?: string;
  snapshot_hash: string;
  rng_seed: number | null;
  module_version: string;
  run_id: string;
  as_of: string;
};

export type StrategyKpis = {
  module_id: string;
  label: string;
  color: string | null;
  cagr: number | null;
  ann_vol: number | null;
  sharpe: number | null;
  sortino: number | null;
  max_drawdown: number | null;
  calmar: number | null;
  psr: number | null;
  dsr: number | null;
  n_trials: number;
  verdict: "green" | "yellow" | "red" | "grey";
  gross_sharpe?: number | null;
  waterfall?: WaterfallRow[];
  breakeven_cost_bps: number | null;
  ann_turnover: number | null;
  avg_gross_exposure: number | null;
  hit_rate: number | null;
  n_obs: number;
  provenance: Provenance;
};

export type Light = "green" | "yellow" | "red" | "grey";
export type Decision = "fund" | "watch" | "reject" | "insufficient_data";
export type ValidationRow = {
  module_id: string;
  pbo: number | null;
  prob_oos_loss: number | null;
  oos_is_sharpe: number | null;
  walk_forward_windows: number;
  capacity_half_sharpe: number | null;
  n_trials: number;
  grid_size: number;
  criteria: Record<string, Light>;
  decision: Decision;
};
export type Validation = { strategies: ValidationRow[] };

export type Summary = {
  params: Record<string, unknown>;
  mixed_data_modes: boolean;
  period: { start: string; end: string; n: number; periods_per_year: number };
  strategies: StrategyKpis[];
};

export type Curve = { t: number[]; v: number[] };
export type Series = {
  module_id: string;
  label: string;
  color: string | null;
  data_mode: string;
  points_raw: number;
  equity: Curve;
  drawdown: Curve;
};
export type Timeseries = { series: Series[]; max_points: number; mixed_data_modes: boolean };
export type Correlations = { modules: string[]; matrix: (number | null)[][]; n_obs: number };

export type Module = {
  module_id: string;
  kind: string;
  version: string;
  contract?: string;
  description?: string;
  capabilities_required: string[];
  capabilities_provided: string[];
  data_modes?: string[];
  trials?: number;
  ttl_remaining: number;
  ttl_seconds?: number;
  heartbeats: number;
  address: string;
  observed_zone?: string | null;
  read_ceiling?: string | null;
  registered_at?: string;
  ui: { label: string; color: string };
};

export type PlatformState = {
  mode: string;
  rng_seed: number;
  active_snapshots: Record<string, string>;
  replay_snapshot: string | null;
  routing?: Record<string, string> | null;
};

export type Calibration = {
  n: number;
  band: [number, number];
  null_green_rate: number;
  null_green_rate_garch: number;
  best_of: number;
  best_of_green_uncorrected: number;
  best_of_green_dsr: number;
  power: number;
  strong_signal_sr: number;
  passed: boolean;
};

export type Revision = {
  symbol: string;
  event_time: string;
  versions: { knowledge_time: string; close: number; visible: boolean }[];
};

export type Controls = {
  costBps: number;
  riskScale: number;
  asOf: string | null; // ISO date; null = latest
  calendarPolicy: string;
  dataMode: "current" | "any";
  allowMixed: boolean;
  resolution: "1d" | "1h";
  aum: number; // dollars for square-root impact; 0 = linear costs only
};

// ---- M5.5 types: auth, math-spec, evaluation, trials, data health, operator -------------------------------

export type WhoAmI = {
  principal: string;
  kind: string;
};

export type MathSection = {
  id: string;
  title: string;
  latex_blocks: string[];
  prose: string;
  source_ref: string;
};

export type MathKpi = {
  key: string;
  label: string;
  formula_latex: string;
  target_range: string;
  red_flag: string;
  value_sim: number | null;
  value_live: number | null;
  measured: number | null;
  unit: string;
  status: Light;
};

export type WaterfallRow = Record<string, unknown>;

export type MathSpec = {
  module_id: string;
  title: string;
  archetype: string;
  calendar: number;
  data_mode: string | null;
  sections: MathSection[];
  kpis: MathKpi[];
  waterfall: WaterfallRow[];
};

export type TrialEntry = {
  ts?: string;
  config_id?: string;
  params?: Record<string, unknown>;
  sharpe?: number | null;
  n_obs?: number;
  hash?: string;
  prev_hash?: string;
  [key: string]: unknown;
};

export type TrialsResponse = {
  module_id: string;
  intact: boolean;
  lines: number;
  n_trials: number;
  evaluations?: number;
  declared?: number;
  latest?: TrialEntry[];
};

export type CostScenario = {
  name: string;
  cost_bps: number;
  sharpe: number | null;
  cagr: number | null;
};

export type PostPublicationSlice = {
  start?: string;
  end?: string;
  n?: number;
  sharpe?: number | null;
  cagr?: number | null;
  max_drawdown?: number | null;
};

export type FactorAttribution = {
  model?: string;
  alpha_ann?: number | null;
  alpha_t?: number | null;
  r2?: number | null;
  adj_r2?: number | null;
  n?: number;
  n_obs?: number;
  start?: string;
  end?: string;
  coef?: Record<string, number | null>;
  t_nw?: Record<string, number | null>;
  significant?: string[];
};

export type FoldRow = {
  fold: number;
  is_from?: string | null;
  is_to?: string | null;
  oos_from?: string | null;
  oos_to?: string | null;
  chosen: string;
  is_sharpe: number | null;
  oos_sharpe: number | null;
  oos_rank?: number | null;
  oos_rank_pct: number | null;
  n_configs?: number | null;
  switched: boolean;
};

export type FoldParamDrift = {
  min: number;
  max: number;
  mean: number;
  std: number;
  changed: boolean;
  values: (number | null)[];
};

export type FoldStability = {
  n_folds: number;
  n_switches: number;
  switch_rate: number | null;
  parameter_stability: number | null;
  positive_oos_fold_share: number | null;
  median_oos_rank_pct: number | null;
  dominant_config_id: string | null;
  dominant_config_share: number | null;
  folds: FoldRow[];
  param_drift: Record<string, FoldParamDrift>;
};

export type RegimeBucketMetrics = {
  n_obs: number;
  share: number;
  ann_return: number | null;
  ann_vol: number | null;
  sharpe: number | null;
  hit_rate: number | null;
  max_drawdown: number | null;
  cvar_95: number | null;
  mean_excess: number | null;
};

export type TailCorrelation = {
  causal: boolean;
  full_corr: number | null;
  left_tail_10pct_corr: number | null;
  left_tail_n: number;
  right_tail_10pct_corr: number | null;
  right_tail_n: number;
  tail_contagion_delta: number | null;
};

export type RegimeDecomposition = {
  lag: number;
  causal: boolean;
  reference_source: string;
  n_obs: number;
  vol_labeled_obs: number;
  vol_regimes: Record<string, RegimeBucketMetrics>;
  spectral_labeled_obs: number;
  spectral_regimes: Record<string, RegimeBucketMetrics>;
  tail_correlation: TailCorrelation | null;
};

export type RegimeCorrelationMatrix = {
  modules: string[];
  matrix: (number | null)[][];
  n_obs: number;
  mean_offdiag_corr: number | null;
  causal: boolean;
};

export type MultiStrategyRegimeCorrelations = {
  reference_source: string;
  lag: number;
  full: RegimeCorrelationMatrix;
  calm_normal: RegimeCorrelationMatrix;
  stressed: RegimeCorrelationMatrix;
  left_tail_10pct: RegimeCorrelationMatrix;
};

export type SharpeDiffTest = {
  n_obs: number;
  periods_per_year: number;
  sr_a_per: number | null;
  sr_b_per: number | null;
  delta_sr_per: number | null;
  sr_a_ann: number | null;
  sr_b_ann: number | null;
  delta_sr_ann: number | null;
  corr: number | null;
  jkm_se_per: number | null;
  jkm_se_ann: number | null;
  jkm_z: number | null;
  jkm_p_value: number | null;
  lw_hac_lags: number;
  lw_hac_se_per: number | null;
  lw_hac_se_ann: number | null;
  lw_hac_z: number | null;
  lw_hac_p_value: number | null;
  ci95_ann: (number | null)[];
  significant_5pct: boolean;
  significant_1pct: boolean;
};

export type PairedKpis = {
  sharpe: number | null;
  cagr: number | null;
  ann_vol: number | null;
  max_drawdown: number | null;
  sortino: number | null;
  calmar: number | null;
  cvar_95: number | null;
  hit_rate: number | null;
  ann_turnover: number | null;
};

export type CompareDiffResponse = {
  params: Record<string, unknown>;
  period: { start: string; end: string; n: number; bucket: string; periods_per_year: number };
  champion: string;
  challenger: string;
  modules: { module_id: string; label: string }[];
  mixed_data_modes: boolean;
  diff: {
    champion_label: string;
    challenger_label: string;
    test: SharpeDiffTest;
    kpis_champion: PairedKpis;
    kpis_challenger: PairedKpis;
    active: {
      ann_return: number | null;
      tracking_error: number | null;
      information_ratio: number | null;
      win_rate: number | null;
      correlation: number | null;
    };
    relative_wealth: {
      t: string[];
      epoch: number[];
      ratio: (number | null)[];
      champion_eq: (number | null)[];
      challenger_eq: (number | null)[];
    };
  };
  regime_champion: RegimeDecomposition;
  regime_challenger: RegimeDecomposition;
  regime_correlations: MultiStrategyRegimeCorrelations;
};

export type EvaluationDoc = {
  module_id: string;
  label: string;
  color: string | null;
  cost_bps: number;
  risk_scale: number;
  aum: number;
  period: { start: string; end: string; n: number; bucket: string; periods_per_year: number };
  kpis: {
    performance: Record<string, number | null>;
    risk: Record<string, number | null>;
    robustness: {
      psr: number | null;
      dsr: number | null;
      n_trials: number;
      var_sr_trials: number | null;
      sharpe_t: number | null;
      sharpe_se_lo: number | null;
      sharpe_ci95?: { lo: number | null; hi: number | null; n_boot: number; mean_block: number | null };
    };
    relative?: Record<string, number | null>;
    implementability?: Record<string, number | null>;
    n_obs: number;
    periods_per_year: number;
  };
  walk_forward: {
    oos_is_sharpe?: number | null;
    oos_sharpe?: number | null;
    is_sharpe?: number | null;
    windows?: Record<string, unknown>[];
    [key: string]: unknown;
  };
  pbo: {
    pbo?: number | null;
    prob_oos_loss?: number | null;
    n_splits?: number;
    [key: string]: unknown;
  };
  capacity: {
    capacity_half_sharpe?: number | null;
    sharpe_no_impact?: number | null;
    points?: { aum: number; sharpe: number | null }[];
    [key: string]: unknown;
  };
  factor_attribution: FactorAttribution;
  fold_stability?: FoldStability;
  regime_decomposition?: RegimeDecomposition;
  cost_scenarios: CostScenario[];
  criteria_values: Record<string, number | null>;
  verdict: {
    criteria: Record<string, Light>;
    headline: Light;
    decision: Decision;
  };
  trials: { n_trials: number; evaluations?: number; var_sr?: number | null; grid_size?: number };
  benchmark_label?: string | null;
  provenance: Provenance;
  params: Record<string, unknown>;
  diagnostics: Record<string, unknown>;
  post_publication?: PostPublicationSlice;
  math_spec?: MathSpec;
  generated_at: string;
};

export type SnapshotCapability = {
  rows: number;
  min_event_time: string;
  max_event_time: string;
  max_knowledge_time?: string;
  symbols: number;
  revisions?: number;
  quarantined: number;
  source: string | null;
  data_mode?: string;
  partitions?: string[];
};

export type SnapshotManifest = {
  snapshot_hash: string;
  data_mode: string;
  rng_seed: number | null;
  routing?: Record<string, string> | null;
  capabilities: Record<string, SnapshotCapability>;
  max_event_time: string;
  quarantined: number;
  created_at: string;
  frozen?: boolean;
};

export type QuarantineCap = {
  rows: number;
  distinct_rows: number;
  deliveries: number;
  reasons: Record<string, number>;
  latest: Record<string, unknown>[];
};

export type QuarantineResponse = {
  capabilities: Record<string, QuarantineCap>;
  total_distinct: number;
};

export type LedgerHealth = {
  intact: boolean;
  lines: number;
  n_trials: number;
  evaluations: number;
};

export type DataHealthResponse = {
  state: PlatformState;
  active_snapshot: string | null;
  snapshots: SnapshotManifest[];
  quarantine: QuarantineResponse;
  ledgers: Record<string, LedgerHealth>;
};

export type RndAttempt = {
  attempt: number;
  candidate_id: string;
  title?: string;
  llm_model: string;
  prompt_sha256: string;
  response_sha256: string;
  code_sha256: string;
  ts: string;
  outcome: "rejected_ast" | "rejected_sandbox" | "timeout" | "lookahead" | "below_bar" | "staged" | string;
  reason: string;
  in_sample_sharpe: number | null;
  in_sample_sharpe_period: number | null;
  in_sample_dsr: number | null;
  breakeven_bps: number | null;
  ann_turnover: number | null;
  n_obs: number;
  tokens_in: number;
  tokens_out: number;
  latency_ms: number;
  staged_module_id: string;
};

export type RndStagedCandidate = {
  module_id: string;
  experiment_id: string;
  attempt: number;
  candidate_id?: string;
  title?: string;
  llm_model: string;
  train_cutoff_as_of: string;
  code_sha256: string;
  trials: number;
  in_sample_sharpe: number | null;
  in_sample_dsr: number | null;
  breakeven_bps: number | null;
  ann_turnover?: number | null;
  max_drawdown?: number | null;
};

export type RndExperiment = {
  experiment_id: string;
  run_id?: string;
  status?: string;
  train_cutoff_as_of?: string;
  created_at?: string;
  finished_at?: string;
  llm_model?: string;
  fallback_used?: boolean;
  cost_bps?: number;
  min_in_sample_dsr?: number;
  max_attempts?: number;
  max_tokens_total?: number;
  var_sr_period?: number | null;
  n_attempts?: number;
  tokens_in?: number;
  tokens_out?: number;
  counts?: Record<string, number>;
  staged?: RndStagedCandidate[];
  attempts?: RndAttempt[];
  error?: string;
};

export type RndSummaryResponse = {
  train_cutoff_as_of: string | null;
  experiments: RndExperiment[];
  totals: {
    experiments: number;
    attempts: number;
    tokens_total: number;
    outcomes: Record<string, number>;
  };
  staged: RndStagedCandidate[];
  ledger: LedgerHealth & { distinct_configs?: number; declared?: number; var_sr?: number | null; head?: string };
  holdout_budget: {
    promoted_runs: number;
    runs: { module_id: string; run_id: string; as_of: string; data_mode: string; snapshot_hash: string }[];
  };
};

export type DspPulse = {
  symbol: string;
  spectral_entropy: number;
  spectral_snr_db: number;
  spectrum_regime: "structured" | "mixed" | "noisy";
  cusum_pos: number;
  cusum_neg: number;
  cusum_recent_alarms_20d: number;
  kalman_velocity_z: number;
};

export type DspIndexSeries = {
  id: string;
  label: string;
  color: string;
  proxy: string;
  n: number;
  t: number[];
  v: (number | null)[];
  d: (number | null)[];
};

export type DspGraphNode = {
  id: string;
  signal: number;
  laplacian_residual: number;
  smoothed_signal: number;
  degree: number;
};

export type DspGraphEdge = {
  source: string;
  target: string;
  corr: number;
  distance: number;
  weight: number;
};

export type DspRmtSummary = {
  q_mp: number;
  lambda_plus: number;
  n_signal_eigs: number;
  n_noise_eigs: number;
  denoised_pct: number;
  min_eig: number;
  raw_eigs: (number | null)[];
  denoised_eigs: (number | null)[];
};

export type DspSignalLab = {
  time_domain: {
    t: number[];
    price: (number | null)[];
    kalman?: (number | null)[];
    butterworth?: (number | null)[];
    supersmoother?: (number | null)[];
    ema?: (number | null)[];
    sma?: (number | null)[];
    sosfiltfilt_lookahead?: (number | null)[];
    velocity_z?: (number | null)[];
    lookahead_diagnostic_only: boolean;
    lookahead_warning: string;
  };
  bode: {
    cutoff_period: number;
    freq_cpd: (number | null)[];
    period_bars?: (number | null)[];
    butterworth_mag_db?: (number | null)[];
    butterworth_gd?: (number | null)[];
    bessel_mag_db?: (number | null)[];
    bessel_gd?: (number | null)[];
    supersmoother_mag_db?: (number | null)[];
    supersmoother_gd?: (number | null)[];
    ema_mag_db?: (number | null)[];
    ema_gd?: (number | null)[];
    sma_mag_db?: (number | null)[];
    sma_gd?: (number | null)[];
  };
  modwt: {
    wavelet: string;
    t: number[];
    d1?: (number | null)[];
    d2?: (number | null)[];
    d3?: (number | null)[];
    d4?: (number | null)[];
    smooth?: (number | null)[];
    latest_energy_shares: (number | null)[];
  };
  spectrum: {
    psd_freq: (number | null)[];
    psd_db: (number | null)[];
    latest_entropy?: number | null;
    latest_snr_db?: number | null;
    t: number[];
    rolling_entropy: (number | null)[];
    rolling_snr_db?: (number | null)[];
    cusum_pos?: (number | null)[];
    cusum_neg?: (number | null)[];
    cusum_threshold?: number;
    cusum_alarms: { t: number; dir: number }[];
  };
  graph: {
    n_obs: number;
    fiedler_lambda2: number;
    nodes: DspGraphNode[];
    edges: DspGraphEdge[];
    rmt: DspRmtSummary | null;
  };
};

export type DspIndicesResponse = {
  as_of: string;
  snapshot_hash: string;
  focus: string;
  indices: DspIndexSeries[];
  signal_lab: DspSignalLab;
};

export type RegimePulse = {
  as_of: string;
  snapshot_hash: string;
  us_rf: { series: string; value: number; event_time: string | null } | null;
  eu_rf: { series: string; value: number; event_time: string | null } | null;
  funding: { window_days: number; mean_rate: number; annualized: number; crowding: string; n: number } | null;
  vol: {
    symbol: string;
    vol_20d_ann: number;
    vol_252d_ann: number;
    ratio: number;
    regime: "calm" | "normal" | "stressed";
    calendar: number;
  } | null;
  dsp?: DspPulse | null;
};

export type PortfolioMetaResponse = {
  portfolio_id: string;
  base_currency: string;
  valuation_date: string;
  stated_total_eur: number | null;
  authoritative_total_eur: number;
  discrepancy_eur: number | null;
  is_private: boolean;
  position_count?: number;
  warnings: string[];
  available_portfolios: string[];
  as_of: string;
};

export type DataModeName = "simulated" | "online" | "hybrid" | "replay";

export type ModeBody = {
  mode: DataModeName;
  snapshot_hash?: string | null;
  rng_seed?: number | null;
  routing?: Record<string, string> | null;
};

export type PipelineRunBody = {
  modules?: string[] | null;
  refresh?: boolean;
  as_of?: string | null;
};

export type PipelineStatus = {
  pipeline_id: string;
  modules: string[] | null;
  refresh: boolean;
  status: string;
  started_at: string;
  finished_at: string | null;
  data_mode: string | null;
  snapshot_hash: string | null;
  as_of: string | null;
  steps: { step: string; ts: string; [key: string]: unknown }[];
  runs: Record<string, unknown>;
  error: string | null;
};

export class ApiError extends Error {
  constructor(public status: number, public body: any) {
    super(
      typeof body?.detail === "string"
        ? body.detail
        : body?.message ?? body?.detail?.message ?? `HTTP ${status}`,
    );
  }
}

async function request<T>(path: string, init: RequestInit = {}, tokenOverride?: string | null): Promise<T> {
  const token = tokenOverride !== undefined ? tokenOverride : adminTokenRam;
  const method = (init.method ?? "GET").toUpperCase();
  const canCache = method === "GET" && tokenOverride === undefined && !init.signal;
  const ttl = canCache ? getCacheTtlMs(path) : 0;
  const cacheKey = `${token ? "adm" : "pub"}:${path}`;

  if (canCache && ttl > 0) {
    const hit = getCache.get(cacheKey);
    if (hit && hit.exp > Date.now()) {
      return hit.data as T;
    }
    const inflight = inFlight.get(cacheKey);
    if (inflight) {
      return inflight as Promise<T>;
    }
  }

  const exec = (async (): Promise<T> => {
    const headers: Record<string, string> = { Accept: "application/json" };
    if (init.body !== undefined) headers["Content-Type"] = "application/json";
    if (token) headers["Authorization"] = `Bearer ${token}`;
    const resp = await fetch(path, { ...init, headers: { ...headers, ...(init.headers as Record<string, string> | undefined) } });
    const body = await resp.json().catch(() => null);
    if (!resp.ok) throw new ApiError(resp.status, body);
    if (method !== "GET") {
      invalidateApiCache();
    } else if (canCache && ttl > 0) {
      if (getCache.size >= MAX_CACHE_ENTRIES) {
        const firstKey = getCache.keys().next().value;
        if (firstKey !== undefined) getCache.delete(firstKey);
      }
      getCache.set(cacheKey, { exp: Date.now() + ttl, data: body });
    }
    return body as T;
  })();

  if (canCache && ttl > 0) {
    inFlight.set(cacheKey, exec);
    exec.finally(() => {
      if (inFlight.get(cacheKey) === exec) inFlight.delete(cacheKey);
    });
  }
  return exec;
}

const get = <T>(path: string, tokenOverride?: string | null, signal?: AbortSignal) =>
  request<T>(path, { method: "GET", ...(signal ? { signal } : {}) }, tokenOverride);
const post = <T>(path: string, data: unknown) => request<T>(path, { method: "POST", body: JSON.stringify(data) });
const put = <T>(path: string, data: unknown) => request<T>(path, { method: "PUT", body: JSON.stringify(data) });

export function compareQuery(c: Controls): string {
  const q = new URLSearchParams({
    cost_bps: String(c.costBps),
    risk_scale: String(c.riskScale),
    calendar_policy: c.calendarPolicy,
    data_mode: c.dataMode,
    allow_mixed_modes: String(c.allowMixed),
  });
  if (c.asOf) q.set("as_of", `${c.asOf}T23:59:59Z`);
  if (c.aum > 0) q.set("aum", String(c.aum));
  return q.toString();
}

export type DataQualityDoc = {
  status: "healthy" | "warning" | string;
  as_of: string;
  symbols_checked: number;
  stale_session_limit?: number;
  split_cliff_threshold?: number;
  calendars: Record<string, { symbols: number; head_event_time: string; stale_count: number }>;
  stale_symbols_count: number;
  suspect_cliffs_count: number;
  reference_warnings_count: number;
  stale_symbols: { symbol: string; calendar: string; last_event_time: string; calendar_head: string; sessions_behind: number }[];
  suspect_cliffs: { symbol: string; calendar: string; event_time: string; prev_close: number; close: number; ratio: number; return_pct: number; classification: string }[];
  reference_warnings: { symbol: string; field: string; issue: string }[];
};

export type DailyCheckDoc = {
  status: "ready" | "attention";
  mode: string;
  active_snapshot: string | null;
  max_event_time: string | null;
  checked_at: string;
  merkle_ok: boolean;
  active_strategies_count: number;
  quarantine_rows: number;
  ledgers_intact: boolean;
  total_trials_n: number;
  veto_count: number;
  shadow_days?: number;
  shadow_min_days?: number;
  shadow_target_days?: number;
  shadow_intact?: boolean;
  shadow_cusum_alarm?: boolean;
  data_quality_status?: "healthy" | "warning" | string;
  suspect_cliffs_count?: number;
  stale_symbols_count?: number;
  operator_digest?: {
    headline: string;
    veto_active: boolean;
    recommended_cli: string;
  };
};

export type ShadowHolding = {
  symbol: string;
  weight: number;
};

export type ShadowSleeveDoc = {
  module_id: string;
  priority: number;
  label: string;
  recommended_min_pct: number;
  recommended_max_pct: number;
  min_shadow_days: number;
  target_shadow_days: number;
  tax_note: string;
  run_id: string | null;
  signal_as_of: string | null;
  entries: number;
  observed_days: number;
  progress_pct: number;
  chain_intact: boolean;
  head_sha256: string | null;
  l1_drift: number | null;
  cusum_stat: number | null;
  cusum_alarm: boolean;
  gate_passed: boolean;
  gate_status: "incubating" | "graduated" | "alarm";
  top_holdings: ShadowHolding[];
  active_positions: number;
  gross_exposure: number;
};

export type ShadowStatusDoc = {
  mode: string;
  active_snapshot: string | null;
  checked_at: string;
  broker_connected: boolean;
  live_orders_enabled: boolean;
  decision_ref: string;
  master_journal: {
    entries: number;
    observed_days: number;
    min_shadow_days: number;
    target_shadow_days: number;
    chain_intact: boolean;
    head_sha256: string | null;
    cusum_alarm: boolean;
    latest: Record<string, unknown> | null;
  };
  sleeves: ShadowSleeveDoc[];
};

export type MutationOperatorDoc = {
  operator_id: string;
  badge: string;
  label: string;
  typical_path: string;
  structural_change: boolean;
  summary: string;
};

export type MutationMetricsDoc = {
  gross_sharpe: number | null;
  net_sharpe: number | null;
  after_tax_sharpe: number | null;
  gross_cagr: number | null;
  net_cagr: number | null;
  after_tax_cagr: number | null;
  ann_turnover: number | null;
  max_drawdown: number | null;
  tax_drag_ann: number | null;
  teilfreistellung_rate: number | null;
  dsr: number | null;
  active_obs: number;
};

export type MutationPlateauDoc = {
  passed: boolean;
  plateau_stability_score: number;
  center_sharpe: number | null;
  neighbor_mean_sharpe: number | null;
  neighbor_min_sharpe: number | null;
  reason: string;
  neighbors: { param: string; factor: number; value: number; net_sharpe: number | null }[];
};

export type MutationEntryDoc = {
  catalog_id: string;
  mutation_id: string;
  title: string;
  parent_id: string;
  parent_ids?: string[];
  root_parent_id?: string;
  generation?: number;
  evolution_mode?: string;
  staged_module_id?: string | null;
  operator_id: string;
  operator_chain?: string[];
  operator_badge: string;
  classification: "CHAMPION_UPGRADE" | "ORTHOGONAL_OFFSPRING" | "REJECTED_MUTANT";
  classification_reason: string;
  outcome: string;
  status: string;
  asset_class: string;
  asset_universe?: string;
  matched_assets_count?: number;
  matched_assets_sample?: string[];
  pre_cutoff: string;
  delta_params: number;
  perturbation_max_diff: number | null;
  trial_ledger_n: number;
  hypothesis: string;
  parent_metrics: MutationMetricsDoc;
  mutant_metrics: MutationMetricsDoc;
  delta_gross_sharpe: number | null;
  delta_net_sharpe: number | null;
  delta_after_tax_sharpe: number | null;
  delta_net_cagr: number | null;
  delta_after_tax_cagr: number | null;
  delta_max_drawdown: number | null;
  delta_dsr: number | null;
  delta_turnover: number | null;
  turnover_saved_pct: number | null;
  corr_parent: number | null;
  max_corr_others: number | null;
  jkm_p: number | null;
  lw_hac_p: number | null;
  ff5_alpha_ann: number | null;
  ff5_alpha_t: number | null;
  alloc_delta_sr: number | null;
  pbo_proxy: number | null;
  plateau: MutationPlateauDoc;
  code?: string;
  parent_diff?: string;
  equity_t?: number[];
  equity_v?: number[];
  parent_equity_v?: number[];
  created_at?: string;
};

export type UniverseTrialBudgetDoc = {
  label: string;
  runs_executed: number;
  n_family_max: number;
  existing_ledger_trials: number;
  recommended_additional_runs: number;
  sr0_hurdle_at_max: number;
  max_sr0_allowance: number;
  se_sr_ann: number;
  breadth_factor: number;
  years_pre_cutoff: number;
  n_assets: number;
};

export type FrozenOosEurAuditDoc = {
  window_start: string;
  window_end: string;
  params_status: string;
  note?: string;
  benchmarks_eur: Record<
    string,
    { n_obs?: number; after_tax_cagr: number | null; after_tax_sharpe: number | null; total_return: number | null; max_drawdown: number | null }
  >;
  winning_mutants_eur: {
    mutation_id: string;
    generation: number;
    asset_universe: string;
    classification: string;
    pre_cutoff_after_tax_sharpe: number | null;
    oos_eur_after_tax_sharpe: number | null;
    oos_eur_after_tax_cagr: number | null;
    oos_eur_total_return: number | null;
    oos_eur_max_dd: number | null;
    beats_vwce_oos: boolean;
  }[];
};

export type MutationCampaignDoc = {
  snapshot_hash: string | null;
  data_mode: string;
  generated_at: string;
  app_llm_calls: number;
  app_llm_tokens: number;
  operators: MutationOperatorDoc[];
  summary: {
    total: number;
    max_generation?: number;
    by_generation?: Record<string, number>;
    by_universe?: Record<string, number>;
    trial_budget_by_universe?: Record<string, UniverseTrialBudgetDoc>;
    champion_upgrades: number;
    orthogonal_offspring: number;
    rejected_mutants: number;
    fragile_peaks_caught: number;
    app_llm_calls: number;
    app_llm_tokens: number;
  };
  frozen_oos_eur_audit?: FrozenOosEurAuditDoc;
  entries: MutationEntryDoc[];
};

export type LiveSourceAuditRow = {
  source_id: string;
  capabilities: string[];
  egress_allow: string[];
  rows: number;
  symbols: number;
  min_event_time: string | null;
  max_event_time: string | null;
  min_lag_hours: number | null;
  causality_violations: number;
  quarantined: number;
  status: string;
};

export type LivePerfBlock = {
  n_obs: number;
  cagr: number | null;
  total_return: number | null;
  ann_vol: number | null;
  sharpe: number | null;
  sortino: number | null;
  max_drawdown: number | null;
  ann_turnover: number | null;
  dsr: number | null;
};

export type LiveEurScorecardRow = {
  id: string;
  kind: "benchmark_eur" | "strategy" | "meta";
  native_currency: string;
  periods_per_year: number;
  params_status: string;
  tax_drag_pct_ann: number;
  trial_ledger_n?: number;
  ledger_status?: string;
  pre_cutoff: { net_fees: LivePerfBlock; after_tax_de: LivePerfBlock };
  frozen_oos: { net_fees: LivePerfBlock; after_tax_de: LivePerfBlock };
  full_after_tax_de: LivePerfBlock;
  ff5_alpha_ann: number | null;
  ff5_alpha_t_hac: number | null;
  production_verdict: string;
};

export type LiveSimVsOnlineRow = {
  module_id: string;
  periods_per_year: number;
  sim_gross_sharpe: number | null;
  sim_net_sharpe: number | null;
  sim_net_cagr: number | null;
  sim_max_dd: number | null;
  sim_ann_turnover: number | null;
  online_gross_sharpe: number | null;
  online_net_sharpe: number | null;
  online_net_cagr: number | null;
  online_after_tax_eur_cagr: number | null;
  online_after_tax_eur_sharpe: number | null;
  online_max_dd: number | null;
  online_ann_turnover: number | null;
  online_dsr: number | null;
  online_dsr_basis?: string;
  online_dsr_eur_after_tax?: number | null;
  trial_ledger_n?: number;
  ff5_alpha_ann: number | null;
  ff5_alpha_t_hac: number | null;
  delta_net_sharpe_online_minus_sim: number | null;
  divergence_note: string;
};

export type LiveReconciliationDoc = {
  schema_version: string;
  generated_at: string;
  data_mode: string;
  online_snapshot_hash: string | null;
  simulated_snapshot_hash: string | null;
  train_cutoff_as_of: string;
  oos_params_status: string;
  fx_translation_formula: string;
  summary: {
    sources_total: number;
    sources_ok: number;
    all_sources_ok: boolean;
    all_web_checks_passed: boolean;
    causality_violations_total: number;
    quarantined_total: number;
    parity_tolerance: number;
    app_llm_calls: number;
    app_llm_tokens: number;
  };
  sources_audit: LiveSourceAuditRow[];
  web_reconciliation_checks: {
    us_splits: { symbol: string; rows: number; max_abs_daily_ret: number | null; passed: boolean }[];
    azn_lse_gbp_repair: { passed: boolean; first_release_max_close_gbp: number | null; latest_max_close_gbp: number | null; first_release_max_abs_daily_ret: number | null; rows_total: number };
    xetra_quote_currency: { passed: boolean; "ZPRV.DE": string | null; "IS3N.DE": string | null; "EWG2.DE_isin": string | null; "EWG2.DE_ter": number | null };
    ucits_etf_holdings: { passed: boolean; rows: number; synthetic_placeholders_found: string[]; invalid_isins: string[]; vwce_iwda_overlap: number | null };
    ecb_fx_reference_per_1_eur: Record<string, number | null>;
    ecb_web_cross_check_2026_12_21: { USD: number; GBP: number; JPY: number; CHF: number; convention: string; source_url: string; matched: boolean };
    factor_and_rate_units: { kenneth_french_daily_mkt_rf_std: number | null; kenneth_french_unit: string; fred_latest_annual_decimal: number | null; ecb_estr_latest_annual_decimal: number | null; passed: boolean };
    de_tax_invstg_statutory: { basiszins_by_year: Record<string, number>; bundesbank_series: string; abgeltungsteuer_soli: number; xeon_category: string; xeon_teilfreistellung: number; ewg2_category: string; ewg2_teilfreistellung: number; ewg2_vorabpauschale_exempt: boolean; passed: boolean };
    asset_universe_web_audit?: {
      symbol_or_series: string;
      universe: string;
      qsp_date: string;
      qsp_value: string;
      web_reference: string;
      web_source: string;
      unit_currency_check: string;
      passed: boolean;
    }[];
  };
  sim_vs_online: LiveSimVsOnlineRow[];
  eur_benchmarks_and_oos: LiveEurScorecardRow[];
};

export const api = {
  liveReconciliation: (signal?: AbortSignal) =>
    get<LiveReconciliationDoc>("/api/data/v1/reconciliation/live", undefined, signal),
  mutationCampaign: (signal?: AbortSignal) => get<MutationCampaignDoc>("/api/data/v1/mutations/campaign", undefined, signal),
  runMutation: (body: { parent_id: string; operator_id: string; cost_bps?: number; parent_b_id?: string | null }) =>
    post<{ entry: MutationEntryDoc; summary: MutationCampaignDoc["summary"]; app_llm_calls: number }>(
      "/api/data/v1/mutations/run",
      body,
    ),
  dailyCheck: (signal?: AbortSignal) => get<DailyCheckDoc>("/api/data/v1/ops/daily-check", undefined, signal),
  dataQuality: (signal?: AbortSignal) => get<DataQualityDoc>("/api/data/v1/ops/data-quality", undefined, signal),
  shadowStatus: (signal?: AbortSignal) => get<ShadowStatusDoc>("/api/data/v1/ops/shadow", undefined, signal),
  shadowRecord: async (force = false): Promise<ShadowStatusDoc> => {
    const tok = getAdminToken();
    const res = await fetch("/api/data/v1/ops/shadow/record", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...(tok ? { Authorization: `Bearer ${tok}` } : {}),
      },
      body: JSON.stringify({ force }),
    });
    if (!res.ok) {
      throw new Error(`shadow record failed (${res.status})`);
    }
    return res.json() as Promise<ShadowStatusDoc>;
  },
  summary: (c: Controls, signal?: AbortSignal) =>
    get<Summary>(`/api/data/v1/compare/summary?${compareQuery(c)}`, undefined, signal),
  timeseries: (c: Controls, maxPoints: number, signal?: AbortSignal) =>
    get<Timeseries>(
      `/api/data/v1/charts/timeseries?${compareQuery(c)}&max_points=${maxPoints}&resolution=${c.resolution}`,
      undefined,
      signal,
    ),
  correlations: (c: Controls, signal?: AbortSignal) =>
    get<Correlations>(`/api/data/v1/compare/correlations?${compareQuery(c)}`, undefined, signal),
  compareDiff: (champion: string, challenger: string, c: Controls, signal?: AbortSignal) =>
    get<CompareDiffResponse>(
      `/api/data/v1/compare/diff?${compareQuery(c)}&champion=${encodeURIComponent(champion)}&challenger=${encodeURIComponent(challenger)}`,
      undefined,
      signal,
    ),
  validation: (c: Controls, signal?: AbortSignal) =>
    get<Validation>(`/api/data/v1/compare/validation?${compareQuery(c)}`, undefined, signal),
  evaluation: (moduleId: string, c: Controls, common = false) =>
    get<EvaluationDoc>(
      `/api/data/v1/evaluation/${encodeURIComponent(moduleId)}?${compareQuery(c)}${common ? "&common=true" : ""}`,
    ),
  trials: (moduleId: string) => get<TrialsResponse>(`/api/data/v1/trials/${encodeURIComponent(moduleId)}`),
  mathSpec: (moduleId: string) => get<MathSpec>(`/api/data/v1/math-specs/${encodeURIComponent(moduleId)}`),
  tearsheetUrl: (moduleId: string, c: Controls, common = false) =>
    `/api/data/v1/tearsheet/${encodeURIComponent(moduleId)}?${compareQuery(c)}${common ? "&common=true" : ""}`,
  state: () => get<PlatformState>("/api/data/v1/state"),
  snapshot: (hash: string) => get<SnapshotManifest>(`/api/data/v1/snapshots/${hash}`),
  dataHealth: () => get<DataHealthResponse>("/api/data/v1/health/data"),
  quarantine: (capability?: string, limit = 25) => {
    const q = new URLSearchParams({ limit: String(limit) });
    if (capability) q.set("capability", capability);
    return get<QuarantineResponse>(`/api/data/v1/quarantine?${q.toString()}`);
  },
  modules: () => get<Module[]>("/api/control/v1/modules"),
  calibration: () => get<Calibration>("/api/data/v1/stats/calibration"),
  regime: (asOf: string) => get<RegimePulse>(`/api/data/v1/overview/regime?as_of=${encodeURIComponent(asOf)}`),
  dspIndices: (asOf: string, focus = "sp500", cutoffPeriod = 20, kalmanQ = 1e-3, maxPoints = 360) => {
    const q = new URLSearchParams({
      as_of: asOf,
      focus,
      cutoff_period: String(cutoffPeriod),
      kalman_q: String(kalmanQ),
      max_points: String(maxPoints),
    });
    return get<DspIndicesResponse>(`/api/data/v1/dsp/indices?${q.toString()}`);
  },
  portfolioMeta: (asOf: string, portfolioId?: string) => {
    const q = new URLSearchParams({ as_of: asOf });
    if (portfolioId) q.set("portfolio_id", portfolioId);
    return get<PortfolioMetaResponse>(`/api/data/v1/portfolio/meta?${q.toString()}`);
  },
  revisions: (asOf: string, capability = "crypto.spot.ohlcv") =>
    get<{ revised: Revision[] }>(
      `/api/data/v1/datasets/${encodeURIComponent(capability)}/revisions?as_of=${encodeURIComponent(asOf)}`,
    ),
  pointAsOf: (symbol: string, eventTime: string, asOf: string, capability = "crypto.spot.ohlcv") =>
    get<{ data: { close: number; knowledge_time: string }[] }>(
      `/api/data/v1/datasets/${encodeURIComponent(capability)}?format=json&symbols=${encodeURIComponent(symbol)}` +
        `&start=${encodeURIComponent(eventTime)}&end=${encodeURIComponent(eventTime)}` +
        `&as_of=${encodeURIComponent(asOf)}`,
    ),
  whoami: (tokenOverride?: string) => get<WhoAmI>("/api/data/v1/auth/whoami", tokenOverride),
  setMode: (body: ModeBody) => put<PlatformState>("/api/data/v1/state/mode", body),
  runPipeline: (body: PipelineRunBody) => post<{ pipeline_id: string }>("/api/control/v1/pipeline/run", body),
  pipelineStatus: (id: string) => get<PipelineStatus>(`/api/control/v1/pipeline/${encodeURIComponent(id)}`),
  freezeSnapshot: (snapshotHash?: string) =>
    post<SnapshotManifest>("/api/data/v1/snapshots/freeze", snapshotHash ? { snapshot_hash: snapshotHash } : {}),
  rndSummary: () => get<RndSummaryResponse>("/api/data/v1/rnd/summary"),
  rndStaged: () => get<{ staged: RndStagedCandidate[] }>("/api/modules/rnd-alpha-lab/v1/staged"),
  rndExperiment: (id: string) => get<RndExperiment>(`/api/modules/rnd-alpha-lab/v1/experiments/${encodeURIComponent(id)}`),
  runRndExperiment: (body: { max_attempts?: number; cost_bps?: number; min_in_sample_dsr?: number }) =>
    post<{ experiment_id: string; status: string }>("/api/modules/rnd-alpha-lab/v1/experiments", body),
  context: () => get<PlatformContext>("/api/control/v1/context"),
  marketFlow: (p: {
    asOf: string;
    window?: "15m" | "1h" | "1d" | "5d";
    sort?: "flow_notional" | "bullish" | "bearish" | "gainers" | "losers";
    portfolioOnly?: boolean;
    portfolioId?: string | null;
  }, signal?: AbortSignal) => {
    const q = new URLSearchParams({
      as_of: p.asOf,
      window: p.window ?? "1d",
      sort: p.sort ?? "flow_notional",
      portfolio_only: String(Boolean(p.portfolioOnly)),
      format: "json",
    });
    if (p.portfolioId) q.set("portfolio_id", p.portfolioId);
    return get<MarketFlowResponse>(`/api/data/v1/market/flow?${q.toString()}`, undefined, signal);
  },
  marketCandles: (p: {
    symbol: string;
    asOf: string;
    interval?: "1m" | "5m" | "15m" | "1h" | "1D";
    limit?: number;
    includeMarkers?: boolean;
  }, signal?: AbortSignal) => {
    const q = new URLSearchParams({
      symbol: p.symbol,
      as_of: p.asOf,
      interval: p.interval ?? "5m",
      limit: String(p.limit ?? 400),
      include_markers: String(p.includeMarkers ?? true),
      format: "json",
    });
    return get<MarketCandlesResponse>(`/api/data/v1/market/candles?${q.toString()}`, undefined, signal);
  },
  marketNews: (p: {
    asOf: string;
    symbol?: string | null;
    topics?: string[];
    q?: string;
    portfolioOnly?: boolean;
    portfolioId?: string | null;
    slightThreshold?: number;
    strongThreshold?: number;
    limit?: number;
  }, signal?: AbortSignal) => {
    const q = new URLSearchParams({
      as_of: p.asOf,
      portfolio_only: String(Boolean(p.portfolioOnly)),
      slight_threshold: String(p.slightThreshold ?? 0.2),
      strong_threshold: String(p.strongThreshold ?? 0.6),
      limit: String(p.limit ?? 80),
      format: "json",
    });
    if (p.symbol) q.set("symbol", p.symbol);
    if (p.topics?.length) q.set("topics", p.topics.join(","));
    if (p.q?.trim()) q.set("q", p.q.trim());
    if (p.portfolioId) q.set("portfolio_id", p.portfolioId);
    return get<MarketNewsResponse>(`/api/data/v1/market/news?${q.toString()}`, undefined, signal);
  },
  marketTreemap: (p: {
    asOf: string;
    intradayTs?: string | null;
    sizeMode?: "market_cap" | "flow_notional" | "portfolio_eur";
    portfolioId?: string | null;
  }, signal?: AbortSignal) => {
    const q = new URLSearchParams({
      as_of: p.asOf,
      size_mode: p.sizeMode ?? "market_cap",
      format: "json",
    });
    if (p.intradayTs) q.set("intraday_ts", p.intradayTs);
    if (p.portfolioId) q.set("portfolio_id", p.portfolioId);
    return get<MarketTreemapResponse>(`/api/data/v1/market/treemap?${q.toString()}`, undefined, signal);
  },
  approvePortfolioOrders: (body: {
    portfolio_id?: string | null;
    method: string;
    as_of?: string;
    positions: Record<string, unknown>[];
  }) => post<ApproveOrdersResponse>("/api/data/v1/portfolio/orders/approve", body),
  systemBenchmarks: () => get<SystemBenchmarksDoc>("/api/data/v1/benchmarks/system"),
};

// ---- M10: Platform Context & Market Intelligence types -----------------------------------------------------

export type PlatformContext = {
  mode: string;
  snapshot_hash: string | null;
  rng_seed: number | null;
  frozen: boolean;
  max_event_time: string | null;
  max_knowledge_time?: string | null;
  as_of: string | null;
  routing: Record<string, string>;
  sources: Record<string, string | string[] | Record<string, string>>;
  flow_methods: Record<string, string>;
  registered_modules: string[];
};

export type MarketFlowRow = {
  symbol: string;
  name: string;
  asset_class: string;
  sector: string;
  method: "measured" | "estimated" | "options_premium" | "simulated" | string;
  bullish_notional: number;
  bearish_notional: number;
  total_notional: number;
  net_flow: number;
  flow_ratio: number;
  volume: number;
  volume_share_pct: number;
  trade_count: number | null;
  trade_share_pct: number | null;
  last_price: number | null;
  prev_close: number | null;
  return_pct: number;
  portfolio_eur: number;
  max_knowledge_time: string;
  max_event_time: string;
};

export type MarketFlowResponse = {
  as_of: string;
  snapshot_hash: string;
  window: string;
  sort: string;
  portfolio_id?: string | null;
  is_private?: boolean;
  rows: MarketFlowRow[];
};

export type MarketCandleBar = {
  time: number;
  event_time: string;
  knowledge_time: string;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
};

export type MarketNewsMarker = {
  news_id: string;
  time: number;
  knowledge_time: string;
  event_time: string;
  headline: string;
  sentiment: number;
  sentiment_label: string;
  sentiment_icon: string;
};

export type MarketSignalMarker = {
  module_id: string;
  time: number;
  ts: string;
  side: "long" | "short" | "flat";
  weight: number;
};

export type MarketCandlesResponse = {
  as_of: string;
  snapshot_hash: string;
  symbol: string;
  asset_class: string;
  interval: string;
  source_capability: string;
  reference_close: number | null;
  change_pct: number;
  bars: MarketCandleBar[];
  news_markers: MarketNewsMarker[];
  signal_markers: MarketSignalMarker[];
};

export type MarketNewsItem = {
  news_id: string;
  event_time: string;
  knowledge_time: string;
  lag_minutes: number;
  delayed_disclosure: boolean;
  headline: string;
  summary: string;
  url: string;
  source: string;
  tickers: string[];
  topics: string[];
  sentiment: number;
  sentiment_label: string;
  sentiment_icon: string;
  scorer: string;
  scorer_version: string;
};

export type MarketNewsResponse = {
  as_of: string;
  snapshot_hash: string;
  thresholds: { slight: number; strong: number };
  items: MarketNewsItem[];
};

export type MarketTreemapLeaf = {
  symbol: string;
  name: string;
  asset_class: string;
  method: string;
  size_value: number;
  market_cap: number;
  flow_notional: number;
  portfolio_eur: number;
  return_pct: number;
  last_price: number | null;
  flow_ratio: number;
};

export type MarketTreemapResponse = {
  as_of: string;
  intraday_ts: string;
  snapshot_hash: string;
  size_mode: "market_cap" | "flow_notional" | "portfolio_eur";
  portfolio_id?: string | null;
  is_private?: boolean;
  scrubber_bounds: { min_ts: string | null; max_ts: string | null };
  sectors: {
    sector: string;
    size_value: number;
    return_pct: number;
    children: MarketTreemapLeaf[];
  }[];
};

export type ApproveOrdersResponse = {
  approval_id: string;
  portfolio_id: string;
  method: string;
  order_count: number;
  status: string;
  is_private: boolean;
  as_of: string;
  note: string;
};

export type BenchPercentile = {
  n: number;
  p50_ms: number;
  p95_ms: number;
  p99_ms: number;
  min_ms: number;
  max_ms: number;
};

export type SystemBenchmarksDoc = {
  schema_version: string;
  milestone: string;
  generated_at: string;
  environment: {
    generated_at: string;
    os: string;
    python_version: string;
    cpu_cores: number;
    host_ram_gib: number;
    docker_version: string;
    compose_version: string;
    duckdb_version: string;
    pyarrow_version: string;
    numpy_version: string;
    scipy_version: string;
    git_sha: string;
    data_mode: string;
    snapshot_hash: string;
    blas_threads: string;
  };
  calibration_full: {
    n: number;
    null_green_rate: number;
    null_green_rate_garch: number;
    best_of_green_uncorrected: number;
    best_of_green_dsr: number;
    power: number;
    passed: boolean;
    seconds?: number;
  } | null;
  tiers: {
    tier1_ingest_snapshot: {
      ingest_clean: BenchPercentile & { rows_per_sec: number; mib_per_sec: number; quarantined_rows: number };
      ingest_faulted: BenchPercentile & { rows_per_sec: number; mib_per_sec: number; quarantined_rows: number };
      quarantine_overhead_pct: number;
      snapshot_commit: BenchPercentile;
      snapshot_freeze: BenchPercentile;
      bundle_export: BenchPercentile & { size_mib: number };
      bundle_import: BenchPercentile & { mib_per_sec: number; verified: boolean };
    };
    tier2_data_hub_compare: {
      duckdb_bitemporal_scaling: (BenchPercentile & { rows: number })[];
      slider_scaling: {
        modules: number;
        summary_cold: BenchPercentile;
        summary_warm: BenchPercentile;
        slider_cold: BenchPercentile;
        slider_warm: BenchPercentile;
      }[];
      terminal_4view_warm: BenchPercentile | null;
    };
    tier3_quant_kernels: {
      backtest_ms: Record<string, BenchPercentile>;
      garch_mle_500d: BenchPercentile;
      cscv_12870_splits: BenchPercentile;
      dsp_rmt: {
        kalman_200x2520: BenchPercentile;
        iir_sosfilt_200x2520: BenchPercentile;
        modwt_db2_200x2520: BenchPercentile;
        rmt_cov_200x2520: BenchPercentile;
      };
      optimizers_ms: {
        asset_counts: number[];
        methods: Record<string, Record<string, BenchPercentile>>;
      };
    };
    tier4_control_plane_zero_trust: {
      gateway_auth_ms: { viewer: BenchPercentile; admin: BenchPercentile } | null;
      hotplug_lifecycle: {
        register_total_s?: number;
        prometheus_sd_s?: number;
        isolation_probe_green_s?: number;
        sigterm_remove_s?: number;
        sigkill_lease_expiry_s_ref?: number;
      } | null;
      elk_layout_scaling: {
        modules: number;
        physical_ms: number;
        logical_ms: number;
        physical_violations: number;
        logical_violations: number;
        deterministic: boolean;
      }[];
    };
    tier5_resources_bundles: {
      bundles: {
        main_gzip_bytes: number;
        main_budget_bytes: number;
        layout_worker_gzip_bytes: number;
        layout_worker_budget_bytes: number;
        stage3d_gzip_bytes: number;
        stage3d_budget_bytes: number;
        all_within_budget: boolean;
      };
      containers: {
        name: string;
        zone: string;
        idle_mem_mib: number;
        peak_mem_mib: number;
        mem_limit_mib: number;
        idle_cpu_pct: number;
        peak_cpu_pct: number;
      }[];
      totals: {
        container_count: number;
        idle_mem_mib: number;
        peak_mem_mib: number;
        idle_mem_gib: number;
        peak_mem_gib: number;
        budget_gib: number;
      };
    };
  };
};

// ---- topology (GET /api/control/v1/topology – zero-socket architecture map) -------------------------------

export type Zone = { id: string; subnet: string | null; internal: boolean; icc: boolean; purpose: string };
export type CoreNode = {
  name: string;
  component: string;
  networks: string[];
  detail: string;
  status: string;
  checked_at: string | null;
  /** E19: which API each network sees (control-plane: full on compute, lease-only on ingest) */
  listeners?: { network: string; address: string; scope: string; paths?: string[] }[];
};
export type ProbeResult = { name: string; host: string; port: number; expect: string; reachable: boolean; ok: boolean };
export type TopoModule = Module & {
  contract: string;
  description: string;
  ttl_seconds: number;
  registered_at: string;
  topology: {
    declared: boolean;
    compose_project: string;
    networks: string[];
    containers: { name: string; role: string; networks: string[] }[];
    upstream: string[];
    downstream: string[];
    expected_zone: string;
    observed_zone: string | null;
    source_ip: string | null;
    zone_ok: boolean | null;
    /** contract 1.2: internet hosts the module may reach, enforced by the SDK's HTTP client */
    egress?: { allow: string[]; enforced_by: string } | null;
  };
  isolation: { status: string; checked_at?: string; results: ProbeResult[] };
  conformance: { status: string; checked_at?: string; checks?: { check: string; ok: boolean; detail: unknown }[] };
};
export type Flow = { from: string; to: string; label: string; zone: string; kind: string };
export type Topology = {
  generated_at: string;
  lease_ttl_seconds: number;
  zones: Zone[];
  core: CoreNode[];
  modules: TopoModule[];
  flows: Flow[];
  shadow: { checked_at: string | null; containers: { name: string; networks: string[]; image?: string; class: string }[] };
  summary: {
    modules: number;
    zone_mismatches: number;
    probe_violations: number;
    conformance_failures: number;
    shadow_containers: number;
  };
};

export const topologyApi = {
  get: () => get<Topology>("/api/control/v1/topology"),
};
