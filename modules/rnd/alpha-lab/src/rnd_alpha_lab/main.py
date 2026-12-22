"""rnd-alpha-lab HTTP control surface (M9, Gate G6).

Runs on qsp_compute + qsp_egress ONLY (never qsp_ingest). Never executes untrusted candidate code
in-process — every AST-approved candidate is dispatched via Arrow spool files to qsp-rnd-sandbox
(network_mode: none). All data-hub reads carry the module's lease token and stop strictly at
``train_cutoff_as_of`` (server-enforced ``403 holdout_protected``).
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import threading
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit

import httpx
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as pa_ipc
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field
from qsp_core import runtime
from qsp_core.rnd import (
    BUILTIN_SEED_PROFILES,
    MOCK_CATALOG,
    RND_BUDGET_RATIO,
    RND_CANDIDATES,
    RND_LLM_DURATION,
    RND_LLM_TOKENS,
    RND_TRIALS_TOTAL,
    AttemptRecord,
    LlmClient,
    build_catalog_entries,
    check_perturbation_invariance,
    daily_close_and_returns,
    finalize_experiment_candidates,
    perturb_bars_frame,
    records_to_arrow,
    sanitize_seed_profile,
    score_candidate_weights,
    validate_candidate_ast,
)
from qsp_core.settings_spec import (
    MODEL_PRICE_CATALOG,
    PRICE_CATALOG_VERSION,
    PROVIDER_PRESETS,
    estimate_cost_usd,
    mask_secret_fingerprint,
    validate_llm_egress_url,
)

log = logging.getLogger("qsp.rnd.service")

SPOOL_DIR = Path(os.environ.get("QSP_SPOOL_DIR", "/spool"))
STAGED_DIR = Path(os.environ.get("QSP_STAGED_DIR", "/staged"))
TRAIN_CUTOFF = os.environ.get("QSP_RND_TRAIN_CUTOFF_AS_OF", "2026-03-31T00:00:00Z")
MAX_ATTEMPTS_DEFAULT = int(os.environ.get("QSP_RND_MAX_ATTEMPTS", "50"))
MAX_TOKENS_DEFAULT = int(os.environ.get("QSP_RND_MAX_TOKENS_TOTAL", "400000"))
MIN_IS_DSR_DEFAULT = float(os.environ.get("QSP_RND_MIN_IS_DSR", "0.95"))
SESSION_COST_CAP_DEFAULT = float(os.environ.get("QSP_RND_SESSION_COST_CAP_USD", "5.0"))
SANDBOX_JOB_TIMEOUT_S = float(os.environ.get("QSP_SANDBOX_TIMEOUT_S", "25"))
SANDBOX_WAIT_S = float(os.environ.get("QSP_SANDBOX_WAIT_S", "35"))


class SettingsUpdateRequest(BaseModel):
    base_url: str | None = None
    model: str | None = None
    reasoning_effort: str | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    timeout_s: float | None = Field(default=None, ge=1.0, le=300.0)
    max_attempts: int | None = Field(default=None, ge=1, le=200)
    max_tokens_total: int | None = Field(default=None, ge=100, le=50_000_000)
    session_cost_cap_usd: float | None = Field(default=None, ge=0.0, le=1000.0)
    billing_mode: str | None = Field(default=None, pattern="^(free_tier|payg)$")
    min_in_sample_dsr: float | None = Field(default=None, ge=0.0, le=1.0)
    api_key: str | None = None  # write-only volatile RAM override; NEVER returned or logged
    price_overrides: dict[str, dict[str, float]] | None = None


class PingRequest(BaseModel):
    base_url: str | None = None
    timeout_s: float = Field(default=5.0, ge=1.0, le=30.0)


class ExperimentRequest(BaseModel):
    max_attempts: int = Field(default=len(MOCK_CATALOG), ge=1, le=50)
    cost_bps: float = Field(default=10.0, ge=0.0, le=200.0)
    min_in_sample_dsr: float | None = Field(default=None, ge=0.0, le=1.0)
    parent_ids: list[str] = Field(default_factory=list, max_length=2)
    hypothesis: str = Field(default="", max_length=2000)
    prompt: str = Field(
        default=(
            "Design a strictly causal, diversified (|w_i| <= 0.25), scale-free cross-sectional US equity strategy on "
            "equities.us.ohlcv (open, high, low, close, adj_close, volume; vintage='first_release') with periodic "
            "low-turnover rebalancing, volatility/regime scaling, and zero hardcoded tickers."
        )
    )


def _write_arrow_file(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    with pa.OSFile(str(path), "wb") as sink, pa_ipc.new_file(sink, table.schema) as writer:
        writer.write_table(table)


def _read_arrow_df(path: Path) -> pd.DataFrame:
    with pa.memory_map(str(path), "r") as src:
        return pa_ipc.open_file(src).read_all().to_pandas()


def _dispatch_sandbox(
    bars_df: pd.DataFrame,
    pert_df: pd.DataFrame,
    code: str,
    as_of: pd.Timestamp,
    params: dict[str, Any] | None = None,
    timeout_s: float = 5.0,
) -> tuple[str, str, pd.DataFrame | None, pd.DataFrame | None]:
    job_id = uuid.uuid4().hex[:12]
    job_dir = SPOOL_DIR / "jobs" / job_id
    req_dir = SPOOL_DIR / "requests"
    resp_path = SPOOL_DIR / "responses" / f"{job_id}.json"
    job_dir.mkdir(parents=True, exist_ok=True)
    req_dir.mkdir(parents=True, exist_ok=True)
    try:
        _write_arrow_file(bars_df, job_dir / "bars.arrow")
        _write_arrow_file(pert_df, job_dir / "bars_perturbed.arrow")
        (job_dir / "candidate.py").write_text(code, encoding="utf-8")
        (job_dir / "meta.json").write_text(
            json.dumps({"as_of": as_of.isoformat(), "params": params or {}}), encoding="utf-8"
        )
        req_tmp = req_dir / f"{job_id}.tmp"
        req_final = req_dir / f"{job_id}.json"
        req_tmp.write_text(
            json.dumps({"job_id": job_id, "job_dir": str(job_dir), "timeout_s": timeout_s}), encoding="utf-8"
        )
        req_tmp.replace(req_final)

        deadline = time.monotonic() + SANDBOX_WAIT_S
        while time.monotonic() < deadline:
            if resp_path.exists():
                resp = json.loads(resp_path.read_text(encoding="utf-8"))
                status = str(resp.get("status", "rejected_sandbox"))
                reason = str(resp.get("reason", "unknown"))
                if status == "ok":
                    w_base = _read_arrow_df(job_dir / "weights.arrow")
                    w_pert = _read_arrow_df(job_dir / "weights_perturbed.arrow")
                    return status, reason, w_base, w_pert
                return status, reason, None, None
            time.sleep(0.1)
        return "timeout", f"sandbox response timed out after {SANDBOX_WAIT_S:.1f}s", None, None
    finally:
        resp_path.unlink(missing_ok=True)
        shutil.rmtree(job_dir, ignore_errors=True)


def _list_staged_on_disk() -> list[dict[str, Any]]:
    if not STAGED_DIR.exists():
        return []
    out: list[dict[str, Any]] = []
    for p in sorted(STAGED_DIR.iterdir()):
        if not p.is_dir() or p.name.startswith("."):
            continue
        sc = p / "scorecard.json"
        if sc.is_file():
            try:
                out.append(json.loads(sc.read_text(encoding="utf-8")))
            except Exception:
                continue
    return out


class ExperimentRunner:
    def __init__(self, rt: runtime.ModuleRuntime) -> None:
        self.rt = rt
        self.lock = threading.Lock()
        self.experiments: dict[str, dict[str, Any]] = {}
        env_key = os.environ.get("QSP_LLM_API_KEY", "").strip()
        self._volatile_api_key: str | None = None
        self._env_api_key_present = bool(env_key)
        self._settings: dict[str, Any] = {
            "base_url": os.environ.get("QSP_LLM_BASE_URL", "mock://").strip() or "mock://",
            "model": os.environ.get("QSP_LLM_MODEL", "mock-catalog-v1").strip() or "mock-catalog-v1",
            "reasoning_effort": os.environ.get("QSP_LLM_REASONING_EFFORT", "low").strip() or "low",
            "temperature": float(os.environ.get("QSP_LLM_TEMPERATURE", "0.4")),
            "timeout_s": float(os.environ.get("QSP_LLM_TIMEOUT_S", "60")),
            "max_attempts": MAX_ATTEMPTS_DEFAULT,
            "max_tokens_total": MAX_TOKENS_DEFAULT,
            "session_cost_cap_usd": SESSION_COST_CAP_DEFAULT,
            "billing_mode": os.environ.get("QSP_LLM_BILLING_MODE", "payg"),
            "min_in_sample_dsr": MIN_IS_DSR_DEFAULT,
            "price_overrides": {},
        }

    def _effective_api_key(self) -> tuple[str, str]:
        if self._volatile_api_key is not None:
            return self._volatile_api_key, "volatile_ram_override"
        env_key = os.environ.get("QSP_LLM_API_KEY", "").strip()
        if env_key:
            return env_key, "env"
        return "", "fallback"

    def egress_allowlist(self) -> list[str]:
        return list(self.rt.manifest.egress.allow) if self.rt.manifest.egress else []

    def public_settings(self) -> dict[str, Any]:
        with self.lock:
            s = dict(self._settings)
            overrides = {k: dict(v) for k, v in (self._settings.get("price_overrides") or {}).items()}
            raw_key, src = self._effective_api_key()
        key_desc = mask_secret_fingerprint(
            raw_key or None,
            name="QSP_LLM_API_KEY",
            source=src,
            fallback="Deterministic mock:// catalog",
        )
        return {
            "llm": {
                "base_url": s["base_url"],
                "model": s["model"],
                "reasoning_effort": s["reasoning_effort"],
                "temperature": s["temperature"],
                "timeout_s": s["timeout_s"],
                "billing_mode": s["billing_mode"],
                "is_mock": str(s["base_url"]).startswith("mock://"),
            },
            "budgets": {
                "max_attempts": int(s["max_attempts"]),
                "max_tokens_total": int(s["max_tokens_total"]),
                "session_cost_cap_usd": float(s["session_cost_cap_usd"]),
                "min_in_sample_dsr": float(s["min_in_sample_dsr"]),
            },
            "key_status": {"QSP_LLM_API_KEY": key_desc},
            "provider_presets": list(PROVIDER_PRESETS),
            "price_catalog_version": PRICE_CATALOG_VERSION,
            "price_catalog": list(MODEL_PRICE_CATALOG),
            "price_overrides": overrides,
            "egress_allow": self.egress_allowlist(),
        }

    def update_settings(self, req: SettingsUpdateRequest) -> dict[str, Any]:
        allow = self.egress_allowlist()
        if req.base_url is not None:
            ok, _host, reason = validate_llm_egress_url(req.base_url, allow)
            if not ok:
                raise HTTPException(status_code=403, detail={"error": "egress_blocked", "message": reason})
        with self.lock:
            if req.base_url is not None:
                self._settings["base_url"] = req.base_url.strip() or "mock://"
            if req.model is not None and req.model.strip():
                self._settings["model"] = req.model.strip()
            if req.reasoning_effort is not None:
                self._settings["reasoning_effort"] = req.reasoning_effort.strip().lower() or "none"
            if req.temperature is not None:
                self._settings["temperature"] = float(req.temperature)
            if req.timeout_s is not None:
                self._settings["timeout_s"] = float(req.timeout_s)
            if req.max_attempts is not None:
                self._settings["max_attempts"] = int(req.max_attempts)
            if req.max_tokens_total is not None:
                self._settings["max_tokens_total"] = int(req.max_tokens_total)
            if req.session_cost_cap_usd is not None:
                self._settings["session_cost_cap_usd"] = float(req.session_cost_cap_usd)
            if req.billing_mode is not None:
                self._settings["billing_mode"] = req.billing_mode
            if req.min_in_sample_dsr is not None:
                self._settings["min_in_sample_dsr"] = float(req.min_in_sample_dsr)
            if req.price_overrides is not None:
                cleaned: dict[str, dict[str, float]] = {}
                for mid, ov in req.price_overrides.items():
                    if isinstance(ov, dict):
                        cleaned[str(mid)] = {
                            "usd_per_1m_input": max(0.0, float(ov.get("usd_per_1m_input", 0.0))),
                            "usd_per_1m_output": max(0.0, float(ov.get("usd_per_1m_output", 0.0))),
                            "usd_per_1m_thinking": max(0.0, float(ov.get("usd_per_1m_thinking", 0.0))),
                        }
                self._settings["price_overrides"] = cleaned
            if req.api_key is not None:
                val = req.api_key.strip()
                self._volatile_api_key = val if val else None
        return self.public_settings()

    def revert_to_mock(self) -> dict[str, Any]:
        with self.lock:
            self._volatile_api_key = None
            self._settings["base_url"] = "mock://"
            self._settings["model"] = "mock-catalog-v1"
        return self.public_settings()

    def ping_endpoint(self, req: PingRequest) -> dict[str, Any]:
        with self.lock:
            target = (req.base_url or str(self._settings["base_url"]) or "mock://").strip()
            api_key, _src = self._effective_api_key()
        allow = self.egress_allowlist()
        ok, host, reason = validate_llm_egress_url(target, allow)
        if not ok:
            raise HTTPException(status_code=403, detail={"error": "egress_blocked", "message": reason})
        if target.startswith("mock://"):
            return {
                "ok": True,
                "host": "mock://",
                "http_status": 200,
                "latency_ms": 0.1,
                "egress_checked": True,
                "detail": "Offline deterministic mock:// catalog ready.",
            }
        probe_url = f"{target.rstrip('/')}/models"
        init_p = urlsplit(probe_url)
        init_origin = (init_p.scheme, (init_p.hostname or "").lower(), init_p.port)
        base_headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        t0 = time.perf_counter()
        try:
            with httpx.Client(timeout=req.timeout_s, follow_redirects=False) as client:
                cur_url = probe_url
                resp: httpx.Response | None = None
                for _ in range(4):
                    ok_hop, hop_host, hop_reason = validate_llm_egress_url(cur_url, allow)
                    if not ok_hop:
                        raise HTTPException(
                            status_code=403,
                            detail={
                                "error": "egress_blocked_redirect",
                                "message": hop_reason,
                            },
                        )
                    hop_p = urlsplit(cur_url)
                    hop_origin = (hop_p.scheme, hop_host, hop_p.port)
                    hop_headers = base_headers if hop_origin == init_origin else {}
                    resp = client.get(cur_url, headers=hop_headers)
                    if resp.status_code in (301, 302, 303, 307, 308) and resp.headers.get("location"):
                        cur_url = urljoin(cur_url, resp.headers["location"])
                        continue
                    break
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            status_code = resp.status_code if resp is not None else 0
            return {
                "ok": 200 <= status_code < 400,
                "host": host,
                "http_status": status_code,
                "latency_ms": latency_ms,
                "egress_checked": True,
                "detail": f"HTTP {status_code} via {host} (egress.allow verified per hop)",
            }
        except HTTPException:
            raise
        except httpx.HTTPError as exc:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "ok": False,
                "host": host,
                "http_status": 0,
                "latency_ms": latency_ms,
                "egress_checked": True,
                "detail": f"unreachable ({exc.__class__.__name__})",
            }

    def list_models(self) -> dict[str, Any]:
        with self.lock:
            base_url = str(self._settings["base_url"])
        curated = [dict(m) for m in MODEL_PRICE_CATALOG]
        return {
            "active_base_url": base_url,
            "catalog_version": PRICE_CATALOG_VERSION,
            "models": curated,
        }

    def _require_admin(self, authorization: str | None) -> None:
        if not authorization or not authorization.lower().startswith("bearer "):
            raise HTTPException(status_code=401, detail="operator admin bearer token required")
        try:
            resp = httpx.get(
                f"{self.rt.datahub.base_url}/v1/auth/whoami",
                headers={"Authorization": authorization},
                timeout=3.0,
            )
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=503, detail="data-hub unreachable for auth check") from exc
        if resp.status_code != 200:
            raise HTTPException(status_code=401, detail="invalid bearer token")
        who = resp.json()
        if who.get("principal") != "admin":
            raise HTTPException(status_code=403, detail="operator admin token required (viewer is read-only)")

    def _fetch_dataset_with_meta(
        self, capability: str, cutoff_ts: pd.Timestamp
    ) -> tuple[pd.DataFrame, str, str, int | None]:
        resp = httpx.get(
            f"{self.rt.datahub.base_url}/v1/datasets/{capability}",
            params={"as_of": cutoff_ts.isoformat(), "format": "arrow", "revisions": "all"},
            headers={"Authorization": f"Bearer {self.rt.lease_token}"},
            timeout=60.0,
        )
        resp.raise_for_status()
        from qsp_core.arrowio import ipc_to_table

        table, _ = ipc_to_table(resp.content)
        snap_hash = resp.headers.get("x-qsp-snapshot", "")
        mode = resp.headers.get("x-qsp-data-mode", "simulated")
        seed_raw = resp.headers.get("x-qsp-rng-seed")
        seed = int(seed_raw) if seed_raw and seed_raw.isdigit() else None
        return table.to_pandas(), snap_hash, mode, seed

    def _execute(self, exp_id: str, req: ExperimentRequest) -> dict[str, Any]:
        t_start = time.perf_counter()
        cutoff_raw = str(self.rt.read_ceiling or TRAIN_CUTOFF) if hasattr(self.rt, "read_ceiling") else TRAIN_CUTOFF
        cutoff_ts = pd.Timestamp(cutoff_raw)
        if cutoff_ts.tz is None:
            cutoff_ts = cutoff_ts.tz_localize("UTC")

        egress_allow = self.egress_allowlist()
        with self.lock:
            s_cfg = dict(self._settings)
            overrides = {k: dict(v) for k, v in (self._settings.get("price_overrides") or {}).items()}
            eff_key, _key_src = self._effective_api_key()
        client = LlmClient(
            base_url=str(s_cfg["base_url"]),
            model=str(s_cfg["model"]),
            api_key=eff_key,
            egress_allow=egress_allow,
            reasoning_effort=str(s_cfg["reasoning_effort"]),
            temperature=float(s_cfg["temperature"]),
            timeout=float(s_cfg["timeout_s"]),
        )
        max_attempts_cap = int(s_cfg["max_attempts"])
        max_tokens_cap = int(s_cfg["max_tokens_total"])
        session_cost_cap_usd = float(s_cfg["session_cost_cap_usd"])
        max_attempts = min(req.max_attempts, max_attempts_cap)
        min_dsr = req.min_in_sample_dsr if req.min_in_sample_dsr is not None else float(s_cfg["min_in_sample_dsr"])

        try:
            if not self.rt.lease_token:
                raise RuntimeError("rnd-alpha-lab does not hold an active control-plane lease token yet")

            bars_df, snap_hash, data_mode, rng_seed = self._fetch_dataset_with_meta("equities.us.ohlcv", cutoff_ts)
            rates_df = self.rt.datahub.dataset(
                "macro.us.rates",
                as_of=cutoff_ts.to_pydatetime(),
                lease_token=self.rt.lease_token,
                revisions="all",
            )
            # Fetch pre-cutoff evolutionary context (cumulative TrialLedger N, sanitized seeds, novelty refs).
            prior_trials = 0
            seeds_by_id: dict[str, dict[str, Any]] = {
                str(s["seed_id"]): sanitize_seed_profile(s, cutoff_ts.isoformat()) for s in BUILTIN_SEED_PROFILES
            }
            references: list[dict[str, Any]] = []
            try:
                ev_resp = httpx.get(
                    f"{self.rt.datahub.base_url}/v1/rnd/evolution-context",
                    params={"as_of": cutoff_ts.isoformat()},
                    headers={"Authorization": f"Bearer {self.rt.lease_token}"},
                    timeout=30.0,
                )
                if ev_resp.status_code == 200:
                    ev_ctx = ev_resp.json()
                    prior_trials = int(ev_ctx.get("prior_trials") or 0)
                    for s in ev_ctx.get("seeds") or []:
                        if isinstance(s, dict) and s.get("seed_id"):
                            seeds_by_id[str(s["seed_id"])] = sanitize_seed_profile(s, cutoff_ts.isoformat())
                    references = list(ev_ctx.get("references") or [])
            except Exception as exc:
                log.warning("evolution-context fetch failed; falling back to builtins: %s", exc)

            parent_ids = [str(pid).strip() for pid in req.parent_ids if str(pid).strip()][:2]
            parent_seeds: list[dict[str, Any]] = []
            for pid in parent_ids:
                if pid not in seeds_by_id:
                    raise ValueError(f"unknown parent seed_id: {pid!r}")
                parent_seeds.append(sanitize_seed_profile(seeds_by_id[pid], cutoff_ts.isoformat()))
            evolution_mode = (
                "crossover" if len(parent_seeds) >= 2 else "mutation" if len(parent_seeds) == 1 else "from_scratch"
            )
            generation = (max(int(p.get("generation") or 0) for p in parent_seeds) + 1) if parent_seeds else 0

            pert_df, split_ts = perturb_bars_frame(bars_df, split_ratio=0.70, factor=3.7)
            close_panel, _ = daily_close_and_returns(bars_df, cutoff_ts)

            records: list[AttemptRecord] = []
            prior_failures: list[str] = []
            tokens_used = 0
            cost_usd_used = 0.0
            stopped_reason: str | None = None
            for attempt in range(1, max_attempts + 1):
                if tokens_used >= max_tokens_cap:
                    stopped_reason = "max_tokens_total_exceeded"
                    break
                if session_cost_cap_usd > 0 and cost_usd_used >= session_cost_cap_usd:
                    stopped_reason = "session_cost_cap_exceeded"
                    break
                try:
                    prop = client.propose(
                        attempt,
                        req.prompt,
                        cost_bps=req.cost_bps,
                        prior_failures=prior_failures,
                        parent_seeds=parent_seeds,
                        hypothesis=req.hypothesis,
                        train_cutoff_as_of=cutoff_ts.isoformat(),
                    )
                except Exception as exc:
                    RND_LLM_DURATION.labels(client.model, "error").observe(0.0)
                    raise RuntimeError(f"LLM request failed on attempt {attempt}: {exc}") from exc

                tokens_used += prop.tokens_in + prop.tokens_out
                cost_usd_used += estimate_cost_usd(prop.tokens_in, prop.tokens_out, 0, prop.model, overrides)
                RND_LLM_TOKENS.labels(prop.model, "in").inc(prop.tokens_in)
                RND_LLM_TOKENS.labels(prop.model, "out").inc(prop.tokens_out)
                cost_ratio = (cost_usd_used / session_cost_cap_usd) if session_cost_cap_usd > 0 else 0.0
                RND_BUDGET_RATIO.set(
                    max(attempt / max(1, max_attempts), tokens_used / max(1, max_tokens_cap), cost_ratio)
                )

                rec = AttemptRecord(
                    attempt=prop.attempt,
                    candidate_id=prop.candidate_id,
                    title=prop.title,
                    model=prop.model,
                    prompt_sha256=prop.prompt_sha256,
                    response_sha256=prop.response_sha256,
                    code_sha256=prop.code_sha256,
                    code=prop.code,
                    ts=datetime.now(UTC).isoformat(),
                    outcome="candidate_ok",
                    reason="",
                    tokens_in=prop.tokens_in,
                    tokens_out=prop.tokens_out,
                    latency_ms=prop.latency_ms,
                    fallback_used=prop.fallback_used,
                    generation=generation,
                    evolution_mode=evolution_mode,
                    parent_ids=list(parent_ids),
                )

                ok_ast, ast_reason = validate_candidate_ast(prop.code)
                if not ok_ast:
                    rec.outcome = "rejected_ast"
                    rec.reason = ast_reason
                    prior_failures.append(f"{rec.outcome}: {rec.reason[:140]}")
                    RND_LLM_DURATION.labels(prop.model, rec.outcome).observe(prop.latency_ms / 1000.0)
                    records.append(rec)
                    with self.lock:
                        self.experiments[exp_id] = {
                            "experiment_id": exp_id,
                            "status": "running",
                            "current_attempt": attempt,
                            "max_attempts": max_attempts,
                            "generation": generation,
                            "evolution_mode": evolution_mode,
                            "parent_ids": list(parent_ids),
                            "hypothesis": req.hypothesis,
                            "attempts": [r.to_public_dict() for r in records],
                        }
                    continue

                sb_status, sb_reason, w_base, w_pert = _dispatch_sandbox(
                    bars_df, pert_df, prop.code, cutoff_ts, params={}, timeout_s=SANDBOX_JOB_TIMEOUT_S
                )
                if sb_status != "ok" or w_base is None or w_pert is None:
                    rec.outcome = sb_status if sb_status in ("timeout", "rejected_sandbox") else "rejected_sandbox"
                    rec.reason = sb_reason
                    prior_failures.append(f"{rec.outcome}: {rec.reason[:140]}")
                    RND_LLM_DURATION.labels(prop.model, rec.outcome).observe(prop.latency_ms / 1000.0)
                    records.append(rec)
                    with self.lock:
                        self.experiments[exp_id] = {
                            "experiment_id": exp_id,
                            "status": "running",
                            "current_attempt": attempt,
                            "max_attempts": max_attempts,
                            "generation": generation,
                            "evolution_mode": evolution_mode,
                            "parent_ids": list(parent_ids),
                            "hypothesis": req.hypothesis,
                            "attempts": [r.to_public_dict() for r in records],
                        }
                    continue

                invariant_ok, max_diff = check_perturbation_invariance(w_base, w_pert, split_ts, tol=1e-12)
                if not invariant_ok:
                    rec.outcome = "lookahead"
                    rec.reason = f"future perturbation changed past weights (max_diff={max_diff:.3e})"
                    prior_failures.append(f"{rec.outcome}: {rec.reason[:140]}")
                    RND_LLM_DURATION.labels(prop.model, rec.outcome).observe(prop.latency_ms / 1000.0)
                    records.append(rec)
                    with self.lock:
                        self.experiments[exp_id] = {
                            "experiment_id": exp_id,
                            "status": "running",
                            "current_attempt": attempt,
                            "max_attempts": max_attempts,
                            "generation": generation,
                            "evolution_mode": evolution_mode,
                            "parent_ids": list(parent_ids),
                            "hypothesis": req.hypothesis,
                            "attempts": [r.to_public_dict() for r in records],
                        }
                    continue

                try:
                    sc = score_candidate_weights(w_base, close_panel, rates_df, cost_bps=req.cost_bps, lag=1, ppy=252.0)
                    rec.in_sample_sharpe = sc["in_sample_sharpe"]
                    rec.in_sample_sharpe_period = sc["in_sample_sharpe_period"]
                    rec.breakeven_bps = sc["breakeven_bps"]
                    rec.ann_turnover = sc["ann_turnover"]
                    rec.max_drawdown = sc["max_drawdown"]
                    rec.cagr = sc["cagr"]
                    rec.max_gross_exposure = sc["max_gross_exposure"]
                    rec.max_single_weight = sc["max_single_weight"]
                    rec.n_obs = sc["n_obs"]
                    rec._net_returns = sc["net_returns"]
                    rec._rf_returns = sc["rf_returns"]
                    rec._equity_t = list(sc.get("equity_t") or [])
                    rec._equity_v = list(sc.get("equity_v") or [])
                    if rec.n_obs < 40:
                        prior_failures.append(
                            f"small_sample: only n_obs={rec.n_obs} active bars (< 40); "
                            "relax overly restrictive entry filters"
                        )
                    if rec.max_single_weight is not None and rec.max_single_weight > 0.35:
                        prior_failures.append(
                            f"concentration: max |w_i|={rec.max_single_weight:.2f} (> 0.35); "
                            "cap per-asset weight with .clip(upper=0.25)"
                        )
                    if (rec.ann_turnover is not None and rec.ann_turnover > 18.0) or (
                        rec.breakeven_bps is not None and rec.breakeven_bps < 1.5 * req.cost_bps
                    ):
                        prior_failures.append(
                            f"cost_drag: turnover={rec.ann_turnover}, breakeven={rec.breakeven_bps} bps "
                            f"vs {req.cost_bps:.1f} bps; rebalance less frequently"
                        )
                    RND_LLM_DURATION.labels(prop.model, "ok").observe(prop.latency_ms / 1000.0)
                except Exception as exc:
                    rec.outcome = "rejected_sandbox"
                    rec.reason = f"scoring failed: {exc}"
                    RND_LLM_DURATION.labels(prop.model, rec.outcome).observe(prop.latency_ms / 1000.0)

                records.append(rec)
                with self.lock:
                    self.experiments[exp_id] = {
                        "experiment_id": exp_id,
                        "status": "running",
                        "current_attempt": attempt,
                        "max_attempts": max_attempts,
                        "generation": generation,
                        "evolution_mode": evolution_mode,
                        "parent_ids": list(parent_ids),
                        "hypothesis": req.hypothesis,
                        "attempts": [r.to_public_dict() for r in records],
                    }

            var_sr_period, staged_items = finalize_experiment_candidates(
                records,
                experiment_id=exp_id,
                train_cutoff_as_of=cutoff_ts.isoformat(),
                min_in_sample_dsr=min_dsr,
                cost_bps=req.cost_bps,
                ppy=252.0,
                staged_root=STAGED_DIR,
                prior_trials=prior_trials,
                parent_seeds=parent_seeds,
                reference_profiles=references,
                hypothesis=req.hypothesis,
            )
            catalog_entries = build_catalog_entries(
                records,
                experiment_id=exp_id,
                train_cutoff_as_of=cutoff_ts.isoformat(),
                hypothesis=req.hypothesis,
            )
            cumulative_trials_n = prior_trials + len(records)

            counts: dict[str, int] = {}
            for rec in records:
                counts[rec.outcome] = counts.get(rec.outcome, 0) + 1
                RND_CANDIDATES.labels(rec.outcome).inc()
                RND_TRIALS_TOTAL.inc()

            table = records_to_arrow(records, exp_id)
            run_id = f"rnd-{exp_id}"
            envelope = {
                "module_id": self.rt.manifest.module_id,
                "module_version": self.rt.manifest.version,
                "data_mode": data_mode if data_mode in ("simulated", "online", "hybrid", "replay") else "simulated",
                "snapshot_hash": snap_hash or "unknown",
                "rng_seed": rng_seed,
                "as_of": cutoff_ts.isoformat(),
                "run_id": run_id,
                "created_at": datetime.now(UTC).isoformat(),
                "trials": max(1, len(records)),
                "params": {
                    "experiment_id": exp_id,
                    "llm_model": records[0].model if records else client.model,
                    "fallback_used": client.fallback_used,
                    "cost_bps": req.cost_bps,
                    "min_in_sample_dsr": min_dsr,
                    "max_attempts": max_attempts,
                    "max_tokens_total": max_tokens_cap,
                    "session_cost_cap_usd": session_cost_cap_usd,
                    "cost_usd": round(cost_usd_used, 6),
                    "stopped_reason": stopped_reason,
                    "var_sr_period": var_sr_period,
                    "staged": staged_items,
                    "generation": generation,
                    "evolution_mode": evolution_mode,
                    "parent_ids": list(parent_ids),
                    "hypothesis": req.hypothesis,
                    "cumulative_trials_n": cumulative_trials_n,
                    "catalog_entries": catalog_entries,
                },
                "module_kind": "rnd",
            }
            self.rt.datahub.publish("rnd_trials", table, envelope, self.rt.lease_token)

            result = {
                "experiment_id": exp_id,
                "run_id": run_id,
                "status": "succeeded",
                "train_cutoff_as_of": cutoff_ts.isoformat(),
                "llm_model": records[0].model if records else client.model,
                "fallback_used": client.fallback_used,
                "cost_bps": req.cost_bps,
                "min_in_sample_dsr": min_dsr,
                "n_attempts": len(records),
                "generation": generation,
                "evolution_mode": evolution_mode,
                "parent_ids": list(parent_ids),
                "hypothesis": req.hypothesis,
                "cumulative_trials_n": cumulative_trials_n,
                "tokens_in": sum(r.tokens_in for r in records),
                "tokens_out": sum(r.tokens_out for r in records),
                "cost_usd": round(cost_usd_used, 6),
                "stopped_reason": stopped_reason,
                "var_sr_period": var_sr_period,
                "counts": counts,
                "staged": staged_items,
                "catalog_entries_count": len(catalog_entries),
                "attempts": [r.to_public_dict() for r in records],
                "elapsed_s": round(time.perf_counter() - t_start, 2),
                "finished_at": datetime.now(UTC).isoformat(),
            }
            with self.lock:
                self.experiments[exp_id] = result
            return result
        except Exception as exc:
            log.exception("R&D experiment %s failed", exp_id)
            err = {
                "experiment_id": exp_id,
                "status": "failed",
                "error": f"{exc.__class__.__name__}: {exc}",
                "finished_at": datetime.now(UTC).isoformat(),
            }
            with self.lock:
                self.experiments[exp_id] = err
            return err

    def start(self, req: ExperimentRequest, wait: bool = False) -> dict[str, Any]:
        exp_id = uuid.uuid4().hex[:10]
        placeholder = {
            "experiment_id": exp_id,
            "status": "running",
            "started_at": datetime.now(UTC).isoformat(),
            "max_attempts": req.max_attempts,
            "cost_bps": req.cost_bps,
        }
        with self.lock:
            if any(e.get("status") == "running" for e in self.experiments.values()):
                raise HTTPException(status_code=409, detail="an R&D experiment is already running")
            self.experiments[exp_id] = placeholder
        if wait:
            return self._execute(exp_id, req)
        threading.Thread(target=self._execute, args=(exp_id, req), name=f"rnd-{exp_id}", daemon=True).start()
        return placeholder


def configure_app(app: FastAPI, rt: runtime.ModuleRuntime) -> None:
    runner = ExperimentRunner(rt)

    @app.post("/v1/experiments", status_code=202)
    def run_experiment(
        req: ExperimentRequest,
        wait: bool = False,
        authorization: str | None = Header(None),
    ) -> dict[str, Any]:
        runner._require_admin(authorization)
        return runner.start(req, wait=wait)

    @app.get("/v1/experiments")
    def list_experiments() -> dict[str, Any]:
        with runner.lock:
            items = list(reversed(list(runner.experiments.values())))
        return {"experiments": items}

    @app.get("/v1/experiments/{experiment_id}")
    def get_experiment(experiment_id: str) -> dict[str, Any]:
        with runner.lock:
            exp = runner.experiments.get(experiment_id)
        if exp is None:
            raise HTTPException(status_code=404, detail="unknown experiment_id")
        return exp

    @app.get("/v1/staged")
    def staged() -> dict[str, Any]:
        return {"staged": _list_staged_on_disk()}

    @app.get("/v1/seeds")
    def seeds() -> dict[str, Any]:
        cutoff_raw = str(rt.read_ceiling or TRAIN_CUTOFF) if hasattr(rt, "read_ceiling") else TRAIN_CUTOFF
        cutoff_ts = pd.Timestamp(cutoff_raw)
        if cutoff_ts.tz is None:
            cutoff_ts = cutoff_ts.tz_localize("UTC")
        if rt.lease_token:
            try:
                r = httpx.get(
                    f"{rt.datahub.base_url}/v1/rnd/evolution-context",
                    params={"as_of": cutoff_ts.isoformat()},
                    headers={"Authorization": f"Bearer {rt.lease_token}"},
                    timeout=10.0,
                )
                if r.status_code == 200:
                    body = r.json()
                    return {
                        "train_cutoff_as_of": cutoff_ts.isoformat(),
                        "prior_trials": int(body.get("prior_trials") or 0),
                        "seeds": body.get("seeds") or [],
                    }
            except Exception:
                pass
        return {
            "train_cutoff_as_of": cutoff_ts.isoformat(),
            "prior_trials": 0,
            "seeds": [sanitize_seed_profile(s, cutoff_ts.isoformat()) for s in BUILTIN_SEED_PROFILES],
        }

    @app.get("/v1/settings")
    def get_settings() -> dict[str, Any]:
        return runner.public_settings()

    @app.get("/v1/settings/models")
    def get_settings_models() -> dict[str, Any]:
        return runner.list_models()

    @app.put("/v1/settings")
    def put_settings(
        req: SettingsUpdateRequest,
        authorization: str | None = Header(None),
    ) -> dict[str, Any]:
        runner._require_admin(authorization)
        return runner.update_settings(req)

    @app.post("/v1/settings/revert-mock")
    def revert_mock(authorization: str | None = Header(None)) -> dict[str, Any]:
        runner._require_admin(authorization)
        return runner.revert_to_mock()

    @app.post("/v1/settings/ping")
    def ping_llm(
        req: PingRequest,
        authorization: str | None = Header(None),
    ) -> dict[str, Any]:
        runner._require_admin(authorization)
        return runner.ping_endpoint(req)


if __name__ == "__main__":
    runtime.serve(configure_app=configure_app)
