"""Settings, masked key vault, LLM model price catalog, and token economics (M11.65, Gate G21, E38).

Pure, zero-network helper module shared by ``rnd-alpha-lab``, ``data-hub``, ``control-plane``, and source modules.
Strict Zero-Trust rule: raw secret strings are NEVER returned by any function here — only masked short
fingerprints (``prefix••••suffix`` + ``sha256:6hex``).
"""

from __future__ import annotations

import hashlib
from typing import Any
from urllib.parse import urlsplit

from .contract import egress_allows

PRICE_CATALOG_VERSION = "2026.12-v1"
DEFAULT_EUR_USD_RATE = 1.08  # fallback USD per 1 EUR when ECB fx.eur.reference is unavailable

PROVIDER_PRESETS: tuple[dict[str, Any], ...] = (
    {
        "id": "mock",
        "label": "Offline Catalog (mock://)",
        "base_url": "mock://",
        "default_model": "mock-catalog-v1",
        "requires_key": False,
        "local": True,
        "egress_host": None,
        "note": "Deterministic zero-key Red-Team & causal candidate catalog.",
    },
    {
        "id": "gemini",
        "label": "Google Gemini (OpenAI-compat)",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "default_model": "gemini-3.8-flash",
        "requires_key": True,
        "local": False,
        "egress_host": "generativelanguage.googleapis.com",
        "note": "Supports free-tier or pay-as-you-go billing via AI Studio.",
    },
    {
        "id": "openrouter",
        "label": "OpenRouter",
        "base_url": "https://openrouter.ai/api/v1",
        "default_model": "gemini-3.8-flash",
        "requires_key": True,
        "local": False,
        "egress_host": "openrouter.ai",
        "note": "Unified OpenAI-compatible router across frontier models.",
    },
    {
        "id": "openai",
        "label": "OpenAI",
        "base_url": "https://api.openai.com/v1",
        "default_model": "gpt-4.1-mini",
        "requires_key": True,
        "local": False,
        "egress_host": "api.openai.com",
        "note": "Direct OpenAI chat completions endpoint.",
    },
    {
        "id": "ollama",
        "label": "Local Ollama",
        "base_url": "http://host.docker.internal:11434/v1",
        "default_model": "qwen2.5-coder:7b",
        "requires_key": False,
        "local": True,
        "egress_host": "host.docker.internal",
        "note": "Private local inference on host GPU/CPU (zero data leaves host).",
    },
)

MODEL_PRICE_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "model_id": "mock-catalog-v1",
        "provider": "mock",
        "label": "Mock Catalog v1 (Offline)",
        "usd_per_1m_input": 0.0,
        "usd_per_1m_output": 0.0,
        "usd_per_1m_thinking": 0.0,
        "recommended_role": "CI / Offline Red-Team",
        "supports_reasoning_effort": False,
    },
    {
        "model_id": "gemini-4-hydrogen",
        "provider": "gemini",
        "label": "Gemini 4 Hydrogen",
        "usd_per_1m_input": 1.25,
        "usd_per_1m_output": 10.0,
        "usd_per_1m_thinking": 10.0,
        "recommended_role": "Deep quant reasoning",
        "supports_reasoning_effort": True,
    },
    {
        "model_id": "gemini-4-carbon",
        "provider": "gemini",
        "label": "Gemini 4 Carbon",
        "usd_per_1m_input": 0.75,
        "usd_per_1m_output": 4.5,
        "usd_per_1m_thinking": 4.5,
        "recommended_role": "Balanced research",
        "supports_reasoning_effort": True,
    },
    {
        "model_id": "gemini-4-helium",
        "provider": "gemini",
        "label": "Gemini 4 Helium",
        "usd_per_1m_input": 0.30,
        "usd_per_1m_output": 2.5,
        "usd_per_1m_thinking": 2.5,
        "recommended_role": "Fast strategy synthesis",
        "supports_reasoning_effort": True,
    },
    {
        "model_id": "gemini-3.8-flash",
        "provider": "gemini",
        "label": "Gemini 3.8 Flash",
        "usd_per_1m_input": 0.15,
        "usd_per_1m_output": 0.60,
        "usd_per_1m_thinking": 0.60,
        "recommended_role": "Fast iteration / free-tier",
        "supports_reasoning_effort": True,
    },
    {
        "model_id": "gemini-3.5-flash-lite",
        "provider": "gemini",
        "label": "Gemini 3.5 Flash-Lite",
        "usd_per_1m_input": 0.075,
        "usd_per_1m_output": 0.30,
        "usd_per_1m_thinking": 0.30,
        "recommended_role": "Low-cost screening",
        "supports_reasoning_effort": False,
    },
    {
        "model_id": "gpt-4.1",
        "provider": "openai",
        "label": "GPT-4.1",
        "usd_per_1m_input": 2.00,
        "usd_per_1m_output": 8.00,
        "usd_per_1m_thinking": 8.00,
        "recommended_role": "High-precision code gen",
        "supports_reasoning_effort": True,
    },
    {
        "model_id": "gpt-4.1-mini",
        "provider": "openai",
        "label": "GPT-4.1 Mini",
        "usd_per_1m_input": 0.40,
        "usd_per_1m_output": 1.60,
        "usd_per_1m_thinking": 1.60,
        "recommended_role": "Cost-efficient synthesis",
        "supports_reasoning_effort": True,
    },
    {
        "model_id": "qwen2.5-coder:7b",
        "provider": "ollama",
        "label": "Qwen 2.5 Coder 7B (Local)",
        "usd_per_1m_input": 0.0,
        "usd_per_1m_output": 0.0,
        "usd_per_1m_thinking": 0.0,
        "recommended_role": "Private local GPU/CPU",
        "supports_reasoning_effort": False,
    },
)

KNOWN_SOURCES: tuple[dict[str, Any], ...] = (
    {"module_id": "yahoo", "label": "Yahoo Finance", "kind": "online", "secret_dep": None},
    {
        "module_id": "wikipedia",
        "label": "Wikimedia S&P 500 & Pageviews",
        "kind": "online",
        "secret_dep": "QSP_HTTP_CONTACT",
    },
    {"module_id": "kenneth-french", "label": "Kenneth French Data Library", "kind": "online", "secret_dep": None},
    {"module_id": "fred", "label": "FRED / US Treasury Rates", "kind": "online", "secret_dep": "FRED_API_KEY"},
    {"module_id": "binance", "label": "Binance Spot & Perp", "kind": "online", "secret_dep": None},
    {"module_id": "ecb", "label": "ECB FX & €STR", "kind": "online", "secret_dep": None},
    {"module_id": "etf-holdings", "label": "ETF Holdings Look-Through", "kind": "online", "secret_dep": None},
    {"module_id": "reference-data", "label": "Curated Reference Data", "kind": "offline_curated", "secret_dep": None},
    {
        "module_id": "news-flow",
        "label": "News Flow (RSS + SEC EDGAR)",
        "kind": "online",
        "secret_dep": "QSP_HTTP_CONTACT",
    },
)


def mask_secret_fingerprint(
    raw: str | None,
    *,
    name: str,
    source: str,
    fallback: str,
) -> dict[str, Any]:
    """Return a strictly masked descriptor with short SHA-256 fingerprint — zero plaintext bytes."""
    cleaned = (raw or "").strip()
    if not cleaned:
        return {
            "name": name,
            "configured": False,
            "masked": "not set",
            "fingerprint": None,
            "source": "fallback",
            "fallback": fallback,
        }
    fp = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:6]
    if len(cleaned) >= 10:
        masked = f"{cleaned[:3]}••••{cleaned[-3:]}"
    elif len(cleaned) >= 6:
        masked = f"{cleaned[:2]}••••{cleaned[-2:]}"
    else:
        masked = "••••"
    return {
        "name": name,
        "configured": True,
        "masked": masked,
        "fingerprint": f"sha256:{fp}",
        "source": source,
        "fallback": fallback,
    }


def model_price(
    model_id: str,
    overrides: dict[str, dict[str, float]] | None = None,
) -> dict[str, float]:
    """Resolve per-1M-token USD prices for ``model_id``, honoring explicit user overrides."""
    if overrides and model_id in overrides:
        ov = overrides[model_id]
        return {
            "usd_per_1m_input": max(0.0, float(ov.get("usd_per_1m_input", 0.0))),
            "usd_per_1m_output": max(0.0, float(ov.get("usd_per_1m_output", 0.0))),
            "usd_per_1m_thinking": max(0.0, float(ov.get("usd_per_1m_thinking", 0.0))),
        }
    mid_norm = (model_id or "").strip().lower()
    for entry in MODEL_PRICE_CATALOG:
        if entry["model_id"].lower() == mid_norm:
            return {
                "usd_per_1m_input": float(entry["usd_per_1m_input"]),
                "usd_per_1m_output": float(entry["usd_per_1m_output"]),
                "usd_per_1m_thinking": float(entry["usd_per_1m_thinking"]),
            }
    # Prefix/substring fallback for versioned OpenRouter / Gemini aliases.
    for entry in MODEL_PRICE_CATALOG:
        key = entry["model_id"].lower()
        if key != "mock-catalog-v1" and key in mid_norm:
            return {
                "usd_per_1m_input": float(entry["usd_per_1m_input"]),
                "usd_per_1m_output": float(entry["usd_per_1m_output"]),
                "usd_per_1m_thinking": float(entry["usd_per_1m_thinking"]),
            }
    return {"usd_per_1m_input": 0.0, "usd_per_1m_output": 0.0, "usd_per_1m_thinking": 0.0}


def estimate_cost_usd(
    tokens_in: int,
    tokens_out: int,
    tokens_thinking: int,
    model_id: str,
    overrides: dict[str, dict[str, float]] | None = None,
) -> float:
    """List-price USD cost for a token tuple under ``MODEL_PRICE_CATALOG`` (exact formula)."""
    p = model_price(model_id, overrides)
    return (
        max(0, int(tokens_in)) * p["usd_per_1m_input"]
        + max(0, int(tokens_out)) * p["usd_per_1m_output"]
        + max(0, int(tokens_thinking)) * p["usd_per_1m_thinking"]
    ) / 1_000_000.0


def usd_to_eur(cost_usd: float, eur_usd_rate: float = DEFAULT_EUR_USD_RATE) -> float:
    """Convert USD to EUR given ECB ``eur_usd_rate`` (USD per 1 EUR)."""
    rate = float(eur_usd_rate) if eur_usd_rate and eur_usd_rate > 0 else DEFAULT_EUR_USD_RATE
    return float(cost_usd) / rate


def preflight_estimate(
    *,
    attempts: int,
    avg_tokens_in: int,
    avg_tokens_out: int,
    avg_tokens_thinking: int = 0,
    model_id: str,
    eur_usd_rate: float = DEFAULT_EUR_USD_RATE,
    billing_mode: str = "payg",
    avg_latency_s: float = 2.5,
    price_overrides: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Pre-flight estimate before launching an R&D experiment."""
    n = max(1, int(attempts))
    tot_in = n * max(0, int(avg_tokens_in))
    tot_out = n * max(0, int(avg_tokens_out))
    tot_think = n * max(0, int(avg_tokens_thinking))
    list_usd = estimate_cost_usd(tot_in, tot_out, tot_think, model_id, price_overrides)
    list_eur = usd_to_eur(list_usd, eur_usd_rate)
    actual_usd = 0.0 if billing_mode == "free_tier" else list_usd
    actual_eur = 0.0 if billing_mode == "free_tier" else list_eur
    return {
        "model_id": model_id,
        "attempts": n,
        "tokens_in": tot_in,
        "tokens_out": tot_out,
        "tokens_thinking": tot_think,
        "tokens_total": tot_in + tot_out + tot_think,
        "billing_mode": billing_mode,
        "eur_usd_rate": round(float(eur_usd_rate), 6),
        "list_cost_usd": round(list_usd, 6),
        "list_cost_eur": round(list_eur, 6),
        "estimated_cost_usd": round(actual_usd, 6),
        "estimated_cost_eur": round(actual_eur, 6),
        "estimated_seconds": round(n * max(0.05, float(avg_latency_s)), 1),
    }


def compute_token_economics(
    experiments: list[dict[str, Any]],
    *,
    active_model: str,
    eur_usd_rate: float = DEFAULT_EUR_USD_RATE,
    billing_mode: str = "payg",
    price_overrides: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Aggregate exact token & cost economics across all recorded R&D experiments."""
    rate = float(eur_usd_rate) if eur_usd_rate and eur_usd_rate > 0 else DEFAULT_EUR_USD_RATE
    total_in = 0
    total_out = 0
    total_think = 0
    total_attempts = 0
    total_causal = 0
    total_staged = 0
    total_list_usd = 0.0
    history: list[dict[str, Any]] = []

    for exp in experiments:
        m = str(exp.get("llm_model") or active_model or "mock-catalog-v1")
        t_in = int(exp.get("tokens_in") or 0)
        t_out = int(exp.get("tokens_out") or 0)
        t_think = int(exp.get("tokens_thinking") or 0)
        n_att = int(exp.get("n_attempts") or 0)
        counts = exp.get("counts") or {}
        n_causal = int(counts.get("below_bar") or 0) + int(counts.get("staged") or 0)
        n_staged = int(counts.get("staged") or len(exp.get("staged") or []))
        list_usd = (
            float(exp["cost_usd"])
            if exp.get("cost_usd") is not None and float(exp.get("cost_usd") or 0.0) > 0
            else estimate_cost_usd(t_in, t_out, t_think, m, price_overrides)
        )
        list_eur = usd_to_eur(list_usd, rate)
        actual_usd = 0.0 if billing_mode == "free_tier" else list_usd
        actual_eur = 0.0 if billing_mode == "free_tier" else list_eur

        total_in += t_in
        total_out += t_out
        total_think += t_think
        total_attempts += n_att
        total_causal += n_causal
        total_staged += n_staged
        total_list_usd += list_usd

        history.append(
            {
                "experiment_id": str(exp.get("experiment_id") or ""),
                "llm_model": m,
                "finished_at": exp.get("finished_at"),
                "attempts": n_att,
                "tokens_in": t_in,
                "tokens_out": t_out,
                "tokens_thinking": t_think,
                "tokens_total": t_in + t_out + t_think,
                "causal_candidates": n_causal,
                "staged_winners": n_staged,
                "list_cost_usd": round(list_usd, 6),
                "list_cost_eur": round(list_eur, 6),
                "actual_cost_usd": round(actual_usd, 6),
                "actual_cost_eur": round(actual_eur, 6),
                "stopped_reason": exp.get("stopped_reason"),
            }
        )

    total_list_eur = usd_to_eur(total_list_usd, rate)
    actual_total_usd = 0.0 if billing_mode == "free_tier" else total_list_usd
    actual_total_eur = 0.0 if billing_mode == "free_tier" else total_list_eur

    return {
        "catalog_version": PRICE_CATALOG_VERSION,
        "billing_mode": billing_mode,
        "eur_usd_rate": round(rate, 6),
        "tokens_in": total_in,
        "tokens_out": total_out,
        "tokens_thinking": total_think,
        "tokens_total": total_in + total_out + total_think,
        "attempts": total_attempts,
        "causal_candidates": total_causal,
        "staged_winners": total_staged,
        "list_cost_usd": round(total_list_usd, 6),
        "list_cost_eur": round(total_list_eur, 6),
        "total_cost_usd": round(actual_total_usd, 6),
        "total_cost_eur": round(actual_total_eur, 6),
        "eur_per_attempt": round(actual_total_eur / total_attempts, 6) if total_attempts > 0 else 0.0,
        "eur_per_causal_candidate": round(actual_total_eur / total_causal, 6) if total_causal > 0 else None,
        "eur_per_staged_winner": round(actual_total_eur / total_staged, 6) if total_staged > 0 else None,
        "history": history[:20],
    }


def validate_llm_egress_url(
    base_url: str,
    allowlist: list[str] | tuple[str, ...],
    *,
    allow_local_ollama: bool = True,
    ollama_port: int = 11434,
) -> tuple[bool, str, str]:
    """Validate an LLM ``base_url`` against ``egress.allow`` to prevent SSRF / unapproved outbound calls.

    Pins ``host.docker.internal`` strictly to ``ollama_port`` (default ``11434``) and restricts external
    allowlisted hosts to ports ``80``/``443``. Returns ``(allowed, host, reason)``.
    """
    raw = (base_url or "").strip()
    if not raw or raw.startswith("mock://"):
        return True, "mock://", "offline mock catalog"
    parsed = urlsplit(raw)
    if parsed.scheme not in ("http", "https"):
        return False, parsed.hostname or "", f"unsupported URL scheme: {parsed.scheme!r}"
    host = (parsed.hostname or "").lower()
    if not host:
        return False, "", "missing hostname"
    try:
        explicit_port = parsed.port
    except ValueError:
        return False, host, "invalid URL port"
    eff_port = explicit_port if explicit_port is not None else (443 if parsed.scheme == "https" else 80)
    if host == "host.docker.internal":
        if allow_local_ollama and eff_port == ollama_port:
            return True, host, f"local host Ollama bridge (:{ollama_port})"
        return False, host, f"host.docker.internal restricted to Ollama port {ollama_port}"
    if explicit_port is not None and explicit_port not in (80, 443):
        return False, host, f"external port {explicit_port} blocked (only 80/443 allowed)"
    if egress_allows(allowlist, host):
        return True, host, f"allowed by egress.allow ({host})"
    return False, host, f"host {host!r} blocked: not in manifest egress.allow {list(allowlist)}"
