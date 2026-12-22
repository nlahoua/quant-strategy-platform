"""Unit tests for M11.65 (Gate G21, E38): masked key vault, token economics, and LLM egress guard."""

from __future__ import annotations

import pytest
from qsp_core.settings_spec import (
    compute_token_economics,
    estimate_cost_usd,
    mask_secret_fingerprint,
    preflight_estimate,
    usd_to_eur,
    validate_llm_egress_url,
)


def test_mask_secret_fingerprint_never_leaks_plaintext() -> None:
    dummy = "qsp-dummy-credential-alpha-998877"
    info = mask_secret_fingerprint(dummy, name="QSP_LLM_API_KEY", source="env", fallback="mock://")
    assert info["configured"] is True
    assert info["source"] == "env"
    assert info["fingerprint"] is not None and info["fingerprint"].startswith("sha256:")
    assert len(info["fingerprint"]) == len("sha256:") + 6
    assert dummy not in str(info)
    assert info["masked"].startswith("qsp") and info["masked"].endswith("877")

    empty = mask_secret_fingerprint("  ", name="FRED_API_KEY", source="fallback", fallback="TBILL13W")
    assert empty["configured"] is False
    assert empty["fingerprint"] is None
    assert empty["source"] == "fallback"


def test_token_economics_usd_eur_and_billing_modes() -> None:
    cost_usd = estimate_cost_usd(1_000_000, 500_000, 0, "gpt-4.1")
    # gpt-4.1: $2/1M in + $8/1M out => $2 + $4 = $6.00
    assert cost_usd == pytest.approx(6.0, rel=1e-12)
    assert usd_to_eur(6.0, 1.2) == pytest.approx(5.0, rel=1e-12)

    exps = [
        {
            "experiment_id": "exp1",
            "llm_model": "gpt-4.1",
            "tokens_in": 100_000,
            "tokens_out": 50_000,
            "n_attempts": 10,
            "counts": {"below_bar": 3, "staged": 1},
        }
    ]
    payg = compute_token_economics(exps, active_model="gpt-4.1", eur_usd_rate=1.2, billing_mode="payg")
    assert payg["total_cost_usd"] == pytest.approx(0.6, rel=1e-12)
    assert payg["total_cost_eur"] == pytest.approx(0.5, rel=1e-12)
    assert payg["eur_per_attempt"] == pytest.approx(0.05, rel=1e-12)
    assert payg["eur_per_causal_candidate"] == pytest.approx(0.125, rel=1e-12)
    assert payg["eur_per_staged_winner"] == pytest.approx(0.5, rel=1e-12)

    free = compute_token_economics(exps, active_model="gpt-4.1", eur_usd_rate=1.2, billing_mode="free_tier")
    assert free["total_cost_usd"] == 0.0
    assert free["total_cost_eur"] == 0.0
    assert free["list_cost_eur"] == pytest.approx(0.5, rel=1e-12)

    pf = preflight_estimate(
        attempts=5,
        avg_tokens_in=2000,
        avg_tokens_out=1000,
        model_id="gpt-4.1-mini",
        eur_usd_rate=1.0,
        billing_mode="payg",
    )
    # 10k in * $0.40/1M + 5k out * $1.60/1M = $0.004 + $0.008 = $0.012
    assert pf["estimated_cost_usd"] == pytest.approx(0.012, rel=1e-12)
    assert pf["estimated_cost_eur"] == pytest.approx(0.012, rel=1e-12)


def test_validate_llm_egress_url_blocks_unlisted_hosts() -> None:
    allow = ["openrouter.ai", "api.openai.com", "generativelanguage.googleapis.com"]
    ok_mock, _, _ = validate_llm_egress_url("mock://", allow)
    assert ok_mock is True
    ok_gem, _, _ = validate_llm_egress_url("https://generativelanguage.googleapis.com/v1beta/openai", allow)
    assert ok_gem is True
    ok_ollama, _, _ = validate_llm_egress_url("http://host.docker.internal:11434/v1", allow)
    assert ok_ollama is True
    ok_evil, _, reason = validate_llm_egress_url("https://evil.example.org/v1", allow)
    assert ok_evil is False and "blocked" in reason
    ok_ssrf, _, _ = validate_llm_egress_url("http://data-hub:8000/v1/state", allow)
    assert ok_ssrf is False
    ok_scheme, _, _ = validate_llm_egress_url("file:///etc/passwd", allow)
    assert ok_scheme is False
