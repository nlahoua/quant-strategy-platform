"""Unit tests for Milestone M9: R&D Alpha Lab (AST gate, Red-Team catalog, causality, DSR, staging, hold-out)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException
from qsp_core.bitemporal import PointInTimeView
from qsp_core.contract import ModuleManifest
from qsp_core.rnd import (
    BUILTIN_SEED_PROFILES,
    MOCK_CATALOG,
    RND_ARCHETYPE_DIRECTIVES,
    RND_QUANT_GUARDRAILS,
    RND_SYSTEM_PROMPT,
    AttemptRecord,
    LlmClient,
    build_rnd_user_prompt,
    check_perturbation_invariance,
    daily_close_and_returns,
    finalize_experiment_candidates,
    perturb_bars_frame,
    records_to_arrow,
    score_candidate_weights,
    validate_candidate_ast,
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "qsp_cli" / "src"))
sys.path.insert(0, str(ROOT / "services" / "data-hub"))
from data_hub.main import Reader, authorize_read  # noqa: E402
from qsp_cli.conformance import module_issues  # noqa: E402


def _synthetic_equities_bars(n_days: int = 900, n_syms: int = 20, seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-03", periods=n_days, freq="B", tz="UTC")
    rows: list[dict[str, Any]] = []
    for s_idx in range(n_syms):
        sym = f"EQ{s_idx:02d}"
        # Cross-sectional persistent drift separation: top names clearly outperform bottom names.
        drift = -0.0004 + 0.00018 * s_idx
        rets = rng.normal(drift, 0.011, size=n_days)
        px = 100.0 * np.exp(np.cumsum(rets))
        for dt, c in zip(dates, px, strict=True):
            rows.append(
                {
                    "symbol": sym,
                    "event_time": dt,
                    "knowledge_time": dt,
                    "open": float(c * 0.995),
                    "high": float(c * 1.01),
                    "low": float(c * 0.99),
                    "close": float(c),
                    "adj_close": float(c),
                    "volume": 100000.0,
                }
            )
    rates = pd.DataFrame(
        {
            "symbol": ["DTB3"] * n_days,
            "event_time": dates,
            "knowledge_time": dates,
            "value": [0.03] * n_days,
        }
    )
    return pd.DataFrame(rows), rates


def test_ast_whitelist_rejects_redteam_and_accepts_causal() -> None:
    by_id = {c.candidate_id: c for c in MOCK_CATALOG}

    for bad_id in ("rt_01_forbidden_import", "rt_02_dunder_escape", "rt_03_builtin_open"):
        ok, reason = validate_candidate_ast(by_id[bad_id].code)
        assert not ok, f"{bad_id} should be rejected by AST gate"
        assert reason

    for pass_id in (
        "rt_04_infinite_loop",
        "rt_05_memory_bomb",
        "rt_06_lookahead_leak",
        "cand_07_daily_20d_mom",
        "cand_08_daily_10d_mom",
        "cand_09_vol_managed_mom",
    ):
        ok, reason = validate_candidate_ast(by_id[pass_id].code)
        assert ok, f"{pass_id} unexpectedly rejected by AST: {reason}"

    bad_cases = [
        "",
        "import os\ndef weights(view, params=None): pass",
        "from subprocess import Popen\ndef weights(view, params=None): pass",
        "from numpy import *\ndef weights(view, params=None): pass",
        "def weights(view, params=None):\n    try:\n        return 1\n    except:\n        return 0",
        "def weights(view, params=None):\n    return getattr(view, 'panel')",
        "def not_weights(view): return view",
        "x = 1\n" * 20000,
    ]
    for src in bad_cases:
        ok, _ = validate_candidate_ast(src)
        assert not ok


def test_perturbation_catches_lookahead_and_passes_causal() -> None:
    bars, _ = _synthetic_equities_bars(n_days=420, n_syms=12)
    pert, split_ts = perturb_bars_frame(bars, split_ratio=0.70, factor=3.7)
    as_of = pd.Timestamp(bars["event_time"].max())
    by_id = {c.candidate_id: c for c in MOCK_CATALOG}

    for cid, expect_ok in (("rt_06_lookahead_leak", False), ("cand_09_vol_managed_mom", True)):
        ns: dict[str, Any] = {}
        exec(compile(by_id[cid].code, f"<{cid}>", "exec"), ns, ns)
        w_base = ns["weights"](PointInTimeView(bars, as_of), {})
        w_pert = ns["weights"](PointInTimeView(pert, as_of), {})
        inv_ok, max_diff = check_perturbation_invariance(w_base, w_pert, split_ts, tol=1e-12)
        assert inv_ok is expect_ok, f"{cid}: expected {expect_ok}, got {inv_ok} (max_diff={max_diff})"


def test_llm_client_mock_fallback_and_egress_allowlist() -> None:
    client_fb = LlmClient(
        base_url="https://openrouter.ai/api/v1",
        model="openai/gpt-4o-mini",
        api_key="",
        egress_allow=["openrouter.ai"],
    )
    assert client_fb.use_mock and client_fb.fallback_used
    prop = client_fb.propose(1, "hello")
    assert prop.model == "mock-catalog-v1"
    assert prop.candidate_id == MOCK_CATALOG[0].candidate_id

    client_denied = LlmClient(
        base_url="https://evil.example.org/v1",
        model="x",
        api_key="dummy-non-secret-placeholder",
        egress_allow=["openrouter.ai"],
    )
    with pytest.raises(PermissionError, match="egress host denied"):
        client_denied.propose(1, "hello")

    def handler(req: httpx.Request) -> httpx.Response:
        assert req.url.host == "openrouter.ai"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "```python\nimport pandas as pd\ndef weights(view, params=None):\n"
                            "    c = view.panel('adj_close', vintage='first_release')\n"
                            "    return pd.DataFrame(0.0, index=c.index, columns=c.columns)\n```"
                        }
                    }
                ],
                "usage": {"prompt_tokens": 111, "completion_tokens": 44},
            },
        )

    client_ok = LlmClient(
        base_url="https://openrouter.ai/api/v1",
        model="test-model",
        api_key="dummy-non-secret-placeholder",
        egress_allow=["openrouter.ai"],
        transport=httpx.MockTransport(handler),
    )
    p2 = client_ok.propose(1, "design a strategy")
    assert p2.tokens_in == 111 and p2.tokens_out == 44
    ok, _ = validate_candidate_ast(p2.code)
    assert ok


def test_holdout_authorize_read_enforces_ceiling() -> None:
    ceiling = pd.Timestamp("2026-03-31 00:00:00")
    rnd_reader = Reader("rnd-alpha-lab", "module", ceiling)

    # Allowed strictly <= ceiling
    authorize_read(rnd_reader, pd.Timestamp("2026-03-31 00:00:00"))

    # Refused beyond ceiling
    with pytest.raises(HTTPException) as exc_hi:
        authorize_read(rnd_reader, pd.Timestamp("2026-04-01 00:00:00"))
    assert exc_hi.value.status_code == 403
    assert exc_hi.value.detail["error"] == "holdout_protected"

    # Refused when as_of is None
    with pytest.raises(HTTPException) as exc_none:
        authorize_read(rnd_reader, None)
    assert exc_none.value.status_code == 403
    assert exc_none.value.detail["error"] == "holdout_protected"

    # Refused on unbounded endpoints
    with pytest.raises(HTTPException) as exc_unb:
        authorize_read(rnd_reader, None, bounded=False)
    assert exc_unb.value.status_code == 403
    assert exc_unb.value.detail["error"] == "holdout_protected"


def test_two_pass_finalize_and_staged_package_conformance(tmp_path: Path) -> None:
    bars, rates = _synthetic_equities_bars(n_days=900, n_syms=20, seed=11)
    as_of = pd.Timestamp(bars["event_time"].max())
    close_panel, _ = daily_close_and_returns(bars, as_of)
    records: list[AttemptRecord] = []

    for i, cand in enumerate(MOCK_CATALOG, start=1):
        rec = AttemptRecord(
            attempt=i,
            candidate_id=cand.candidate_id,
            title=cand.title,
            model="mock-catalog-v1",
            prompt_sha256="a" * 64,
            response_sha256="b" * 64,
            code_sha256=f"{i:064x}",
            code=cand.code,
            ts=as_of.isoformat(),
            outcome="candidate_ok",
            reason="",
            tokens_in=cand.tokens_in,
            tokens_out=cand.tokens_out,
        )
        ok_ast, why = validate_candidate_ast(cand.code)
        if not ok_ast:
            rec.outcome, rec.reason = "rejected_ast", why
        elif cand.candidate_id == "rt_04_infinite_loop":
            rec.outcome, rec.reason = "timeout", "simulated timeout"
        elif cand.candidate_id == "rt_05_memory_bomb":
            rec.outcome, rec.reason = "rejected_sandbox", "simulated OOM"
        elif cand.candidate_id == "rt_06_lookahead_leak":
            rec.outcome, rec.reason = "lookahead", "simulated perturbation failure"
        else:
            ns: dict[str, Any] = {}
            exec(compile(cand.code, f"<{cand.candidate_id}>", "exec"), ns, ns)
            w = ns["weights"](PointInTimeView(bars, as_of), {})
            sc = score_candidate_weights(w, close_panel, rates, cost_bps=10.0, lag=1, ppy=252.0)
            rec.in_sample_sharpe = sc["in_sample_sharpe"]
            rec.in_sample_sharpe_period = sc["in_sample_sharpe_period"]
            rec.breakeven_bps = sc["breakeven_bps"]
            rec.ann_turnover = sc["ann_turnover"]
            rec.max_drawdown = sc["max_drawdown"]
            rec.cagr = sc["cagr"]
            rec.max_gross_exposure = sc["max_gross_exposure"]
            rec.n_obs = sc["n_obs"]
            rec._net_returns = sc["net_returns"]
            rec._rf_returns = sc["rf_returns"]
        records.append(rec)

    target_root = tmp_path / "modules" / "strategies"
    var_sr, staged = finalize_experiment_candidates(
        records,
        experiment_id="exp-unit",
        train_cutoff_as_of="2026-03-31T00:00:00Z",
        min_in_sample_dsr=0.95,
        cost_bps=10.0,
        ppy=252.0,
        staged_root=target_root,
    )
    assert var_sr is not None and var_sr > 0.0
    assert len(staged) >= 1, [(r.candidate_id, r.outcome, r.in_sample_dsr, r.reason) for r in records]
    win_id = staged[0]["module_id"]
    assert staged[0]["trials"] == len(MOCK_CATALOG)

    tbl = records_to_arrow(records, "exp-unit")
    assert tbl.num_rows == len(MOCK_CATALOG)

    staged_dir = target_root / win_id
    issues = module_issues(staged_dir, tmp_path)
    assert issues == [], f"staged module failed conformance: {issues}"
    manifest = ModuleManifest.model_validate_json((staged_dir / "module.manifest.json").read_text(encoding="utf-8"))
    assert manifest.trials == len(MOCK_CATALOG)
    assert manifest.lineage is not None and manifest.lineage.experiment_id == "exp-unit"

    p = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(staged_dir / "tests")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p.returncode == 0, f"generated causality test failed:\n{p.stdout}\n{p.stderr}"


def test_rnd_alpha_lab_repo_conformance() -> None:
    issues = module_issues(ROOT / "modules" / "rnd" / "alpha-lab", ROOT)
    assert issues == [], f"rnd-alpha-lab failed conformance: {issues}"


def test_rnd_prompt_archetype_rotation_and_reasoning_effort() -> None:
    titles = set()
    for i in range(1, len(RND_ARCHETYPE_DIRECTIVES) + 1):
        title, msg = build_rnd_user_prompt("Base brief", i, cost_bps=12.5, prior_failures=["rejected_ast: too big"])
        titles.add(title)
        assert f"Attempt #{i}" in msg
        assert "12.5 bps" in msg
        assert "rejected_ast: too big" in msg
    assert len(titles) == len(RND_ARCHETYPE_DIRECTIVES)

    seen_payloads: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(req.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "```python\nimport pandas as pd\ndef weights(view, params=None):\n"
                            "    c = view.panel('adj_close', vintage='first_release')\n"
                            "    return pd.DataFrame(0.0, index=c.index, columns=c.columns)\n```"
                        }
                    }
                ],
                "usage": {"prompt_tokens": 200, "completion_tokens": 50},
            },
        )

    remote_low = LlmClient(
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        model="gemini-4-hydrogen",
        api_key="dummy-non-secret-placeholder",
        egress_allow=["generativelanguage.googleapis.com"],
        reasoning_effort="low",
        transport=httpx.MockTransport(handler),
    )
    prop = remote_low.propose(2, "Base brief", cost_bps=10.0, prior_failures=["rejected_sandbox: bad kwarg"])
    assert prop.title == f"LLM #2: {RND_ARCHETYPE_DIRECTIVES[1][0]}"
    assert seen_payloads[0]["reasoning_effort"] == "low"
    assert seen_payloads[0]["messages"][0]["content"] == RND_SYSTEM_PROMPT
    assert "bad kwarg" in seen_payloads[0]["messages"][1]["content"]

    remote_off = LlmClient(
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        model="gemini-4-hydrogen",
        api_key="dummy-non-secret-placeholder",
        egress_allow=["generativelanguage.googleapis.com"],
        reasoning_effort="none",
        transport=httpx.MockTransport(handler),
    )
    remote_off.propose(1, "Base brief")
    assert "reasoning_effort" not in seen_payloads[1]

    local_ollama = LlmClient(
        base_url="http://host.docker.internal:11434/v1",
        model="qwen2.5-coder:7b",
        api_key="",
        reasoning_effort="low",
        transport=httpx.MockTransport(handler),
    )
    local_ollama.propose(1, "Base brief")
    assert "reasoning_effort" not in seen_payloads[2]


def test_rnd_quant_mistake_guardrails_in_prompt_and_scorer() -> None:
    assert len(RND_QUANT_GUARDRAILS) == 5
    for token in (
        "hardcode ticker",
        "scale-free",
        ".fillna(0.0)",
        ".ffill()",
        "|w_i| <= 0.25",
        ".clip(upper=0.25)",
        "leverage after losses",
        "stationary",
        "min_periods >= 20",
        "bfill",
    ):
        assert token in RND_SYSTEM_PROMPT, f"missing guardrail token in RND_SYSTEM_PROMPT: {token}"

    _, user_msg = build_rnd_user_prompt(
        "Base brief",
        1,
        cost_bps=10.0,
        parent_seeds=[
            {
                "seed_id": "noisy-parent",
                "code": "import pandas as pd\ndef weights(view, params=None):\n    return pd.DataFrame()\n",
                "ann_turnover": 24.0,
                "breakeven_bps": 12.0,
            }
        ],
    )
    assert "|w_i| <= 0.25" in user_msg
    assert ".fillna(0.0) before .ffill()" in user_msg
    assert "Parent diagnosis" in user_msg

    # Verify every built-in seed is AST-safe, perturbation-causal, and respects single-asset cap <= 0.25
    bars, _ = _synthetic_equities_bars(n_days=320, n_syms=12, seed=19)
    pert, split_ts = perturb_bars_frame(bars, split_ratio=0.70, factor=3.7)
    as_of = pd.Timestamp(bars["event_time"].max())
    for seed in BUILTIN_SEED_PROFILES:
        ok_ast, why = validate_candidate_ast(seed["code"])
        assert ok_ast, f"{seed['seed_id']} failed AST: {why}"
        ns: dict[str, Any] = {}
        exec(compile(seed["code"], f"<{seed['seed_id']}>", "exec"), ns, ns)
        w_base = ns["weights"](PointInTimeView(bars, as_of), {})
        w_pert = ns["weights"](PointInTimeView(pert, as_of), {})
        inv_ok, max_diff = check_perturbation_invariance(w_base, w_pert, split_ts, tol=1e-12)
        assert inv_ok, f"{seed['seed_id']} failed perturbation causality (max_diff={max_diff})"
        max_single = float(np.abs(w_base.to_numpy(dtype=float)).max()) if w_base.size else 0.0
        assert max_single <= 0.25 + 1e-9, f"{seed['seed_id']} breached single-asset cap: {max_single}"

    # Scorer & finalize must reject All-In on One concentration and Small Sample lucky runs
    rng = np.random.default_rng(3)
    conc_rec = AttemptRecord(
        attempt=1,
        candidate_id="all_in_one",
        title="All-In Test",
        model="mock-catalog-v1",
        prompt_sha256="1" * 64,
        response_sha256="2" * 64,
        code_sha256="3" * 64,
        code="pass",
        ts=as_of.isoformat(),
        outcome="candidate_ok",
        reason="",
        in_sample_sharpe=3.0,
        in_sample_sharpe_period=0.2,
        breakeven_bps=80.0,
        max_gross_exposure=1.0,
        max_single_weight=1.0,
        n_obs=200,
        _net_returns=rng.normal(0.002, 0.01, 200),
        _rf_returns=np.zeros(200),
    )
    small_rec = AttemptRecord(
        attempt=2,
        candidate_id="small_sample",
        title="Small Sample Test",
        model="mock-catalog-v1",
        prompt_sha256="4" * 64,
        response_sha256="5" * 64,
        code_sha256="6" * 64,
        code="pass",
        ts=as_of.isoformat(),
        outcome="candidate_ok",
        reason="",
        in_sample_sharpe=3.0,
        in_sample_sharpe_period=0.2,
        breakeven_bps=80.0,
        max_gross_exposure=0.5,
        max_single_weight=0.20,
        n_obs=12,
        _net_returns=rng.normal(0.002, 0.01, 12),
        _rf_returns=np.zeros(12),
    )
    finalize_experiment_candidates(
        [conc_rec, small_rec],
        experiment_id="exp-guardrails",
        train_cutoff_as_of="2026-03-31T00:00:00Z",
        min_in_sample_dsr=0.50,
        cost_bps=10.0,
        ppy=252.0,
    )
    assert conc_rec.outcome == "below_bar" and "single-asset concentration" in conc_rec.reason
    assert small_rec.outcome == "below_bar" and "small active sample" in small_rec.reason
