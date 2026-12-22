"""Unit tests for M11.66 (Gate G22, E39): Evolutionary Strategy Lab & Growing Strategy Catalog."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from qsp_core import rnd, sim
from qsp_core.arrowio import frame_to_table, table_to_ipc
from qsp_core.contract import CAPABILITY_SCHEMAS


def test_sanitize_seed_profile_strips_holdout_and_blocks_future_ts() -> None:
    dirty = {
        "seed_id": "strat-test",
        "title": "Test Strategy",
        "code": "import pandas as pd\ndef weights(view, params=None):\n    return pd.DataFrame()\n",
        "in_sample_sharpe": 1.25,
        "oos_sharpe": 9.99,
        "holdout_return": 0.42,
        "post_publication": {"sharpe": 5.0},
        "nested": {"post_cutoff_alpha": 1.0},
        "as_of": "2026-03-30T00:00:00Z",
    }
    clean = rnd.sanitize_seed_profile(dirty, "2026-03-31T00:00:00Z")
    assert clean["in_sample_sharpe"] == 1.25
    assert "oos_sharpe" not in clean
    assert "holdout_return" not in clean
    assert "post_publication" not in clean
    assert clean["code_sha256"]

    with pytest.raises(ValueError, match="holdout_leak_detected"):
        rnd.sanitize_seed_profile({**dirty, "as_of": "2026-06-15T00:00:00Z"}, "2026-03-31T00:00:00Z")


def test_builtin_seed_profiles_pass_ast_whitelist() -> None:
    assert len(rnd.BUILTIN_SEED_PROFILES) >= 7
    for seed in rnd.BUILTIN_SEED_PROFILES:
        ok, reason = rnd.validate_candidate_ast(seed["code"])
        assert ok, f"{seed['seed_id']} failed AST: {reason}"


def test_evolutionary_prompts_and_mock_catalog_selection() -> None:
    client = rnd.LlmClient(base_url="mock://")
    pa_s = dict(rnd.BUILTIN_SEED_PROFILES[0])
    pb_s = dict(rnd.BUILTIN_SEED_PROFILES[1])
    pa_s["oos_sharpe"] = 99.9  # must never enter prompt

    _, prompt0 = rnd.build_rnd_user_prompt("base", 1, hypothesis="Low turnover alpha")
    assert "FROM SCRATCH" in prompt0 and "Low turnover alpha" in prompt0

    _, prompt1 = rnd.build_rnd_user_prompt("base", 1, parent_seeds=[pa_s], hypothesis="Cut turnover")
    assert "MUTATION" in prompt1 and pa_s["seed_id"] in prompt1 and "99.9" not in prompt1

    _, prompt2 = rnd.build_rnd_user_prompt("base", 1, parent_seeds=[pa_s, pb_s], hypothesis="Combine signals")
    assert "CROSSOVER" in prompt2 and pb_s["seed_id"] in prompt2

    p0 = client.propose(1, "base", parent_seeds=[])
    p1 = client.propose(1, "base", parent_seeds=[pa_s])
    p2 = client.propose(1, "base", parent_seeds=[pa_s, pb_s])
    assert p0.candidate_id == rnd.MOCK_CATALOG[0].candidate_id
    assert p1.candidate_id == rnd.MOCK_MUTATION_CATALOG[0].candidate_id
    assert p2.candidate_id == rnd.MOCK_CROSSOVER_CATALOG[0].candidate_id


def test_novelty_correlation_gate_and_overrides() -> None:
    rng = np.random.default_rng(42)
    base_ret = rng.normal(0.0005, 0.01, 120)
    near_clone = base_ret * 0.999
    refs = [
        {
            "seed_id": "parent-a",
            "code_sha256": "aaa",
            "in_sample_dsr": 0.90,
            "breakeven_bps": 20.0,
            "net_returns": base_ret,
        }
    ]

    # Clone without improvement -> flagged redundant_clone
    res_block = rnd.evaluate_novelty_gate(
        near_clone,
        cand_dsr=0.91,
        cand_breakeven_bps=25.0,
        references=refs,
        cand_code_sha256="bbb",
        evolution_mode="mutation",
    )
    assert res_block["is_redundant_clone"] is True
    assert res_block["max_corr_existing"] > 0.99
    assert "redundant_clone" in res_block["reason"]

    # Override via >= +0.03 DSR gain
    res_dsr = rnd.evaluate_novelty_gate(
        near_clone,
        cand_dsr=0.935,
        cand_breakeven_bps=20.0,
        references=refs,
        cand_code_sha256="bbb",
        evolution_mode="mutation",
    )
    assert res_dsr["is_redundant_clone"] is False

    # Override via >= +15 bps breakeven gain
    res_be = rnd.evaluate_novelty_gate(
        near_clone,
        cand_dsr=0.90,
        cand_breakeven_bps=36.0,
        references=refs,
        cand_code_sha256="bbb",
        evolution_mode="mutation",
    )
    assert res_be["is_redundant_clone"] is False


def test_datahub_rnd_evolution_context_and_catalog(monkeypatch: pytest.MonkeyPatch) -> None:
    from data_hub import main

    admin_hdr = {"Authorization": "Bearer test-admin-token"}
    monkeypatch.setattr(main, "VIEWER_TOKEN", "viewer-tok")
    viewer = TestClient(main.app, headers={"Authorization": "Bearer viewer-tok"})
    admin = TestClient(main.app, headers=admin_hdr)
    ingest = TestClient(main.ingest_app)

    # Seed small snapshot for commit
    mkt = sim.generate_market(2026, start=pd.Timestamp("2025-01-01", tz="UTC"), n_days=40, inject_faults=False)
    sess = ingest.post(
        "/v1/ingest/sessions/open",
        json={"module_id": "simulator", "data_mode": "simulated", "rng_seed": 2026, "run_id": "m1166-sim"},
    ).json()
    for cap, df in mkt.items():
        if not df.empty:
            for _, part in df.groupby("symbol"):
                ingest.post(
                    f"/v1/ingest/{cap}",
                    content=table_to_ipc(
                        frame_to_table(part, CAPABILITY_SCHEMAS[cap]), {"session_id": sess["session_id"]}
                    ),
                )
    ingest.post("/v1/ingest/sessions/close", json={"session_id": sess["session_id"]})
    snap = admin.post("/v1/snapshots/commit", json={"data_mode": "simulated"}).json()["snapshot_hash"]

    # Hold-out bounded token -> 403 post-cutoff on /v1/rnd/evolution-context
    async def resolve(token: str):
        if token == "rnd-tok-1166":
            return {"module_id": "rnd-alpha-lab", "kind": "rnd", "read_ceiling": "2026-03-31T00:00:00+00:00"}
        return None

    monkeypatch.setattr(main, "_resolve_lease", resolve)
    main._reader_cache.clear()
    rnd_client = TestClient(main.app, headers={"Authorization": "Bearer rnd-tok-1166"})
    assert rnd_client.get("/v1/rnd/evolution-context").status_code == 400
    assert rnd_client.get("/v1/rnd/evolution-context", params={"as_of": "2026-06-15T00:00:00Z"}).status_code == 403
    ok_ctx = rnd_client.get("/v1/rnd/evolution-context", params={"as_of": "2026-03-31T00:00:00Z"})
    assert ok_ctx.status_code == 200
    assert len(ok_ctx.json()["seeds"]) >= 7

    # Publish rnd_trials carrying a catalog entry & verify GET /v1/rnd/catalog + archive
    rec = rnd.AttemptRecord(
        attempt=1,
        candidate_id="mut_02_low_turn",
        title="Low Turnover Test",
        model="mock-catalog-v1",
        prompt_sha256="p" * 64,
        response_sha256="r" * 64,
        code_sha256="c" * 64,
        code="import pandas as pd\ndef weights(view, params=None):\n    return pd.DataFrame()\n",
        ts="2026-12-21T00:00:00+00:00",
        outcome="below_bar",
        reason="test",
        in_sample_sharpe=0.85,
        in_sample_dsr=0.72,
        breakeven_bps=22.0,
        ann_turnover=4.2,
        generation=1,
        evolution_mode="mutation",
        parent_ids=["strat-cluster-momentum"],
        delta_sharpe=0.10,
        cumulative_trials_n=10,
        _equity_t=[1704067200 + i * 86400 for i in range(15)],
        _equity_v=[1.0 + i * 0.005 for i in range(15)],
    )
    cat_rows = rnd.build_catalog_entries(
        [rec], experiment_id="exp1166", train_cutoff_as_of="2026-03-31T00:00:00Z", hypothesis="cut churn"
    )
    tbl = rnd.records_to_arrow([rec], "exp1166")
    env = {
        "module_id": "rnd-alpha-lab",
        "module_version": "0.1.0",
        "module_kind": "rnd",
        "data_mode": "simulated",
        "snapshot_hash": snap,
        "rng_seed": 2026,
        "as_of": "2026-03-31T00:00:00+00:00",
        "run_id": "rnd-exp1166",
        "created_at": "2026-12-21T00:00:00+00:00",
        "trials": 1,
        "params": {"experiment_id": "exp1166", "catalog_entries": cat_rows},
    }
    assert admin.post("/v1/results", params={"kind": "rnd_trials"}, content=table_to_ipc(tbl, env)).status_code == 200

    cat_resp = viewer.get("/v1/rnd/catalog")
    assert cat_resp.status_code == 200
    cbody = cat_resp.json()
    assert cbody["catalog_ram_overhead_mib"] == 0.0
    assert any(e["catalog_id"] == "exp1166:1" for e in cbody["entries"])

    arch = admin.post("/v1/rnd/catalog/exp1166:1/archive", params={"archived": "true"})
    assert arch.status_code == 200 and arch.json()["status"] == "archived"


def test_aligned_return_corr_disjoint_timestamps_returns_none() -> None:
    """Identical return curves shifted 365 days apart MUST return None (never positional tail)."""
    n = 60
    t1 = [1704067200 + i * 86400 for i in range(n)]
    t2 = [1704067200 + (i + 365) * 86400 for i in range(n)]
    eq = [float(np.exp(0.001 * i + 0.01 * np.sin(i * 0.4))) for i in range(n)]
    rets = np.diff(eq) / np.asarray(eq[:-1])
    ref = {"seed_id": "shifted", "equity_t": t2, "equity_v": eq, "net_returns": rets.tolist()}
    assert rnd._aligned_return_corr(rets, ref, cand_equity_t=t1, cand_equity_v=eq) is None
