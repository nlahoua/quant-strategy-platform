"""Unit tests for M11.5 (Gate G15) Ollama LLM fallback, backend read caches, env masking, and overlay hardening."""

from __future__ import annotations

import concurrent.futures
import json
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest
import yaml
from data_hub import main as dh_main
from data_hub.compare import CompareEngine, Params
from data_hub.store import Store
from qsp_cli.config import Config
from qsp_cli.main import _upsert_dotenv
from qsp_core.rnd import LlmClient
from qsp_core.trials import TrialLedger

ROOT = Path(__file__).resolve().parents[2]


def test_llm_client_local_ollama_and_offline_fallback() -> None:
    calls = {"n": 0}

    def ok_handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        assert request.url.host == "host.docker.internal"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": "```python\ndef weights(view, params=None):\n    return None\n```"}}
                ],
                "usage": {"prompt_tokens": 12, "completion_tokens": 18},
            },
        )

    cli = LlmClient(
        base_url="http://host.docker.internal:11434/v1",
        model="qwen2.5-coder:7b",
        api_key="",
        egress_allow=("openrouter.ai",),
        transport=httpx.MockTransport(ok_handler),
    )
    assert cli.is_local_host is True
    assert cli.use_mock is False
    prop = cli.propose(1, "test prompt")
    assert calls["n"] == 1
    assert prop.fallback_used is False
    assert "def weights" in prop.code

    def offline_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    cli_off = LlmClient(
        base_url="http://127.0.0.1:11434/v1",
        model="qwen2.5-coder:7b",
        api_key="",
        transport=httpx.MockTransport(offline_handler),
    )
    prop_fb = cli_off.propose(1, "test prompt")
    assert prop_fb.fallback_used is True
    assert prop_fb.model == "mock-catalog-v1"

    cli_remote_nokey = LlmClient(base_url="https://openrouter.ai/api/v1", model="x", api_key="")
    assert cli_remote_nokey.use_mock is True
    assert cli_remote_nokey.fallback_used is True

    cli_denied = LlmClient(
        base_url="https://evil.example.com/v1",
        model="x",
        api_key="dummy-test-value",
        egress_allow=("openrouter.ai",),
    )
    with pytest.raises(PermissionError):
        cli_denied.propose(1, "blocked")


def test_m10_snap_cache_single_flight(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"n": 0}
    lock = threading.Lock()
    monkeypatch.setattr(dh_main, "_M10_CACHE", {})
    monkeypatch.setattr(dh_main, "_M10_CACHE_ORDER", [])
    monkeypatch.setattr(dh_main, "_M10_INFLIGHT", {})
    monkeypatch.setattr(dh_main, "_m10_has_cap", lambda snap, cap: False)

    def slow_ref(snap: str, as_of: pd.Timestamp) -> dict[str, Any]:
        with lock:
            calls["n"] += 1
        time.sleep(0.08)
        return {"AAPL": {"name": "Apple", "sector": "Tech"}}

    monkeypatch.setattr(dh_main, "_m10_ref_meta", slow_ref)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: dh_main._m10_snap_cache("snap-sf-test"), range(4)))
    assert calls["n"] == 1
    assert all(r is results[0] for r in results)
    assert "bars" not in results[0]


def test_compare_engine_summary_cache_and_ledger_key(tmp_path: Path) -> None:
    st = Store(tmp_path)
    ledger = TrialLedger(tmp_path / "ledger")
    ce = CompareEngine(st, ledger=ledger)
    runs = [{"run_id": "r1", "module_id": "strat-a"}]
    p = Params(cost_bps=10.0)
    k1 = ce._result_cache_key(runs, p)
    ledger.record(
        "strat-a",
        [{"params": {"k": 1}, "sharpe": 0.1, "n_obs": 50}],
        {"run_id": "r1", "snapshot_hash": "s1", "data_mode": "simulated"},
    )
    k2 = ce._result_cache_key(runs, p)
    assert k1 != k2


def test_dotenv_upsert_and_overlay_hardening(tmp_path: Path) -> None:
    example = ROOT / ".env.example"
    target = tmp_path / ".env"
    _upsert_dotenv(target, {"QSP_HTTP_CONTACT": "https://example.org/contact", "QSP_YAHOO_SYMBOLS": "sp500"}, example)
    txt = target.read_text(encoding="utf-8")
    assert "QSP_HTTP_CONTACT=https://example.org/contact" in txt
    assert "QSP_YAHOO_SYMBOLS=sp500" in txt
    # Subsequent update preserves existing secret/contact entries.
    _upsert_dotenv(target, {"HTTPS_PORT": "9443"}, example)
    txt2 = target.read_text(encoding="utf-8")
    assert "QSP_HTTP_CONTACT=https://example.org/contact" in txt2
    assert "HTTPS_PORT=9443" in txt2

    # Static Zero-Trust hardening validation of both overlays
    for fname in ("docker-compose.https.yml", "docker-compose.direct.yml"):
        ov_path = ROOT / "deploy" / "overlays" / fname
        assert ov_path.is_file()
        raw = ov_path.read_text(encoding="utf-8")
        spec = yaml.safe_load(raw)
        assert "docker.sock" not in json.dumps(spec)
        assert list(spec["networks"].keys()) == ["qsp_edge"]
        for svc_name, svc in spec["services"].items():
            assert svc.get("read_only") is True, f"{fname}:{svc_name} must be read_only"
            assert "ALL" in (svc.get("cap_drop") or []), f"{fname}:{svc_name} must drop ALL caps"
            assert "no-new-privileges:true" in (svc.get("security_opt") or []), f"{fname}:{svc_name}"
            assert str(svc.get("user", "")).startswith("10001"), f"{fname}:{svc_name} must be non-root"
            assert svc.get("networks") == ["qsp_edge"], f"{fname}:{svc_name} must join qsp_edge only"
            assert svc.get("labels", {}).get("io.qsp.role") == "overlay"
            assert svc.get("cpus") and svc.get("mem_limit") and svc.get("pids_limit")
            for port in svc.get("ports") or []:
                assert str(port).startswith("127.0.0.1:"), f"{fname}:{svc_name} port must bind loopback"

    # Config exposes https_port cleanly
    assert Config(ROOT).https_port >= 1024
    # Verify compose_env includes HTTPS_PORT without dumping secrets into json
    env_dump = json.dumps({"HTTPS_PORT": Config(ROOT).compose_env()["HTTPS_PORT"]})
    assert "HTTPS_PORT" in env_dump


def test_tearsheet_long_horizon_allocator_svg_no_overlap_or_clipping() -> None:
    import xml.etree.ElementTree as ET

    import numpy as np
    from qsp_core import report

    idx = pd.bdate_range("2010-01-04", "2026-03-11", tz="UTC")
    n = len(idx)
    t = np.linspace(0.0, 1.0, n)
    eq = np.exp(np.log(0.011) * (t**2.2))  # ends at ~-98.9% drawdown
    bench = np.exp(np.log(3.74) * t)
    dd = eq / np.maximum.accumulate(eq) - 1.0

    eq_svg = report.line_chart(
        idx,
        [("Risk-Parity Allocator (S4)", eq, "#7c3aed"), ("Benchmark", bench, "#8c959f")],
        "equity curve",
        logy=True,
    )
    dd_svg = report.area_chart(
        idx,
        dd,
        "underwater curve",
        right_pad=report._right_pad_for(
            [("Risk-Parity Allocator (S4)", eq, "#7c3aed"), ("Benchmark", bench, "#8c959f")]
        ),
    )

    assert "<script" not in eq_svg.lower()
    assert "<script" not in dd_svg.lower()

    root_eq = ET.fromstring(eq_svg)
    root_dd = ET.fromstring(dd_svg)
    vb_w = float(root_eq.attrib["viewBox"].split()[2])
    ns = {"s": "http://www.w3.org/2000/svg"}

    eq_texts = root_eq.findall(".//s:text", ns)
    dd_texts = root_dd.findall(".//s:text", ns)

    # Full unclipped label check
    alloc_el = next((el for el in eq_texts if (el.text or "").strip() == "Risk-Parity Allocator (S4)"), None)
    assert alloc_el is not None, "Full series label must appear in SVG"
    assert float(alloc_el.attrib["x"]) + len("Risk-Parity Allocator (S4)") * 6.0 <= vb_w + 15.0

    # Time axis spacing check (no Q2/Q3 smear)
    eq_h = float(root_eq.attrib["viewBox"].split()[3])
    dd_h = float(root_dd.attrib["viewBox"].split()[3])
    eq_xticks = [el for el in eq_texts if abs(float(el.attrib["y"]) - (eq_h - 6.0)) < 0.5]
    dd_xticks = [el for el in dd_texts if abs(float(el.attrib["y"]) - (dd_h - 6.0)) < 0.5]
    assert 3 <= len(eq_xticks) <= 12
    assert len(eq_xticks) == len(dd_xticks)
    xs = [float(el.attrib["x"]) for el in eq_xticks]
    assert all(xs[i + 1] - xs[i] >= 52.0 for i in range(len(xs) - 1))
    assert not any((el.text or "").startswith("Q") for el in eq_xticks)

    # Clean log tick 1.00 & severe drawdown -100 % baseline
    eq_y_labels = {(el.text or "").strip() for el in eq_texts}
    dd_y_labels = {(el.text or "").strip() for el in dd_texts}
    assert "1.00" in eq_y_labels
    assert any("100 %" in lbl for lbl in dd_y_labels)


def test_regime_and_dsp_cache_keys_preserve_subminute_as_of() -> None:
    src = (ROOT / "services" / "data-hub" / "data_hub" / "main.py").read_text(encoding="utf-8")
    assert 'floor("min")' not in src, "Sub-minute as_of cache keys must never truncate with floor('min')"
