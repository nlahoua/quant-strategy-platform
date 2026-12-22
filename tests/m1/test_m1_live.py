"""M1 gates against the running stack (`qsp up` first): `uv run pytest -m live tests/m1`.

H  = platform hardening (static conformance, egress without inter-container traffic, token-required reads,
     container hardening, control-plane restart);
G7 = live topology view without the Docker socket (zones, probes, conformance, hot-plug, shadow containers);
G8 = observability as a hot-pluggable module (HTTP-SD only, provisioned dashboards, removal leaves the core intact).

The gates live in ``scripts/verify_m1.py`` (which also writes ``docs/evidence/m1-verification.json``); this suite
runs the script once and turns each gate into its own test result.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "docs" / "evidence" / "m1-verification.json"

pytestmark = pytest.mark.live


@pytest.fixture(scope="module")
def verification() -> dict:
    try:
        httpx.get("http://localhost:8088/api/control/health", timeout=3).raise_for_status()
    except httpx.HTTPError:
        pytest.skip("stack not running – start it with `qsp up`")
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "verify_m1.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=1500,
    )
    print(proc.stdout[-6000:])
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


@pytest.mark.parametrize("gate", ["H", "G7", "G8"])
def test_gate(verification: dict, gate: str) -> None:
    failed = [c for c in verification["checks"] if c["gate"] == gate and not c["passed"]]
    assert verification["gates"][gate], f"{gate} failed: {failed}"


def test_hot_plug_latencies_within_budget(verification: dict) -> None:
    """The headline numbers: map ≤ 5 s after container start, Prometheus target ≤ 10 s (both asserted in the gates,
    restated here so a regression shows up under its own name)."""
    names = {c["check"]: c for c in verification["checks"]}
    for needle in ("appears on the map ≤ 5 s", "Prometheus target ≤ 10 s"):
        hits = [c for k, c in names.items() if needle in k]
        assert hits and all(c["passed"] for c in hits), (needle, hits)
