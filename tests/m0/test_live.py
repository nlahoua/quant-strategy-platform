"""M0 Go/No-Go gates against the running stack (`qsp up` first): `uv run pytest -m live tests/m0`.

The gates live in ``scripts/verify_m0_demo.py`` so they can also run (and write their evidence) without
pytest; this suite runs that script once and turns each gate into its own test result.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "docs" / "evidence" / "m0-verification.json"

pytestmark = pytest.mark.live


@pytest.fixture(scope="module")
def verification() -> dict:
    try:
        httpx.get("http://localhost:8088/api/control/health", timeout=3).raise_for_status()
    except httpx.HTTPError:
        pytest.skip("stack not running – start it with `qsp up`")
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "verify_m0_demo.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=600,
    )
    print(proc.stdout[-4000:])
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


@pytest.mark.parametrize("gate", ["G1", "G2", "G3", "G4", "G5"])
def test_gate(verification: dict, gate: str) -> None:
    failed = [c for c in verification["checks"] if c["gate"] == gate and not c["passed"]]
    assert verification["gates"][gate], f"{gate} failed: {failed}"


def test_slider_round_trip_is_interactive(verification: dict) -> None:
    perf = [c for c in verification["checks"] if c["gate"] == "perf"]
    assert perf and all(c["passed"] for c in perf), perf
