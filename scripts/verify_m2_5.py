"""M2.5 acceptance (G11): network map v2, the lease-only ingest listener and the egress allowlist.

    uv run qsp up
    uv run python scripts/verify_m2_5.py            # all checks, writes docs/evidence/m2_5-verification.json
    uv run python scripts/verify_m2_5.py L A        # a subset (no evidence file)
    uv run python scripts/verify_m2_5.py --keep     # leave the online sources running afterwards

L   lease listener  from qsp_ingest the control-plane answers only register / heartbeat / unregister (+ a bare
                    /health); topology, registry, metrics, pipeline and docs are not even routed there. From
                    qsp_compute the full API answers. Ingest modules keep heartbeating from qsp_ingest (E19).
A   allowlist       every module on qsp_egress declares egress.allow (contract 1.2) and the topology shows it as an
                    SDK control; inside a running source the SDK reaches an allowlisted host and refuses a foreign
                    one before a connection is opened (E19 stage 1)
M   map             the live /v1/topology lays out with ELK without a single rule violation, deterministically, every
                    module placed, boundary nodes on their line; in a real browser a hot-plugged module appears on the
                    map ≤ 5 s after its registration and the map reports "all layout rules hold" (PLAN 3.17)

The online sources are plugged in for the checks and removed again afterwards (unless --keep). Regressions G1–G8
and the M2 gates are separate runs: verify_m0_demo.py, verify_m1.py, verify_m2.py. The browser check needs a local
Chrome/Chromium (CHROME=<path>); without one it is reported as skipped.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_m0_demo as v0

ROOT, CFG, HTTP = v0.ROOT, v0.CFG, v0.HTTP
check, sh, qsp, wait = v0.check, v0.sh, v0.qsp, v0.wait
RESULTS, EVIDENCE = v0.RESULTS, v0.EVIDENCE
BASE = v0.BASE

ONLINE = ("binance", "yahoo", "kenneth-french", "fred", "wikipedia")
WORKBENCH = ROOT / "services" / "ui-workbench"


def skip(gate: str, name: str, reason: str) -> None:
    RESULTS.append({"gate": gate, "check": name, "passed": True, "skipped": True, "detail": reason})
    print(f"  \033[33mSKIP\033[0m  {gate}  {name}  – {reason}")


def topology() -> dict[str, Any]:
    return HTTP.get("/api/control/v1/topology").json()


def topo_modules() -> dict[str, dict[str, Any]]:
    return {m["module_id"]: m for m in topology()["modules"]}


def plug(modules: tuple[str, ...]) -> dict[str, Any]:
    reg: dict[str, Any] = {}
    present = v0.modules()
    for m in modules:
        if m in present:
            reg[m] = "already registered"
            continue
        out = qsp("module", "add", m, check=False)
        found = re.search(r"registered ([\d.]+)s after", out.stdout.replace("\n", " "))
        reg[m] = float(found.group(1)) if found else f"failed: {(out.stdout + out.stderr)[-200:]}"
    return reg


HTTP_IN = """
import json, sys, urllib.request, urllib.error
out = {}
for name, method, url in json.loads(sys.argv[1]):
    data = b"{}" if method in ("POST", "DELETE") else None
    req = urllib.request.Request(url, method=method, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            out[name] = [r.status, r.read(400).decode("utf-8", "replace")]
    except urllib.error.HTTPError as e:
        out[name] = [e.code, ""]
    except Exception as e:
        out[name] = [0, type(e).__name__]
print(json.dumps(out))
"""


def http_in(container: str, calls: list[tuple[str, str, str]]) -> dict[str, list[Any]]:
    out = sh("docker", "exec", container, "python", "-c", HTTP_IN, json.dumps(calls), timeout=90).stdout
    return json.loads(out.strip().splitlines()[-1])


# ---------------------------------------------------------------------------------------------------
# L – the control-plane's lease-only listener on qsp_ingest
# ---------------------------------------------------------------------------------------------------

CP = "http://control-plane:8000"
NOT_ROUTED = [
    ("GET /v1/topology", "GET", f"{CP}/v1/topology"),
    ("GET /v1/modules", "GET", f"{CP}/v1/modules"),
    ("GET /v1/capabilities", "GET", f"{CP}/v1/capabilities"),
    ("GET /v1/prometheus/targets", "GET", f"{CP}/v1/prometheus/targets"),
    ("GET /v1/gateway/authorize", "GET", f"{CP}/v1/gateway/authorize"),
    ("POST /v1/leases/resolve", "POST", f"{CP}/v1/leases/resolve"),
    ("POST /v1/pipeline/run", "POST", f"{CP}/v1/pipeline/run"),
    ("GET /metrics", "GET", f"{CP}/metrics"),
    ("GET /openapi.json", "GET", f"{CP}/openapi.json"),
    ("GET /docs", "GET", f"{CP}/docs"),
]


def lease() -> None:
    print("\nL  lease-only listener (E19)")
    for container in ("qsp-binance", "qsp-simulator"):
        res = http_in(
            container,
            [
                ("GET /health", "GET", f"{CP}/health"),
                ("POST /v1/register {}", "POST", f"{CP}/v1/register"),
                *NOT_ROUTED,
            ],
        )
        health_ok = res["GET /health"][0] == 200 and '"lease"' in res["GET /health"][1]
        register_routed = res["POST /v1/register {}"][0] == 422  # route exists, the empty body is rejected
        hidden = {k: v[0] for k, v in res.items() if k not in ("GET /health", "POST /v1/register {}")}
        check(
            "L",
            f"{container.removeprefix('qsp-')} (qsp_ingest): only the lease lifecycle is routed",
            health_ok and register_routed and all(code == 404 for code in hidden.values()),
            {"health": res["GET /health"][0], "register": res["POST /v1/register {}"][0], **hidden},
        )
    res = http_in(
        "qsp-strat-garch-breakout",
        [("GET /health", "GET", f"{CP}/health"), ("GET /v1/topology", "GET", f"{CP}/v1/topology")],
    )
    check(
        "L",
        "strategy (qsp_compute): the full API answers",
        res["GET /health"][0] == 200 and '"modules"' in res["GET /health"][1] and res["GET /v1/topology"][0] == 200,
        {k: v[0] for k, v in res.items()},
    )
    before = {k: v["heartbeats"] for k, v in topo_modules().items() if v["kind"] == "source"}
    time.sleep(11)
    after = topo_modules()
    live = {
        k: (after[k]["topology"]["observed_zone"], after[k]["heartbeats"] - n) for k, n in before.items() if k in after
    }
    check(
        "L",
        "ingest modules keep heartbeating through the lease listener (≥ 1 beat in 11 s, observed from qsp_ingest)",
        bool(live) and all(z == "qsp_ingest" and d >= 1 for z, d in live.values()),
        live,
    )
    EVIDENCE["lease_listener"] = {"ingest_heartbeats_11s": {k: d for k, (_, d) in live.items()}}


# ---------------------------------------------------------------------------------------------------
# A – egress allowlist (contract 1.2, SDK control)
# ---------------------------------------------------------------------------------------------------

SDK_PROBE = """
import json
from qsp_core.ingest import EgressDenied, HttpFetcher
from qsp_core.runtime import install_egress_policy, load_manifest
install_egress_policy(load_manifest())
f = HttpFetcher(retries=0, timeout=15)
res = {"allow": list(f.egress_allow or [])}
try:
    res["allowed"] = f.get("https://data-api.binance.vision/api/v3/ping").status_code
except Exception as e:
    res["allowed"] = type(e).__name__
try:
    f.get("https://example.com/")
    res["foreign"] = "reached"
except EgressDenied:
    res["foreign"] = "denied"
except Exception as e:
    res["foreign"] = type(e).__name__
print(json.dumps(res))
"""


def allowlist() -> None:
    print("\nA  egress allowlist (contract 1.2)")
    mods = topo_modules()
    on_egress = {k: m["topology"].get("egress") for k, m in mods.items() if "qsp_egress" in m["topology"]["networks"]}
    check(
        "A",
        "every module on qsp_egress declares egress.allow, shown as an SDK control",
        bool(on_egress) and all(e and e["allow"] and e["enforced_by"] == "sdk" for e in on_egress.values()),
        {k: (e or {}).get("allow") for k, e in on_egress.items()},
    )
    out = sh("docker", "exec", "qsp-binance", "python", "-c", SDK_PROBE, timeout=90).stdout
    res = json.loads(out.strip().splitlines()[-1])
    check(
        "A",
        "inside qsp-binance the SDK reaches an allowlisted host and refuses a foreign one",
        res.get("allowed") == 200 and res.get("foreign") == "denied",
        res,
    )
    EVIDENCE["egress_allowlists"] = {k: (e or {}).get("allow") for k, e in on_egress.items()}


# ---------------------------------------------------------------------------------------------------
# M – the map
# ---------------------------------------------------------------------------------------------------


def npx() -> str:
    exe = shutil.which("npx") or shutil.which("npx.cmd")
    if not exe:
        raise RuntimeError("npx not found (Node.js 22 is needed for the layout check)")
    return exe


def live_layout() -> None:
    topo = topology()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "topology.json"
        path.write_text(json.dumps(topo), encoding="utf-8")
        p = subprocess.run(
            [npx(), "vitest", "run", "src/map/live.test.ts"],
            cwd=WORKBENCH,
            env={**__import__("os").environ, "QSP_TOPOLOGY_JSON": str(path)},
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            timeout=300,
        )
        report_path = Path(f"{path}.report.json")
        report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    expected_straddle = {f"qsp-{c}" for c in ("data-hub", "control-plane", "gateway")} | {
        m["module_id"] for m in topo["modules"] if set(m["topology"]["networks"]) == {"qsp_ingest", "qsp_egress"}
    }
    ok = p.returncode == 0 and report.get("modules") == len(topo["modules"])
    check(
        "M",
        "live topology: ELK layout without a rule violation, deterministic, every module placed",
        ok,
        report if ok else (p.stdout + p.stderr)[-1500:],
    )
    check(
        "M",
        "boundary nodes are exactly the dual-homed ones (adjacent networks)",
        set(report.get("straddling", [])) == expected_straddle,
        {"straddling": report.get("straddling"), "expected": sorted(expected_straddle)},
    )
    EVIDENCE["live_layout"] = report


def browser_hot_plug() -> None:
    probe_js = ROOT / "scripts" / "map_probe.mjs"
    node = shutil.which("node")
    if not node:
        skip("M", "browser: hot-plugged module appears on the map ≤ 5 s", "node not found")
        return
    module, label = "yahoo", "Yahoo Finance"
    if module in v0.modules():
        qsp("module", "remove", module, check=False)
        wait(lambda: module not in v0.modules(), 30, 0.5)
    shot = ROOT / "docs" / "evidence" / "m2_5-map-live.png"
    proc = subprocess.Popen(
        [node, str(probe_js), f"{BASE}/#/map", label, "40", str(shot)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    assert proc.stdout is not None
    ready = json.loads(proc.stdout.readline() or "{}")
    if ready.get("event") != "ready":
        proc.kill()
        if "no Chrome" in str(ready.get("detail", "")):
            skip("M", "browser: hot-plugged module appears on the map ≤ 5 s", ready["detail"])
        else:
            check("M", "browser: the map renders against the live platform", False, ready)
        return
    check("M", "browser: the map renders against the live platform", True, ready.get("footer"))
    reg = plug((module,))
    appeared = json.loads(proc.stdout.readline() or "{}")
    proc.wait(timeout=60)
    registered_at = topo_modules().get(module, {}).get("registered_at")
    latency = None
    if appeared.get("event") == "appeared" and registered_at:
        t_reg = datetime.fromisoformat(registered_at.replace("Z", "+00:00")).timestamp() * 1000
        latency = round((appeared["t"] - t_reg) / 1000, 2)
    footer = appeared.get("footer", "")
    check(
        "M",
        "browser: a hot-plugged module appears on the map ≤ 5 s after registration, layout rules hold",
        latency is not None and latency <= 5.0 and "all layout rules hold" in footer,
        {"registration_s_after_compose_up": reg.get(module), "visible_s_after_registration": latency, "footer": footer},
    )
    EVIDENCE["map_hot_plug"] = {"module": module, "visible_s_after_registration": latency, "screenshot": shot.name}


# ---------------------------------------------------------------------------------------------------


def main() -> int:
    t0 = time.time()
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    keep = "--keep" in sys.argv
    try:
        HTTP.get("/healthz").raise_for_status()
    except httpx.HTTPError:
        print("platform not reachable – run `uv run qsp up` first")
        return 1
    toml_before = CFG.toml_path.read_text(encoding="utf-8")
    lock_before = CFG.lock_path.read_text(encoding="utf-8")
    selected = [a.upper() for a in args] or ["L", "A", "M"]
    try:
        print("plugging in the online sources …")
        reg = plug(ONLINE)
        check(
            "M",
            "five online sources hot-plugged (registration ≤ 10 s after compose up)",
            all(v == "already registered" or (isinstance(v, float) and v <= 10) for v in reg.values()),
            reg,
        )
        wait(
            lambda: all(topo_modules().get(m, {}).get("isolation", {}).get("status") == "green" for m in ONLINE),
            60,
            1.0,
        )
        for name in selected:
            try:
                if name == "L":
                    lease()
                elif name == "A":
                    allowlist()
                elif name == "M":
                    live_layout()
                    browser_hot_plug()
            except Exception as exc:
                check(name, f"{name} executed without errors", False, f"{exc.__class__.__name__}: {exc}")
    finally:
        if not keep:
            print("\nremoving the online sources …")
            for m in ONLINE:
                qsp("module", "remove", m, check=False)
        CFG.toml_path.write_text(toml_before, encoding="utf-8")
        CFG.lock_path.write_text(lock_before, encoding="utf-8")
    gate_status = {
        g: all(x["passed"] for x in RESULTS if x["gate"] == g) for g in dict.fromkeys(x["gate"] for x in RESULTS)
    }
    passed = all(x["passed"] for x in RESULTS)
    result = {
        "verified_at": datetime.now(UTC).isoformat(),
        "duration_s": round(time.time() - t0, 1),
        "passed": passed,
        "gates": gate_status,
        "skipped": [x["check"] for x in RESULTS if x.get("skipped")],
        "checks": RESULTS,
        "evidence": EVIDENCE,
        "environment": sh(
            "docker",
            "info",
            "--format",
            "{{.OperatingSystem}} | {{.KernelVersion}} | {{.NCPU}} CPU | server {{.ServerVersion}}",
        ).stdout.strip(),
    }
    if not args:
        path = ROOT / "docs" / "evidence" / "m2_5-verification.json"
        path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        print(f"\nevidence → {path.relative_to(ROOT)}")
    print("\n" + "  ".join(f"{g}: {'PASS' if ok else 'FAIL'}" for g, ok in gate_status.items()))
    print("ALL M2.5 CHECKS PASSED" if passed else "SOME M2.5 CHECKS FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
