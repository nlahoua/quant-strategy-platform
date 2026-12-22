"""M1 acceptance: platform hardening (H), live topology without a socket (G7), observability as a module (G8).

    uv run qsp up
    uv run python scripts/verify_m1.py            # all checks, writes docs/evidence/m1-verification.json
    uv run python scripts/verify_m1.py H G7       # a subset (no evidence file)

H   hardening        egress without inter-container traffic, token-required reads, no Docker socket, every
                     container hardened, static conformance, re-registration after a control-plane restart
G7  live topology    zones, containers, heartbeats and flows in /v1/topology; declared = observed zone; probes
                     green; hot-plug ≤ 5 s on the map and immediate removal on SIGTERM; shadow containers found
                     by `qsp doctor` (negative test with a rogue container)
G8  observability    `qsp module add grafana-observability` → Prometheus discovers every module ≤ 10 s via
                     HTTP-SD (ingest modules through the metrics proxy), dashboards provisioned and reachable
                     through the gateway, removal leaves the core untouched

Exit code 0 only if every check passes. The enabled state of the observability module is restored at the end.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_m0_demo as v0

ROOT, CFG, BASE, HTTP = v0.ROOT, v0.CFG, v0.BASE, v0.HTTP
check, sh, qsp, wait = v0.check, v0.sh, v0.qsp, v0.wait
RESULTS, EVIDENCE = v0.RESULTS, v0.EVIDENCE
OBS = "grafana-observability"
PROBE = f"strat-m1-probe-{__import__('secrets').token_hex(3)}"
CORE = ("qsp-gateway", "qsp-control-plane", "qsp-data-hub", "qsp-ui-workbench")


def topology() -> dict[str, Any]:
    return HTTP.get("/api/control/v1/topology").json()


def topo_modules() -> dict[str, dict[str, Any]]:
    return {m["module_id"]: m for m in topology()["modules"]}


def qsp_containers() -> list[str]:
    out = sh("docker", "ps", "--format", "{{.Names}}").stdout.split()
    return [n for n in out if n.startswith("qsp-") and not n.startswith("qsp-probe")]


def prom_targets() -> list[dict[str, Any]]:
    out = sh("docker", "exec", "qsp-obs-prometheus", "wget", "-qO-", "http://127.0.0.1:9090/api/v1/targets").stdout
    return json.loads(out)["data"]["activeTargets"]


def healthy(containers) -> dict[str, str]:
    return {
        c: sh("docker", "inspect", c, "--format", "{{.State.Health.Status}}", check=False).stdout.strip()
        for c in containers
    }


# ---------------------------------------------------------------------------------------------------
# H – hardening
# ---------------------------------------------------------------------------------------------------

ICC_CLIENT = """
import socket, sys, time
for _ in range(20):
    try:
        socket.create_connection((sys.argv[1], 8099), timeout=1).close(); print("reachable"); break
    except OSError:
        time.sleep(0.2)
else:
    print("blocked")
"""


def icc_reachable(network: str) -> bool:
    server = f"qsp-probe-icc-{network.replace('_', '-')}"
    sh("docker", "rm", "-f", server, check=False)
    sh(
        "docker",
        "run",
        "-d",
        "--rm",
        "--name",
        server,
        "--label",
        "io.qsp.probe=1",
        "--network",
        network,
        "qsp-base:local",
        "python",
        "-m",
        "http.server",
        "8099",
    )
    try:
        ip = sh(
            "docker", "inspect", server, "--format", f'{{{{(index .NetworkSettings.Networks "{network}").IPAddress}}}}'
        ).stdout.strip()
        out = sh(
            "docker",
            "run",
            "--rm",
            "--label",
            "io.qsp.probe=1",
            "--network",
            network,
            "qsp-base:local",
            "python",
            "-c",
            ICC_CLIENT,
            ip,
            timeout=60,
        ).stdout
        return "reachable" in out
    finally:
        sh("docker", "rm", "-f", server, check=False)


def h() -> None:
    print("\nH platform hardening")
    from qsp_cli.conformance import core_issues, module_issues

    issues = {m.module_id: module_issues(m.path, ROOT) for m in CFG.modules().values()}
    issues["core"] = core_issues(ROOT / "deploy" / "core" / "docker-compose.yml")
    check(
        "H",
        "static conformance: every module and the core (contract 1.1, invariants 1–12)",
        not any(issues.values()),
        {k: v for k, v in issues.items() if v} or f"{len(issues)} units clean",
    )

    opt = sh(
        "docker",
        "network",
        "inspect",
        "qsp_egress",
        "--format",
        '{{index .Options "com.docker.network.bridge.enable_icc"}}',
    ).stdout.strip()
    check("H", "qsp_egress created with enable_icc=false", opt == "false", opt)
    sh("docker", "network", "create", "qsp-probe-icc-ref", check=False)
    try:
        ref = icc_reachable("qsp-probe-icc-ref")
    finally:
        sh("docker", "network", "rm", "qsp-probe-icc-ref", check=False)
    egress = icc_reachable("qsp_egress")
    EVIDENCE["h_icc"] = {"reference_bridge": ref, "qsp_egress": egress}
    check(
        "H",
        "egress: container ↛ container (positive control on a normal bridge connects)",
        ref and not egress,
        EVIDENCE["h_icc"],
    )

    code = (
        "import urllib.request as u, json\n"
        "def s(url):\n"
        "  try: return u.urlopen(url, timeout=3).status\n"
        "  except Exception as e: return getattr(e, 'code', str(e))\n"
        "print(json.dumps({'direct': s('http://data-hub:8000/v1/state'),"
        " 'via_gateway': s('http://gateway:8080/api/data/v1/state')}))"
    )
    r = json.loads(sh("docker", "exec", "qsp-strat-trend-carry", "python", "-c", code).stdout.strip().splitlines()[-1])
    viewer = httpx.get(f"{BASE}/api/data/v1/compare/summary", timeout=30).status_code
    EVIDENCE["h_tokens"] = {"module_without_token": r, "browser_via_gateway": viewer}
    check(
        "H",
        "reads need a token: module without token → 401 (direct and via the gateway)",
        r == {"direct": 401, "via_gateway": 401},
        r,
    )
    check("H", "browser via the gateway gets the read-only viewer token → 200", viewer == 200, viewer)
    # self-contained: run one backtest now, so the audit cannot pass on history from an earlier session
    run = v0.pipeline(["strat-trend-carry"], False)
    audit = HTTP.get("/api/data/v1/audit/reads").json()
    check(
        "H",
        "reads are attributed per module (audit log, after a fresh backtest of strat-trend-carry)",
        run["status"] == "succeeded" and audit.get("strat-trend-carry", {}).get("reads", 0) > 0,
        {"pipeline": run["status"], **{k: v["reads"] for k, v in audit.items()}},
    )

    names = qsp_containers()
    raw = json.loads(sh("docker", "inspect", *names).stdout)
    bad: dict[str, list[str]] = {}
    sock = []
    for c in raw:
        n, hc = c["Name"].lstrip("/"), c["HostConfig"]
        if any("docker.sock" in (m.get("Source") or "") for m in c["Mounts"]):
            sock.append(n)
        problems = []
        if not hc.get("ReadonlyRootfs"):
            problems.append("rootfs writable")
        if "ALL" not in (hc.get("CapDrop") or []):
            problems.append("capabilities")
        if not any("no-new-privileges" in o for o in hc.get("SecurityOpt") or []):
            problems.append("no-new-privileges")
        if (c["Config"].get("User") or "0").split(":")[0] in ("", "0", "root"):
            problems.append("root user")
        if not hc.get("Memory") or not hc.get("PidsLimit") or not hc.get("NanoCpus"):
            problems.append("limits")
        if not c["Config"].get("Healthcheck"):
            problems.append("healthcheck")
        if problems:
            bad[n] = problems
    check("H", "no container mounts the Docker socket", not sock, sock or f"{len(raw)} containers inspected")
    check(
        "H",
        "every running container: read-only, cap_drop ALL, no-new-privileges, non-root, limits, healthcheck",
        not bad,
        bad or f"{len(raw)} containers",
    )

    before = set(topo_modules())
    t0 = time.perf_counter()
    sh("docker", "restart", "-t", "10", "qsp-control-plane")
    wait(lambda: httpx.get(f"{BASE}/api/control/health", timeout=2).status_code == 200, 60, 0.25)
    t_back = round(time.perf_counter() - t0, 2)
    t_rereg = wait(lambda: set(topo_modules()) >= before, 30, 0.25)
    EVIDENCE["h_control_plane_restart"] = {
        "api_back_s": t_back,
        "all_reregistered_after_s": t_rereg,
        "modules": sorted(before),
    }
    check(
        "H",
        "control-plane restart: every module re-registers (backoff + jitter) ≤ 15 s",
        t_rereg is not None and t_rereg <= 15,
        f"{t_rereg}s after the API was back ({t_back}s restart)",
    )


# ---------------------------------------------------------------------------------------------------
# G7 – live topology without a socket
# ---------------------------------------------------------------------------------------------------


def runtime_checks_settled() -> bool:
    mods = topo_modules().values()
    return all(m["isolation"]["status"] != "pending" and m["conformance"]["status"] != "pending" for m in mods)


def g7() -> None:
    print("\nG7 live topology (zero-socket)")
    wait(runtime_checks_settled, 30, 0.5)
    t = topology()
    zones = {z["id"] for z in t["zones"]}
    check(
        "G7",
        "zones egress / ingest / compute / edge / none",
        zones >= {"qsp_egress", "qsp_ingest", "qsp_compute", "qsp_edge", "none"},
        sorted(zones),
    )
    core = {c["component"]: c["status"] for c in t["core"]}
    check(
        "G7",
        "core containers present and healthy (HTTP checks, no socket)",
        set(core.values()) == {"healthy"} and len(core) == 4,
        core,
    )
    registered = {m["module_id"] for m in HTTP.get("/api/control/v1/modules").json()}
    mods = {m["module_id"]: m for m in t["modules"]}
    check(
        "G7",
        "every registered module is on the map with a live heartbeat",
        registered == set(mods) and all(m["ttl_remaining"] > 0 and m["heartbeats"] > 0 for m in mods.values()),
        {k: f"ttl {m['ttl_remaining']}s, {m['heartbeats']} hb" for k, m in mods.items()},
    )
    flows = {(f["from"], f["to"]) for f in t["flows"]}
    want = {
        ("simulator", "qsp-data-hub"),
        ("qsp-data-hub", "strat-garch-breakout"),
        ("strat-garch-breakout", "qsp-data-hub"),
    }
    check("G7", "capability flows source → data-hub → strategy → results", want <= flows, sorted(want - flows) or "ok")
    zone = {k: (m["topology"]["observed_zone"], m["topology"]["expected_zone"]) for k, m in mods.items()}
    check(
        "G7",
        "declared zone = observed zone (registration source IP)",
        all(m["topology"]["zone_ok"] for m in mods.values()),
        zone,
    )
    check(
        "G7",
        "runtime isolation probes green for every module",
        all(m["isolation"]["status"] == "green" for m in mods.values()),
        {k: m["isolation"]["status"] for k, m in mods.items()},
    )
    check(
        "G7",
        "contract endpoints answered after registration (conformance)",
        all(m["conformance"]["status"] == "passed" for m in mods.values()),
        {k: m["conformance"]["status"] for k, m in mods.items()},
    )

    # hot-plug on the map (and, if the observability module runs, as a Prometheus target)
    target = ROOT / "modules" / "strategies" / PROBE
    compose = f"modules/strategies/{PROBE}/docker-compose.yml"
    prometheus = OBS in mods
    shutil.rmtree(target, ignore_errors=True)
    try:
        qsp("module", "init", PROBE, "--kind", "strategy", "--label", "M1 Probe")
        sh("docker", "compose", "-f", compose, "build", "-q")
        sh("docker", "compose", "-f", compose, "up", "-d")
        t_map = wait(lambda: PROBE in topo_modules(), 15)
        check(
            "G7",
            "hot-plugged module appears on the map ≤ 5 s after container start",
            t_map is not None and t_map <= 5,
            f"{t_map}s",
        )
        if prometheus:
            t_prom = wait(lambda: any(x["labels"].get("module_id") == PROBE for x in prom_targets()), 20, 0.5)
            EVIDENCE["g8_hotplug_prometheus_s"] = t_prom
            check(
                "G8",
                "hot-plugged module becomes a Prometheus target ≤ 10 s (HTTP-SD)",
                t_prom is not None and t_prom <= 10,
                f"{t_prom}s after it appeared on the map",
            )
        t_green = wait(lambda: topo_modules().get(PROBE, {}).get("isolation", {}).get("status") == "green", 20, 0.25)
        check("G7", "its isolation probes report green", t_green is not None, f"{t_green}s")
        t0 = time.perf_counter()
        sh("docker", "compose", "-f", compose, "stop", "-t", "20")
        t_gone = wait(lambda: PROBE not in topo_modules(), 10)
        EVIDENCE["g7_hotplug"] = {
            "appear_s": t_map,
            "green_s": t_green,
            "gone_after_stop_s": t_gone,
            "stop_total_s": round(time.perf_counter() - t0, 2),
        }
        check("G7", "SIGTERM → disappears from the map at once", t_gone is not None and t_gone <= 2, f"{t_gone}s")
    finally:
        sh("docker", "compose", "-f", compose, "down", "--rmi", "local", check=False)
        shutil.rmtree(target, ignore_errors=True)

    # shadow containers: the map cannot see them, `qsp doctor` reconciles from the host
    qsp("doctor", check=False)
    clean = topology()
    check(
        "G7",
        "qsp doctor finds no shadow containers",
        clean["shadow"]["checked_at"] is not None and clean["summary"]["shadow_containers"] == 0,
        clean["shadow"]["containers"] or "none",
    )
    rogue = "qsp-rogue-m1"
    sh("docker", "rm", "-f", rogue, check=False)
    sh("docker", "run", "-d", "--rm", "--name", rogue, "--network", "qsp_compute", "qsp-base:local", "sleep", "300")
    try:
        qsp("doctor", check=False)
        found = [c["name"] for c in topology()["shadow"]["containers"]]
        check("G7", "negative test: a rogue container on qsp_compute is reported as shadow", rogue in found, found)
    finally:
        sh("docker", "rm", "-f", rogue, check=False)
        qsp("doctor", check=False)
    html = httpx.get(f"{BASE}/", timeout=5).text
    asset = html.split('src="/')[1].split('"')[0]
    bundle = httpx.get(f"{BASE}/{asset}", timeout=10).text
    check(
        "G7",
        "workbench ships the 'Architecture & Network Map' view",
        ("Network Map" in bundle or "Architecture" in bundle) and "/api/control/v1/topology" in bundle,
    )


# ---------------------------------------------------------------------------------------------------
# G8 – observability as a module
# ---------------------------------------------------------------------------------------------------


def g8_add() -> None:
    print("\nG8 observability module (add)")
    mods = c_mods = topo_modules()
    if OBS in c_mods:
        qsp("module", "remove", OBS)
        wait(lambda: OBS not in topo_modules(), 15)
    t0 = time.perf_counter()
    r = qsp("module", "add", OBS, check=False)
    t_add = round(time.perf_counter() - t0, 1)
    check(
        "G8",
        f"qsp module add {OBS}",
        r.returncode == 0 and OBS in topo_modules(),
        f"{t_add}s incl. build; {r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-200:]}",
    )
    mods = topo_modules()
    expected = set(mods) | {"control-plane", "data-hub"}

    def discovered() -> bool:
        ts = prom_targets()
        return expected <= {x["labels"].get("module_id") for x in ts}

    t_sd = wait(discovered, 30, 0.5)
    check(
        "G8",
        "Prometheus discovers every module and the core via HTTP-SD ≤ 10 s",
        t_sd is not None and t_sd <= 10,
        f"{t_sd}s after registration",
    )
    t_up = wait(lambda: all(x["health"] == "up" for x in prom_targets()), 40, 1.0)
    targets = {x["labels"].get("module_id"): (x["health"], x["scrapeUrl"]) for x in prom_targets()}
    EVIDENCE["g8_targets"] = targets
    check("G8", "all targets scraped successfully (health up)", t_up is not None, targets)
    sim = targets.get("simulator", ("", ""))
    check(
        "G8",
        "ingest-zone module scraped through the control-plane metrics proxy",
        sim[0] == "up" and "/v1/metrics/proxy/simulator" in sim[1],
        sim,
    )
    import yaml

    live_cfg = yaml.safe_load(
        sh("docker", "exec", "qsp-obs-prometheus", "cat", "/etc/prometheus/prometheus.yml").stdout
    )
    discovery = sorted({k for job in live_cfg["scrape_configs"] for k in job if k.endswith("_configs")})
    check(
        "G8",
        "Prometheus config (running container): http_sd_configs only – no static targets, no docker_sd",
        discovery == ["http_sd_configs"],
        discovery,
    )

    g = f"{BASE}/api/modules/{OBS}"
    health = httpx.get(f"{g}/api/health", timeout=10)
    check(
        "G8",
        "Grafana reachable through the gateway module route",
        health.status_code == 200 and health.json().get("database") == "ok",
        health.status_code,
    )
    uids = {d["uid"] for d in httpx.get(f"{g}/api/search", params={"type": "dash-db"}, timeout=10).json()}
    want = {"qsp-platform", "qsp-runs", "qsp-data-hub", "qsp-network"}
    check("G8", "dashboards provisioned without a manual step", want <= uids, sorted(uids))
    q = httpx.get(
        f"{g}/api/datasources/proxy/uid/prometheus/api/v1/query",
        params={"query": "sum(qsp_registry_modules)"},
        timeout=10,
    )
    value = q.json()["data"]["result"][0]["value"][1] if q.status_code == 200 and q.json()["data"]["result"] else None
    check(
        "G8",
        "dashboard datasource answers (registry metric through Grafana → Prometheus)",
        value is not None and float(value) == len(mods),
        f"sum(qsp_registry_modules) = {value}, registry {len(mods)}",
    )


def g8_remove(keep: bool) -> None:
    print("\nG8 observability module (remove)")
    others = set(topo_modules()) - {OBS}
    t0 = time.perf_counter()
    qsp("module", "remove", OBS)
    t_gone = wait(lambda: OBS not in topo_modules(), 10)
    check(
        "G8",
        f"qsp module remove {OBS} → gone from the registry",
        t_gone is not None,
        f"{round(time.perf_counter() - t0, 1)}s total",
    )
    r = httpx.get(f"{BASE}/api/modules/{OBS}/api/health", timeout=5)
    check(
        "G8",
        "gateway answers 'module not installed' afterwards",
        r.status_code == 404 and "module_not_installed" in r.text,
        r.status_code,
    )
    left = sh("docker", "ps", "-q", "--filter", f"label=io.qsp.module_id={OBS}").stdout.split()
    core = healthy(CORE)
    check(
        "G8",
        "core untouched: all core containers healthy, no observability container left",
        set(core.values()) == {"healthy"} and not left,
        core,
    )
    check("G8", "other modules stay registered", others <= set(topo_modules()), sorted(others))
    if keep:
        qsp("module", "add", OBS)


def main() -> int:
    t0 = time.time()
    try:
        HTTP.get("/healthz").raise_for_status()
    except httpx.HTTPError:
        print("platform not reachable – run `uv run qsp up` first")
        return 1
    obs_enabled = OBS in CFG.enabled()
    selected = [a.upper() for a in sys.argv[1:]] or ["H", "G8", "G7"]
    steps = {"H": [h], "G8": [g8_add], "G7": [g7]}
    for name in selected:
        for fn in steps[name]:
            try:
                fn()
            except Exception as exc:
                check(name, f"{fn.__name__} executed without errors", False, f"{exc.__class__.__name__}: {exc}")
    if "G8" in selected:
        try:
            g8_remove(keep=obs_enabled or not sys.argv[1:])
        except Exception as exc:
            check("G8", "g8_remove executed without errors", False, f"{exc.__class__.__name__}: {exc}")
    gate_status = {
        g: all(r["passed"] for r in RESULTS if r["gate"] == g) for g in dict.fromkeys(r["gate"] for r in RESULTS)
    }
    passed = all(r["passed"] for r in RESULTS)
    out = {
        "verified_at": datetime.now(UTC).isoformat(),
        "duration_s": round(time.time() - t0, 1),
        "passed": passed,
        "gates": gate_status,
        "checks": RESULTS,
        "evidence": EVIDENCE,
        "environment": sh(
            "docker",
            "info",
            "--format",
            "{{.OperatingSystem}} | {{.KernelVersion}} | {{.NCPU}} CPU | server {{.ServerVersion}}",
        ).stdout.strip(),
    }
    if not sys.argv[1:]:
        path = ROOT / "docs" / "evidence" / "m1-verification.json"
        path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
        print(f"\nevidence → {path.relative_to(ROOT)}")
    print("\n" + "  ".join(f"{g}: {'PASS' if ok else 'FAIL'}" for g, ok in gate_status.items()))
    print("ALL M1 CHECKS PASSED" if passed else "SOME M1 CHECKS FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
