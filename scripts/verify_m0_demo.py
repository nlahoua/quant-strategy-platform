"""M0 acceptance: verify Go/No-Go criteria G1–G5 against the running platform and write evidence.

    uv run qsp up
    uv run python scripts/verify_m0_demo.py            # all gates, writes docs/evidence/m0-verification.json

G1  network isolation          strategies reach neither sources, the ingest listener nor the internet
G2  hot-plug                   a freshly scaffolded module registers in seconds; SIGTERM / SIGKILL remove it
G3  causality & bitemporality  as_of sees the original value, later the revision, never the future
G4  provenance guard           mixing data modes is refused unless explicitly allowed
G5  statistics self-test       DSR false-positive rate in band, strong planted signal detected

Exit code 0 only if every gate passes. The demo state (data mode, enabled modules) is restored at the end.
"""

from __future__ import annotations

import json
import secrets
import shutil
import statistics
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

for _s in (sys.stdout, sys.stderr):  # Windows consoles default to cp1252
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "qsp_cli" / "src"))
from qsp_cli.config import Config  # noqa: E402

CFG = Config(ROOT)
BASE = f"http://127.0.0.1:{CFG.web_port}"
HTTP = httpx.Client(base_url=BASE, timeout=120, headers={"Authorization": f"Bearer {CFG.admin_token()}"})
# unique per run: the scheduler is idempotent (no re-run for a module that already has results on the active
# snapshot), so a fixed id would let a stale result from an earlier verification satisfy the auto-run check
PROBE = f"strat-g2-probe-{secrets.token_hex(3)}"
RESULTS: list[dict[str, Any]] = []
EVIDENCE: dict[str, Any] = {}


def sh(*cmd: str, check: bool = True, timeout: float = 600) -> subprocess.CompletedProcess[str]:
    env = {**__import__("os").environ, **CFG.compose_env()}
    p = subprocess.run(
        cmd, cwd=ROOT, env=env, text=True, encoding="utf-8", errors="replace", capture_output=True, timeout=timeout
    )
    if check and p.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed: {p.stderr.strip()[-800:]}")
    return p


def qsp(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return sh(sys.executable, "-m", "qsp_cli", *args, check=check)


def check(gate: str, name: str, passed: bool, detail: Any = "") -> bool:
    RESULTS.append({"gate": gate, "check": name, "passed": bool(passed), "detail": detail})
    mark = "\033[32mPASS\033[0m" if passed else "\033[31mFAIL\033[0m"
    print(f"  {mark}  {gate}  {name}" + (f"  – {detail}" if detail not in ("", None) else ""))
    return bool(passed)


def modules() -> set[str]:
    return {m["module_id"] for m in HTTP.get("/api/control/v1/modules").json()}


def sd_targets() -> set[str]:
    return {t["labels"]["module_id"] for t in HTTP.get("/api/control/v1/prometheus/targets").json()}


def wait(pred, timeout: float, step: float = 0.1) -> float | None:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        if pred():
            return round(time.perf_counter() - t0, 2)
        time.sleep(step)
    return None


def pipeline(modules_: list[str] | None, refresh: bool) -> dict[str, Any]:
    pid = HTTP.post("/api/control/v1/pipeline/run", json={"modules": modules_, "refresh": refresh}).json()[
        "pipeline_id"
    ]
    while True:
        p = HTTP.get(f"/api/control/v1/pipeline/{pid}").json()
        if p["status"] != "running":
            return p
        time.sleep(0.5)


# ---------------------------------------------------------------------------------------------------
# G1 – network isolation
# ---------------------------------------------------------------------------------------------------

PROBE_CODE = """
import json, socket
def tcp(h, p):
    try:
        socket.create_connection((h, p), timeout=2).close(); return True
    except Exception:
        return False
def dns(h):
    try:
        socket.gethostbyname(h); return True
    except Exception:
        return False
targets = json.loads(__import__('sys').argv[1])
print(json.dumps({k: (dns(v[0]) if v[1] == 0 else tcp(v[0], v[1])) for k, v in targets.items()}))
"""


def probe(container: str, targets: dict[str, tuple[str, int]]) -> dict[str, bool]:
    out = sh("docker", "exec", container, "python", "-c", PROBE_CODE, json.dumps(targets), timeout=60).stdout
    return json.loads(out.strip().splitlines()[-1])


def g1() -> None:
    print("\nG1 network isolation")
    nets = {}
    for n in ("qsp_edge", "qsp_compute", "qsp_ingest", "qsp_egress"):
        p = sh("docker", "network", "inspect", n, "--format", "{{.Internal}}", check=False)
        nets[n] = p.stdout.strip() if p.returncode == 0 else None
    check("G1", "external networks exist", all(v is not None for v in nets.values()), nets)
    check(
        "G1",
        "qsp_compute and qsp_ingest are internal (no route out)",
        nets["qsp_compute"] == "true" and nets["qsp_ingest"] == "true",
    )

    ingest_ip = f"{CFG.subnets()['ingest']}.10"
    s = probe(
        "qsp-strat-garch-breakout",
        {
            "data-hub compute API": ("data-hub", 8000),
            "simulator (DNS)": ("simulator", 0),
            "simulator (TCP)": ("simulator", 8080),
            "ingest listener by IP": (ingest_ip, 8001),
            "ingest port via data-hub name": ("data-hub", 8001),
            "internet 1.1.1.1:443": ("1.1.1.1", 443),
            "public DNS example.com": ("example.com", 0),
        },
    )
    EVIDENCE["g1_strategy_probe"] = s
    check("G1", "strategy → data-hub:8000 reachable (positive control)", s["data-hub compute API"])
    for k in (
        "simulator (DNS)",
        "simulator (TCP)",
        "ingest listener by IP",
        "ingest port via data-hub name",
        "internet 1.1.1.1:443",
        "public DNS example.com",
    ):
        check("G1", f"strategy ↛ {k}", not s[k])

    m = probe(
        "qsp-simulator",
        {
            "data-hub ingest": ("data-hub", 8001),
            "internet 1.1.1.1:443": ("1.1.1.1", 443),
            "strategy": ("strat-garch-breakout", 8080),
            "compute API": ("data-hub", 8000),
        },
    )
    EVIDENCE["g1_simulator_probe"] = m
    check("G1", "simulator → data-hub ingest listener reachable (positive control)", m["data-hub ingest"])
    check("G1", "simulator ↛ internet", not m["internet 1.1.1.1:443"])
    check("G1", "simulator ↛ strategies", not m["strategy"])
    check("G1", "simulator ↛ data-hub compute listener", not m["compute API"])

    ids = sh("docker", "ps", "-q", "--filter", "name=qsp-").stdout.split()
    inspect = json.loads(sh("docker", "inspect", *ids).stdout)
    published = sorted({c["Name"].lstrip("/") for c in inspect if any(c["HostConfig"].get("PortBindings") or {})})
    check("G1", "only the gateway publishes a host port", published == ["qsp-gateway"], published)
    sock = [c["Name"] for c in inspect if any("docker.sock" in (mnt.get("Source") or "") for mnt in c["Mounts"])]
    check("G1", "no container mounts the Docker socket", not sock, sock or "0 mounts")
    weak = [
        c["Name"].lstrip("/")
        for c in inspect
        if not (
            c["HostConfig"]["ReadonlyRootfs"]
            and "ALL" in (c["HostConfig"].get("CapDrop") or [])
            and c["HostConfig"]["Memory"] > 0
            and c["Config"].get("User") not in ("", "0", "root")
        )
    ]
    check(
        "G1", "every container: read-only rootfs, cap_drop ALL, memory limit, non-root", not weak, weak or len(inspect)
    )
    nets_by = {c["Name"].lstrip("/"): sorted(c["NetworkSettings"]["Networks"]) for c in inspect}
    EVIDENCE["g1_networks"] = nets_by
    check(
        "G1",
        "strategies only on qsp_compute, sources only on qsp_ingest",
        nets_by.get("qsp-strat-garch-breakout") == ["qsp_compute"]
        and nets_by.get("qsp-strat-trend-carry") == ["qsp_compute"]
        and nets_by.get("qsp-simulator") == ["qsp_ingest"],
        nets_by,
    )


# ---------------------------------------------------------------------------------------------------
# G2 – hot-plug with a freshly scaffolded module
# ---------------------------------------------------------------------------------------------------


def g2() -> None:
    print("\nG2 hot-plug (scaffold → add → SIGTERM → add → SIGKILL)")
    target = ROOT / "modules" / "strategies" / PROBE
    compose = f"modules/strategies/{PROBE}/docker-compose.yml"
    shutil.rmtree(target, ignore_errors=True)
    try:
        qsp("module", "init", PROBE, "--kind", "strategy", "--label", "G2 Probe")
        check("G2", "qsp module init scaffolds a complete module", (target / "module.manifest.json").exists())
        sh("docker", "compose", "-f", compose, "build", "-q")

        t0 = time.perf_counter()
        sh("docker", "compose", "-f", compose, "up", "-d")
        t_up = time.perf_counter() - t0
        t_reg = wait(lambda: PROBE in modules(), 15)
        t_sd = wait(lambda: PROBE in sd_targets(), 15)
        reg_total = round(t_up + (t_reg or 99), 2)
        EVIDENCE["g2_register_seconds"] = {
            "compose_up": round(t_up, 2),
            "after_up_registry": t_reg,
            "after_up_prometheus_sd": t_sd,
            "total": reg_total,
        }
        check(
            "G2",
            "appears in /v1/modules ≤ 5 s after container start",
            t_reg is not None and t_reg <= 5,
            f"{t_reg}s after start ({reg_total}s incl. compose up)",
        )
        check("G2", "appears in /v1/prometheus/targets", t_sd is not None, f"{t_sd}s")
        r = httpx.get(f"{BASE}/api/modules/{PROBE}/health", timeout=5)
        check("G2", "gateway routes /api/modules/<id>/ while registered", r.status_code == 200, r.status_code)
        t_run = wait(lambda: bool(HTTP.get("/api/data/v1/runs", params={"module_id": PROBE}).json()), 90, 0.5)
        check(
            "G2",
            "scheduler backtests the new module automatically (event-driven)",
            t_run is not None,
            f"results {t_run}s after registration",
        )

        t0 = time.perf_counter()
        sh("docker", "compose", "-f", compose, "stop", "-t", "20")
        t_term = wait(lambda: PROBE not in modules(), 25)
        EVIDENCE["g2_sigterm_removed_seconds"] = round(time.perf_counter() - t0, 2)
        check(
            "G2",
            "SIGTERM → drained and unregistered at once",
            t_term is not None and t_term <= 3,
            f"gone {t_term}s after docker stop returned ({EVIDENCE['g2_sigterm_removed_seconds']}s total)",
        )
        r = httpx.get(f"{BASE}/api/modules/{PROBE}/health", timeout=5)
        check("G2", "gateway answers 'module not installed' after removal", r.status_code == 404, r.status_code)

        sh("docker", "compose", "-f", compose, "up", "-d")
        wait(lambda: PROBE in modules(), 15)
        t0 = time.perf_counter()
        sh("docker", "kill", f"qsp-{PROBE}")
        t_kill = wait(lambda: PROBE not in modules(), 30, 0.25)
        EVIDENCE["g2_sigkill_expired_seconds"] = t_kill
        check(
            "G2",
            "SIGKILL → lease expires and module disappears ≤ 20 s",
            t_kill is not None and t_kill <= 20,
            f"{t_kill}s (TTL 15 s + reaper)",
        )
        check("G2", "…and leaves Prometheus targets", PROBE not in sd_targets())
        healthy = {
            c: sh("docker", "inspect", c, "--format", "{{.State.Health.Status}}").stdout.strip()
            for c in ("qsp-strat-garch-breakout", "qsp-strat-trend-carry", "qsp-simulator", "qsp-data-hub")
        }
        check("G2", "blast radius: all other containers stay healthy", set(healthy.values()) == {"healthy"}, healthy)
    finally:
        sh("docker", "compose", "-f", compose, "down", "--rmi", "local", check=False)
        shutil.rmtree(target, ignore_errors=True)


# ---------------------------------------------------------------------------------------------------
# G3 – causality and bitemporality
# ---------------------------------------------------------------------------------------------------


def point(symbol: str, event_time: str, as_of: str) -> list[dict[str, Any]]:
    return HTTP.get(
        "/api/data/v1/datasets/crypto.spot.ohlcv",
        params={"symbols": symbol, "start": event_time, "end": event_time, "as_of": as_of, "format": "json"},
    ).json()["data"]


def g3() -> None:
    print("\nG3 causality & bitemporality")
    import pandas as pd

    r = HTTP.get("/api/data/v1/datasets/crypto.spot.ohlcv", params={"symbols": "SIMBTC"})
    check("G3", "read without as_of → 400", r.status_code == 400, r.json().get("detail"))
    revs = HTTP.get(
        "/api/data/v1/datasets/crypto.spot.ohlcv/revisions", params={"as_of": "2026-12-01T00:00:00Z"}
    ).json()["revised"]
    check("G3", "snapshot contains a revised record", len(revs) >= 1, f"{len(revs)} revised key(s)")
    rev = revs[0]
    et = pd.Timestamp(rev["event_time"])
    k0, k1 = (pd.Timestamp(v["knowledge_time"]) for v in rev["versions"][:2])
    t1, t2 = (k0 + pd.Timedelta(hours=1)).isoformat(), (k1 + pd.Timedelta(hours=1)).isoformat()
    before = point(rev["symbol"], rev["event_time"], (et - pd.Timedelta(minutes=5)).isoformat())
    v1 = point(rev["symbol"], rev["event_time"], t1)
    v2 = point(rev["symbol"], rev["event_time"], t2)
    EVIDENCE["g3_revision"] = {
        "symbol": rev["symbol"],
        "event_time": rev["event_time"],
        "as_of_T1": t1,
        "value_T1": v1[0]["close"] if v1 else None,
        "as_of_T2": t2,
        "value_T2": v2[0]["close"] if v2 else None,
    }
    check("G3", "as_of before the event: not visible", before == [])
    check(
        "G3",
        "as_of = T1 (after first print): original value",
        bool(v1) and v1[0]["close"] == rev["versions"][0]["close"],
        f"{v1[0]['close']:.2f}" if v1 else None,
    )
    check(
        "G3",
        "as_of = T2 (after correction): revised value",
        bool(v2) and v2[0]["close"] == rev["versions"][1]["close"],
        f"{v2[0]['close']:.2f}" if v2 else None,
    )
    from qsp_core.arrowio import ipc_to_table

    cutoff = "2025-06-01T00:00:00+00:00"
    resp = HTTP.get("/api/data/v1/datasets/crypto.spot.ohlcv", params={"as_of": cutoff, "revisions": "all"})
    df = ipc_to_table(resp.content)[0].to_pandas()
    ok = df["event_time"].max() <= pd.Timestamp(cutoff) and df["knowledge_time"].max() <= pd.Timestamp(cutoff)
    check(
        "G3",
        "no event_time or knowledge_time beyond as_of in a full read",
        ok,
        f"{len(df):,} rows, max event {df['event_time'].max()}",
    )


# ---------------------------------------------------------------------------------------------------
# G4 – provenance guard (+ replay determinism)
# ---------------------------------------------------------------------------------------------------


def g4() -> None:
    print("\nG4 provenance guard & replay determinism")
    st = HTTP.get("/api/data/v1/state").json()
    sim_snapshot = st["active_snapshots"]["simulated"]
    # the scenario must not depend on what earlier runs left in the store (e.g. replays from verify_m2):
    # trend-carry gets a fresh simulated run, garch a replay below -> the latest results mix [simulated] and [replay]
    pipeline(["strat-trend-carry"], refresh=False)
    qsp("snapshot", "freeze")
    lock = CFG.lock()["snapshot"]
    check("G4", "snapshot frozen and pinned in qsp.lock", lock["hash"] == sim_snapshot, lock["hash"][:12])
    qsp("mode", "replay")
    try:
        _g4_replay(sim_snapshot)
    finally:
        qsp("mode", "simulated")  # restore the demo state


def _g4_replay(sim_snapshot: str) -> None:
    p = pipeline(["strat-garch-breakout"], refresh=False)
    check(
        "G4",
        "replay backtest on the frozen snapshot",
        p["status"] == "succeeded",
        p.get("error") or p["snapshot_hash"][:12],
    )

    runs = HTTP.get("/api/data/v1/runs", params={"module_id": "strat-garch-breakout", "snapshot": sim_snapshot}).json()
    by_mode = {}
    for r in runs:
        by_mode[r["data_mode"]] = r  # latest per mode
    same = by_mode.get("simulated", {}).get("returns_hash") == by_mode.get("replay", {}).get("returns_hash")
    check(
        "G4",
        "replay reproduces the simulated run bit-for-bit (returns hash)",
        same,
        (by_mode.get("replay", {}).get("returns_hash") or "")[:16],
    )

    r = HTTP.get("/api/data/v1/compare/summary", params={"data_mode": "any"})
    check(
        "G4",
        "mixing [replay] with [simulated] → 409",
        r.status_code == 409,
        r.json().get("modes") if r.status_code == 409 else r.status_code,
    )
    r = HTTP.get("/api/data/v1/compare/summary", params={"data_mode": "any", "allow_mixed_modes": True})
    check("G4", "allowed explicitly → 200 and flagged mixed", r.status_code == 200 and r.json()["mixed_data_modes"])
    cli = qsp("compare", "--data-mode", "any", check=False)
    check("G4", "CLI refuses with exit code 3", cli.returncode == 3, f"exit {cli.returncode}")


# ---------------------------------------------------------------------------------------------------
# G5 – statistics self-test
# ---------------------------------------------------------------------------------------------------


def g5() -> None:
    print("\nG5 statistics self-test (n = 400 per experiment)")
    res = HTTP.post("/api/data/v1/stats/calibrate", json={"n": 400}).json()
    EVIDENCE["g5_calibration"] = res
    lo, hi = res["band"]
    check(
        "G5",
        "DSR/PSR false-positive rate on pure noise within ±2σ of 5 %",
        lo <= res["null_green_rate"] <= hi,
        f"{res['null_green_rate']:.1%} (band {lo:.1%}–{hi:.1%})",
    )
    check(
        "G5",
        "best-of-20 selection bias removed by the Deflated Sharpe",
        res["best_of_green_dsr"] <= 0.05 < res["best_of_green_uncorrected"],
        f"{res['best_of_green_uncorrected']:.0%} → {res['best_of_green_dsr']:.1%}",
    )
    check("G5", "strong planted signal detected", res["power"] >= 0.95, f"power {res['power']:.0%} at Sharpe 3")


# ---------------------------------------------------------------------------------------------------
# measurements
# ---------------------------------------------------------------------------------------------------


def measure() -> None:
    print("\nMeasurements")
    lat = []
    for i in range(30):
        cost = i % 26
        t0 = time.perf_counter()
        HTTP.get("/api/data/v1/compare/summary", params={"cost_bps": cost})
        HTTP.get("/api/data/v1/charts/timeseries", params={"cost_bps": cost, "max_points": 1200})
        lat.append((time.perf_counter() - t0) * 1000)
    lat.sort()
    EVIDENCE["compare_roundtrip_ms"] = {
        "p50": round(statistics.median(lat), 1),
        "p95": round(lat[int(0.95 * len(lat)) - 1], 1),
        "n": len(lat),
        "what": "summary + 1200-point curves, cost slider sweep",
    }
    check(
        "perf",
        "slider round trip (summary + curves) p95 < 200 ms",
        EVIDENCE["compare_roundtrip_ms"]["p95"] < 200,
        EVIDENCE["compare_roundtrip_ms"],
    )
    stats = sh("docker", "stats", "--no-stream", "--format", "{{.Name}};{{.MemUsage}}").stdout.splitlines()
    mem = {}
    for line in stats:
        name, usage = line.split(";")
        if name.startswith("qsp-"):
            mem[name] = usage.split("/")[0].strip()
    EVIDENCE["memory_idle"] = mem
    print(f"  memory: {mem}")


def main() -> int:
    t0 = time.time()
    try:
        HTTP.get("/healthz").raise_for_status()
    except httpx.HTTPError:
        print("platform not reachable – run `uv run qsp up` first")
        return 1
    gates = {"G1": g1, "G2": g2, "G3": g3, "G4": g4, "G5": g5}
    selected = [a.upper() for a in sys.argv[1:]] or list(gates)
    for g in selected:
        try:
            gates[g]()
        except Exception as exc:  # a crashed gate is a failed gate
            check(g, "gate executed without errors", False, f"{exc.__class__.__name__}: {exc}")
    if not sys.argv[1:]:
        measure()
    passed = all(r["passed"] for r in RESULTS)
    gate_status = {g: all(r["passed"] for r in RESULTS if r["gate"] == g) for g in selected}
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
        path = ROOT / "docs" / "evidence" / "m0-verification.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
        print(f"\nevidence → {path.relative_to(ROOT)}")
    print("\n" + "  ".join(f"{g}: {'PASS' if ok else 'FAIL'}" for g, ok in gate_status.items()))
    print("ALL GATES PASSED" if passed else "SOME GATES FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
