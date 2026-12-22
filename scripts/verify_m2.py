"""M2 acceptance: online data – real public sources next to the simulator, with the same guarantees.

    uv run qsp up
    uv run python scripts/verify_m2.py              # all checks, writes docs/evidence/m2-verification.json
    uv run python scripts/verify_m2.py C E          # a subset (no evidence file)
    uv run python scripts/verify_m2.py --keep       # leave the online sources running afterwards

C   data contract   every capability of the catalogue has a schema, a key, time semantics and value rules; the M0
                    schemas are unchanged (fingerprints in qsp.lock); the online modules conform to the contract
S   online sources  binance, yahoo, kenneth-french, fred and wikipedia hot-plug, register from qsp_ingest with green
                    probes and refresh in mode online; every capability arrives; a second refresh is incremental and
                    produces no spurious revisions
Q   quarantine      faulty rows are quarantined with reasons, visible through the API and `qsp quarantine`, counted
                    by the snapshot manifest and never part of a snapshot
HY  hybrid          routing crypto -> binance, everything else -> simulator: provenance per capability in the snapshot
                    (and in its Merkle root), both strategies run, the cross-mode guard refuses mixing without flag
R   replay          freezing the hybrid snapshot writes qsp.lock + a bundle; the bundle imports into an empty store
                    bit-identically; replay reproduces the hybrid backtests bit-for-bit
E   egress          an online source reaches the internet and the ingest listener, but not the compute listener, the
                    gateway, a strategy or another egress member; strategies and the simulator have no internet

qsp.toml and qsp.lock are restored at the end, the data mode returns to simulated and the online sources are
removed again (unless --keep). Wikimedia requires contact information in the User-Agent: without QSP_HTTP_CONTACT
in .env the live wikipedia checks are reported as skipped (its fixture tests still run in the unit suite).
"""

from __future__ import annotations

import json
import re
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
check, sh, qsp, wait, pipeline = v0.check, v0.sh, v0.qsp, v0.wait, v0.pipeline
RESULTS, EVIDENCE = v0.RESULTS, v0.EVIDENCE
sys.path.insert(0, str(ROOT / "services" / "data-hub"))

ONLINE = ("binance", "yahoo", "kenneth-french", "fred", "wikipedia")
STRATEGIES = ("strat-garch-breakout", "strat-trend-carry")
HAS_CONTACT = bool(CFG.compose_env().get("QSP_HTTP_CONTACT"))


def skip(gate: str, name: str, reason: str) -> None:
    RESULTS.append({"gate": gate, "check": name, "passed": True, "skipped": True, "detail": reason})
    print(f"  \033[33mSKIP\033[0m  {gate}  {name}  – {reason}")


def state() -> dict[str, Any]:
    return HTTP.get("/api/data/v1/state").json()


def snapshot(digest: str) -> dict[str, Any]:
    return HTTP.get(f"/api/data/v1/snapshots/{digest}").json()


def topo_modules() -> dict[str, dict[str, Any]]:
    return {m["module_id"]: m for m in HTTP.get("/api/control/v1/topology").json()["modules"]}


def kpis(data_mode: str) -> dict[str, dict[str, Any]]:
    s = HTTP.get("/api/data/v1/compare/summary", params={"data_mode": data_mode}).json()
    keys = ("sharpe", "cagr", "max_drawdown", "psr", "dsr", "verdict", "n_trials")
    return {k["module_id"]: {x: k.get(x) for x in keys} for k in s["strategies"]}


def refresh_results(p: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {s["module_id"]: s for s in p["steps"] if s["step"] in ("refresh", "refresh_failed")}


# ---------------------------------------------------------------------------------------------------
# C – data contract
# ---------------------------------------------------------------------------------------------------


def c() -> None:
    print("\nC  data contract v1")
    from qsp_cli.conformance import module_issues
    from qsp_core.contract import CAPABILITY_SPECS, DATA_CONTRACT_VERSION, schema_fingerprint
    from qsp_core.quality import RULES

    catalogue = {
        "crypto.spot.ohlcv",
        "crypto.perp.funding",
        "macro.us.rates",
        "equities.us.ohlcv",
        "equities.us.universe",
        "equities.us.factors",
        "alt.attention.pageviews",
    }
    complete = {
        cap: bool(
            {*spec.key, "event_time", "knowledge_time"} <= set(spec.schema.names)
            and spec.description
            and spec.event_time
            and spec.knowledge_time
            and cap in RULES
        )
        for cap, spec in CAPABILITY_SPECS.items()
    }
    check(
        "C",
        f"all {len(catalogue)} catalogue capabilities specified (schema, key, time semantics, rules)",
        catalogue <= set(complete) and all(complete.values()),
        f"data contract {DATA_CONTRACT_VERSION}",
    )
    pinned = CFG.lock().get("contract", {}).get("data_contract", {})
    m0 = ("crypto.spot.ohlcv", "crypto.perp.funding", "macro.us.rates")
    same = {cap: pinned.get(cap) == schema_fingerprint(cap) for cap in m0}
    check("C", "M0 schemas unchanged (fingerprints pinned in qsp.lock)", all(same.values()), same)
    issues = {m: module_issues(ROOT / "modules" / "sources" / m, ROOT) for m in ONLINE}
    check("C", "online modules conform (manifest, compose, zero-trust invariants)", not any(issues.values()), issues)
    EVIDENCE["data_contract"] = {
        "version": DATA_CONTRACT_VERSION,
        "capabilities": {
            cap: {
                "key": [*spec.key, "event_time"],
                "event_time": spec.event_time,
                "knowledge_time": spec.knowledge_time,
            }
            for cap, spec in CAPABILITY_SPECS.items()
        },
    }


# ---------------------------------------------------------------------------------------------------
# S – online sources
# ---------------------------------------------------------------------------------------------------


def s_plug() -> None:
    print("\nS  online sources: hot-plug")
    reg = {}
    for m in ONLINE:
        if m in v0.modules():
            reg[m] = "already registered"
            continue
        out = qsp("module", "add", m, check=False)
        found = re.search(r"registered ([\d.]+)s after", out.stdout.replace("\n", " "))
        reg[m] = float(found.group(1)) if found else f"failed: {(out.stdout + out.stderr)[-200:]}"
    ok = all(v == "already registered" or (isinstance(v, float) and v <= 10) for v in reg.values())
    check("S", "five online sources hot-plugged, registered ≤ 10 s after compose up", ok, reg)
    EVIDENCE["hot_plug_registration_s"] = reg

    def settled() -> bool:
        t = topo_modules()
        return all(t.get(m, {}).get("isolation", {}).get("status") in ("green", "red") for m in ONLINE)

    wait(settled, 60, 1.0)
    t = topo_modules()
    zones = {m: (t[m]["topology"]["observed_zone"], t[m]["isolation"].get("status")) for m in ONLINE if m in t}
    check(
        "S",
        "each registers from qsp_ingest, runtime isolation probes green",
        len(zones) == len(ONLINE) and all(z == ("qsp_ingest", "green") for z in zones.values()),
        zones,
    )


def s_refresh() -> None:
    print("\nS  online sources: refresh in mode online")
    qsp("mode", "online")
    t0 = time.perf_counter()
    p = pipeline(None, refresh=True)
    first_s = round(time.perf_counter() - t0, 1)
    steps = refresh_results(p)
    for m in ONLINE:
        st = steps.get(m, {})
        if m == "wikipedia" and not HAS_CONTACT:
            skip("S", "wikipedia live refresh", "QSP_HTTP_CONTACT not set in .env (Wikimedia User-Agent policy)")
            check(
                "S",
                "wikipedia refuses to run without contact info; the pipeline continues (capabilities not required)",
                st.get("step") == "refresh_failed" and "QSP_HTTP_CONTACT" in str(st.get("error")),
                str(st.get("error"))[:90],
            )
            continue
        check("S", f"{m} refreshed (online)", st.get("step") == "refresh", st.get("error") or st.get("data_mode"))
    check("S", "online pipeline incl. both strategies succeeded", p["status"] == "succeeded", p.get("error") or "")
    snap = snapshot(p["snapshot_hash"])
    wanted = ["crypto.spot.ohlcv", "crypto.perp.funding", "macro.us.rates", "equities.us.ohlcv", "equities.us.factors"]
    if HAS_CONTACT:
        wanted += ["equities.us.universe", "alt.attention.pageviews"]
    rows = {cap: snap["capabilities"].get(cap, {}).get("rows", 0) for cap in wanted}
    check("S", f"{len(wanted)} capabilities with real rows in the online snapshot", all(rows.values()), rows)
    check("S", "online snapshot has no seed (it cannot be regenerated)", snap["rng_seed"] is None, snap["rng_seed"])
    EVIDENCE["online_first_refresh"] = {
        "pipeline_s": first_s,
        "snapshot": p["snapshot_hash"],
        "capabilities": {
            cap: {k: v[k] for k in ("source", "rows", "symbols", "min_event_time", "max_event_time", "quarantined")}
            for cap, v in snap["capabilities"].items()
        },
        "sources": {m: s.get("result") for m, s in steps.items()},
    }
    EVIDENCE["online_kpis"] = kpis("online")

    t0 = time.perf_counter()
    p2 = pipeline(None, refresh=True)
    second_s = round(time.perf_counter() - t0, 1)
    pushed: dict[str, dict[str, int]] = {}
    for st in refresh_results(p2).values():
        for cap, stats in ((st.get("result") or {}).get("pushed") or {}).items():
            pushed[cap] = stats
    unchanged = sum(v.get("unchanged", 0) for v in pushed.values())
    accepted = sum(v.get("accepted", 0) for v in pushed.values())
    revisions = sum(v.get("revisions", 0) for v in pushed.values())
    check(
        "S",
        "second refresh is incremental: re-read rows are recognised as unchanged",
        p2["status"] == "succeeded" and unchanged > 10 * max(accepted, 1),
        f"unchanged {unchanged}, new {accepted}, {second_s}s vs {first_s}s",
    )
    check(
        "S",
        "no spurious revisions (float32 recomputation noise of adjusted prices is not a revision)",
        revisions <= max(10, unchanged // 1000),
        f"{revisions} revisions",
    )
    EVIDENCE["online_second_refresh"] = {"pipeline_s": second_s, "pushed": pushed}


# ---------------------------------------------------------------------------------------------------
# Q – quarantine
# ---------------------------------------------------------------------------------------------------


def q() -> None:
    print("\nQ  quarantine in operation")
    data = HTTP.get("/api/data/v1/quarantine", params={"limit": 5}).json()
    caps = data["capabilities"]
    planted = caps.get("crypto.spot.ohlcv", {}).get("reasons", {})
    check(
        "Q",
        "faulty rows quarantined with reasons (simulator's planted faults)",
        {"high_below_body", "null_value", "knowledge_before_event"} <= set(planted),
        planted,
    )
    sim_snap = state()["active_snapshots"].get("simulated")
    if sim_snap:
        m = snapshot(sim_snap)
        check("Q", "snapshot manifest counts them, the snapshot excludes them", m["quarantined"] == 3, m["quarantined"])
    cli = qsp("quarantine", check=False)
    check("Q", "`qsp quarantine` lists them", cli.returncode == 0 and "high_below_body" in cli.stdout, cli.returncode)
    online = {cap: v["distinct_rows"] for cap, v in caps.items() if cap != "crypto.spot.ohlcv"}
    EVIDENCE["quarantine"] = {cap: v["reasons"] for cap, v in caps.items()}
    EVIDENCE["quarantine_online_capabilities"] = online


# ---------------------------------------------------------------------------------------------------
# HY – hybrid
# ---------------------------------------------------------------------------------------------------


def hy() -> dict[str, Any]:
    print("\nHY hybrid routing")
    qsp("mode", "hybrid")
    p = pipeline(None, refresh=True)
    check("HY", "hybrid pipeline incl. both strategies succeeded", p["status"] == "succeeded", p.get("error") or "")
    snap = snapshot(p["snapshot_hash"])
    prov = {cap: (v["source"], v["data_mode"]) for cap, v in snap["capabilities"].items()}
    want = {
        "crypto.spot.ohlcv": ("binance", "online"),
        "crypto.perp.funding": ("binance", "online"),
        "macro.us.rates": ("simulator", "simulated"),
    }
    check(
        "HY",
        "provenance per capability: crypto from binance (online), rates from the simulator",
        all(prov.get(k) == v for k, v in want.items()) and snap["data_mode"] == "hybrid",
        {k: f"{v[0]}/{v[1]}" for k, v in prov.items()},
    )
    check("HY", "the simulated part keeps its seed", snap["rng_seed"] == CFG.seed, snap["rng_seed"])
    ver = HTTP.get(f"/api/data/v1/snapshots/{p['snapshot_hash']}", params={"verify": True}).json()["verification"]
    check(
        "HY", "Merkle root covers partitions and their native modes (verify)", ver["verified"], p["snapshot_hash"][:12]
    )
    steps = refresh_results(p)
    modes = {m: s.get("data_mode") for m, s in steps.items()}
    check(
        "HY",
        "each source refreshed in its native mode, only routed capabilities",
        modes.get("binance") == "online" and modes.get("simulator") == "simulated" and "yahoo" not in modes,
        modes,
    )
    runs = HTTP.get("/api/data/v1/runs").json()
    latest = {(x["module_id"], x["data_mode"]): x["run_id"] for x in runs}  # sorted by commit time: last wins
    mixed = [latest.get(("strat-garch-breakout", "hybrid")), latest.get(("strat-trend-carry", "online"))]
    params = {"runs": ",".join(x for x in mixed if x), "data_mode": "any", "scope": "all"}
    r = HTTP.get("/api/data/v1/compare/summary", params=params)
    check(
        "HY",
        "cross-mode guard: [hybrid] next to [online] without flag → 409",
        all(mixed) and r.status_code == 409,
        r.json().get("modes") if r.status_code == 409 else r.status_code,
    )
    r = HTTP.get("/api/data/v1/compare/summary", params={**params, "allow_mixed_modes": True})
    check("HY", "allowed explicitly → 200 and flagged mixed", r.status_code == 200 and r.json()["mixed_data_modes"])
    EVIDENCE["hybrid"] = {"snapshot": p["snapshot_hash"], "provenance": prov, "kpis": kpis("hybrid")}
    return p


# ---------------------------------------------------------------------------------------------------
# R – replay with qsp.lock and a bundle
# ---------------------------------------------------------------------------------------------------


def r(hybrid_snapshot: str) -> None:
    print("\nR  replay workflow (qsp.lock + bundle)")
    from data_hub.store import Store

    out = qsp("snapshot", "freeze", check=False)
    lock = CFG.lock().get("snapshot", {})
    bundle = ROOT / lock.get("bundle", "missing")
    check(
        "R",
        "freeze pins the hybrid snapshot in qsp.lock and writes a bundle",
        out.returncode == 0 and lock.get("hash") == hybrid_snapshot and bundle.is_file(),
        f"{lock.get('bundle')} ({bundle.stat().st_size / 2**20:.1f} MiB)" if bundle.is_file() else out.stderr[-200:],
    )
    import hashlib

    check(
        "R",
        "bundle sha256 matches qsp.lock",
        bundle.is_file() and hashlib.sha256(bundle.read_bytes()).hexdigest() == lock.get("bundle_sha256"),
    )
    with tempfile.TemporaryDirectory() as tmp:
        fresh = Store(Path(tmp))
        t0 = time.perf_counter()
        m = fresh.import_bundle(bundle.read_bytes())
        check(
            "R",
            "bundle imports into an empty store: every partition and the Merkle root verify",
            m["snapshot_hash"] == hybrid_snapshot and m["verification"]["verified"],
            f"{round(time.perf_counter() - t0, 2)}s, {sum(len(v['partitions']) for v in m['capabilities'].values())} "
            "partitions",
        )
    qsp("mode", "replay")
    p = pipeline(None, refresh=False)
    check("R", "replay pipeline succeeded without any source", p["status"] == "succeeded", p.get("error") or "")
    same = {}
    for mid in STRATEGIES:
        runs = HTTP.get("/api/data/v1/runs", params={"module_id": mid, "snapshot": hybrid_snapshot}).json()
        by_mode = {run["data_mode"]: run for run in runs}
        a, b = by_mode.get("hybrid", {}).get("returns_hash"), by_mode.get("replay", {}).get("returns_hash")
        same[mid] = bool(a) and a == b
    check("R", "replay reproduces the hybrid backtests bit-for-bit (returns hash)", all(same.values()), same)
    EVIDENCE["replay"] = {"snapshot": hybrid_snapshot, "bundle_mib": round(bundle.stat().st_size / 2**20, 2)}


# ---------------------------------------------------------------------------------------------------
# E – egress isolation
# ---------------------------------------------------------------------------------------------------

PROBE = """
import json, socket, sys
out = {}
for name, host, port in json.loads(sys.argv[1]):
    try:
        socket.create_connection((host, int(port)), timeout=3).close(); out[name] = True
    except Exception:
        out[name] = False
print(json.dumps(out))
"""


def ip_on(container: str, network: str) -> str:
    fmt = f'{{{{(index .NetworkSettings.Networks "{network}").IPAddress}}}}'
    return sh("docker", "inspect", container, "--format", fmt).stdout.strip()


def probe(container: str, targets: list[tuple[str, str, int]]) -> dict[str, bool]:
    out = sh("docker", "exec", container, "python", "-c", PROBE, json.dumps(targets), timeout=60).stdout
    return json.loads(out.strip().splitlines()[-1])


def e() -> None:
    print("\nE  egress isolation")
    compute = CFG.subnets()["compute"]
    res = probe(
        "qsp-binance",
        [
            ("internet (data-api.binance.vision:443)", "data-api.binance.vision", 443),
            ("data-hub ingest listener", "data-hub", 8001),
            ("data-hub compute listener", f"{compute}.10", 8000),
            ("compute port on the ingest address", "data-hub", 8000),
            ("gateway", "gateway", 8080),
            ("another egress member (yahoo via qsp_egress)", ip_on("qsp-yahoo", "qsp_egress"), 8080),
            ("a strategy (garch-breakout)", ip_on("qsp-strat-garch-breakout", "qsp_compute"), 8080),
        ],
    )
    expect = {k: k.startswith(("internet", "data-hub ingest")) for k in res}
    check("E", "online source: internet + ingest reachable, nothing else", res == expect, res)
    for container in ("qsp-strat-garch-breakout", "qsp-simulator"):
        res = probe(
            container,
            [
                ("internet (1.1.1.1:443)", "1.1.1.1", 443),
                ("internet (data-api.binance.vision)", "data-api.binance.vision", 443),
            ],
        )
        check("E", f"{container.removeprefix('qsp-')}: no internet", not any(res.values()), res)
    res = probe(
        "qsp-strat-garch-breakout", [("binance module", "binance", 8080), ("wikipedia module", "wikipedia", 8080)]
    )
    check("E", "strategies cannot reach online sources", not any(res.values()), res)
    icc = sh(
        "docker",
        "network",
        "inspect",
        "qsp_egress",
        "--format",
        '{{index .Options "com.docker.network.bridge.enable_icc"}}',
    )
    check("E", "qsp_egress has enable_icc=false", icc.stdout.strip() == "false", icc.stdout.strip())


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
    selected = [a.upper() for a in args] or ["C", "S", "Q", "HY", "R", "E"]
    hybrid_snapshot: str | None = None
    try:
        for name in selected:
            try:
                if name == "C":
                    c()
                elif name == "S":
                    s_plug()
                    s_refresh()
                elif name == "Q":
                    q()
                elif name == "HY":
                    hybrid_snapshot = hy()["snapshot_hash"]
                elif name == "R":
                    if hybrid_snapshot is None:
                        hybrid_snapshot = hy()["snapshot_hash"]
                    r(hybrid_snapshot)
                elif name == "E":
                    if not all(m in v0.modules() for m in ("binance", "yahoo")):
                        s_plug()
                    e()
            except Exception as exc:
                check(name, f"{name} executed without errors", False, f"{exc.__class__.__name__}: {exc}")
    finally:
        print("\nrestoring qsp.toml, qsp.lock and data mode simulated …")
        qsp("mode", "simulated", check=False)
        if not keep:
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
        path = ROOT / "docs" / "evidence" / "m2-verification.json"
        path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        print(f"\nevidence → {path.relative_to(ROOT)}")
    print("\n" + "  ".join(f"{g}: {'PASS' if ok else 'FAIL'}" for g, ok in gate_status.items()))
    print("ALL M2 CHECKS PASSED" if passed else "SOME M2 CHECKS FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
