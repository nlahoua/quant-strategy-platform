"""qsp – control the Quant Strategy Platform declaratively.

qsp doctor                       environment, networks, isolation, topology, shadow containers, capabilities
qsp up [--fallback-include]      build + start core and enabled modules, sync mode, run the pipeline
       [--monitoring]            … and the observability module (Prometheus + Grafana)
qsp down [--volumes]
qsp module add|remove|init|list  hot-plug modules at runtime
qsp mode simulated|online|hybrid|replay
qsp snapshot freeze|export|import  pin the current snapshot in qsp.lock; bundles for online data
qsp quarantine                   rows the ingest edge refused, with reasons
qsp run [MODULE...]              refresh sources -> commit snapshot -> backtest
qsp compare [--as-of ...]        scorecard in the terminal; --min-dsr turns it into a CI gate
qsp calibrate                    statistics self-test on null models
"""

from __future__ import annotations

import contextlib
import hashlib
import ipaddress
import json
import re
import socket
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import typer
from rich.console import Console
from rich.table import Table

from . import runtime as rt
from .config import Config, find_root
from .conformance import module_issues
from .portfolio_cmd import portfolio_app, universe_app

for _stream in (sys.stdout, sys.stderr):  # Windows consoles default to cp1252
    if hasattr(_stream, "reconfigure") and (_stream.encoding or "").lower() not in ("utf-8", "utf8"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

app = typer.Typer(add_completion=False, no_args_is_help=True, help=__doc__)
module_app = typer.Typer(no_args_is_help=True, help="Hot-plug modules (own compose project each).")
snapshot_app = typer.Typer(no_args_is_help=True, help="Snapshots (content-addressed, Merkle root).")
rnd_app = typer.Typer(no_args_is_help=True, help="Autonomous R&D Alpha Lab (M9, Gate G6).")
env_app = typer.Typer(no_args_is_help=True, help="Local .env onboarding & masked online readiness (M11.5).")
shadow_app = typer.Typer(no_args_is_help=True, help="Local hash-chained Forward Paper Shadow Journal (M11.7).")
parity_app = typer.Typer(no_args_is_help=True, help="Shadow vs. replay(online) parity checks (M11.10).")
mutate_app = typer.Typer(no_args_is_help=True, help="Deterministic zero-LLM structural strategy mutations.")
app.add_typer(module_app, name="module")
app.add_typer(snapshot_app, name="snapshot")
app.add_typer(rnd_app, name="rnd")
app.add_typer(env_app, name="env")
app.add_typer(shadow_app, name="shadow")
app.add_typer(parity_app, name="parity")
app.add_typer(mutate_app, name="mutate")
app.add_typer(portfolio_app, name="portfolio")
app.add_typer(universe_app, name="universe")

console = Console(highlight=False)
OK, FAIL, WARN = "[green]✓[/green]", "[red]✕[/red]", "[yellow]![/yellow]"
MODES = ("simulated", "online", "hybrid", "replay")
PLATFORM_NETWORKS = ("qsp_edge", "qsp_compute", "qsp_ingest", "qsp_egress")
OBSERVABILITY_MODULE = "grafana-observability"


def cfg() -> Config:
    return Config(find_root())


class Api:
    """HTTP client through the gateway – the CLI uses the same single entry point as the browser."""

    def __init__(self, c: Config) -> None:
        self.base = f"http://127.0.0.1:{c.web_port}"
        self.http = httpx.Client(
            base_url=self.base, timeout=60.0, headers={"Authorization": f"Bearer {c.admin_token()}"}
        )

    def get(self, path: str, **kw: Any) -> Any:
        r = self.http.get(path, **kw)
        r.raise_for_status()
        return r.json()

    def call(self, method: str, path: str, **kw: Any) -> httpx.Response:
        return self.http.request(method, path, **kw)

    def up(self) -> bool:
        try:
            return self.http.get("/healthz", timeout=2).status_code == 200
        except httpx.HTTPError:
            return False

    def registered(self, module_id: str) -> bool:
        try:
            return any(m["module_id"] == module_id for m in self.get("/api/control/v1/modules"))
        except httpx.HTTPError:
            return False

    def in_sd_targets(self, module_id: str) -> bool:
        try:
            return any(
                t["labels"].get("module_id") == module_id for t in self.get("/api/control/v1/prometheus/targets")
            )
        except httpx.HTTPError:
            return False


def die(msg: str, code: int = 1) -> None:
    console.print(f"{FAIL} {msg}")
    raise typer.Exit(code)


# ======================================================================================================
# doctor
# ======================================================================================================


@app.command()
def doctor(mode: str = typer.Option(None, help="Data mode to resolve the capability graph for.")) -> None:
    """Check Docker, networks, isolation and whether every required capability has a provider."""
    c = cfg()
    mode = mode or c.data_mode
    table = Table(title="qsp doctor", show_lines=False)
    table.add_column("", width=2)
    table.add_column("check")
    table.add_column("result")
    failures = 0

    def row(ok: bool | None, check: str, result: str) -> None:
        nonlocal failures
        failures += ok is False
        table.add_row(OK if ok else WARN if ok is None else FAIL, check, result)

    ok, version = rt.docker_ok(c)
    row(ok, "Docker engine", version if ok else f"{version} – start Docker Desktop")
    if ok:
        p = rt.run(["docker", "compose", "version", "--short"], c, check=False, capture=True)
        row(p.returncode == 0, "Docker Compose", p.stdout.strip())
        info = rt.run(
            ["docker", "info", "--format", "{{.OperatingSystem}} · {{.NCPU}} CPU · {{.MemTotal}}"],
            c,
            check=False,
            capture=True,
        ).stdout.strip()
        mem = re.search(r"(\d+)$", info)
        if mem:
            info = info.replace(mem.group(1), f"{int(mem.group(1)) / 2**30:.1f} GiB")
        row(True, "Host", info)

        # subnet collisions with foreign networks
        wanted = {k: ipaddress.ip_network(v if "/" in v else f"{v}.0/24") for k, v in c.subnets().items()}
        names = rt.run(["docker", "network", "ls", "--format", "{{.Name}}"], c, capture=True).stdout.split()
        clashes = []
        for n in names:
            if n.startswith("qsp_"):
                continue
            out = rt.run(
                ["docker", "network", "inspect", n, "--format", "{{range .IPAM.Config}}{{.Subnet}} {{end}}"],
                c,
                check=False,
                capture=True,
            ).stdout.split()
            for sub in out:
                try:
                    net = ipaddress.ip_network(sub)
                except ValueError:
                    continue
                clashes += [f"{k}↔{n}" for k, w in wanted.items() if net.version == w.version and net.overlaps(w)]
        row(not clashes, "Subnets free", ", ".join(clashes) or ", ".join(f"{k} {v}" for k, v in wanted.items()))

    # host port
    api = Api(c)
    gateway_up = api.up()
    if gateway_up:
        row(True, f"Gateway :{c.web_port}", f"http://localhost:{c.web_port} (running)")
    else:
        with socket.socket() as s:
            busy = s.connect_ex(("127.0.0.1", c.web_port)) == 0
        row(not busy, f"Port {c.web_port}", "in use by another process – change platform.web_port" if busy else "free")

    if ok and rt.network_exists(c, "qsp_compute"):
        for net_name, internal in (("qsp_compute", True), ("qsp_ingest", True), ("qsp_edge", False)):
            flag = rt.run(
                ["docker", "network", "inspect", net_name, "--format", "{{.Internal}}"], c, check=False, capture=True
            ).stdout.strip()
            row(flag == str(internal).lower(), f"Network {net_name}", f"internal={flag}")
        icc = rt.egress_icc(c)
        if icc is not None:
            row(icc == "false", "Network qsp_egress", f"enable_icc={icc or 'true (default)'}")
        iso = isolation_probe(c)
        for check, passed, detail in iso:
            row(passed, check, detail)
        socket_mounts = docker_socket_mounts(c)
        row(not socket_mounts, "No docker.sock mounts", ", ".join(socket_mounts) or "none of the QSP containers")

    # static conformance of every enabled module (manifest <-> compose <-> zero-trust invariants)
    for mid in c.enabled():
        md = c.modules().get(mid)
        if md is None:
            row(False, f"module {mid}", "enabled in qsp.toml but not found under modules/")
            continue
        problems = module_issues(md.path, c.root)
        row(not problems, f"conformance {mid}", "; ".join(problems[:3]) or "manifest, compose and invariants agree")

    # live topology: declared vs observed zone, isolation probes, contract endpoints, shadow containers
    if gateway_up:
        topo = api.get("/api/control/v1/topology")
        for mod in topo["modules"]:
            t, iso_s, conf = mod["topology"], mod["isolation"].get("status"), mod["conformance"].get("status")
            zone_ok = t["zone_ok"] is not False
            row(
                zone_ok and iso_s != "red" and conf != "failed",
                f"runtime {mod['module_id']}",
                f"zone {t['observed_zone'] or '?'} (expected {t['expected_zone']}) · probes {iso_s} · contract {conf}",
            )
        if ok:
            shadow, unregistered = shadow_containers(c, topo)
            report = {
                "checked_at": datetime.now(UTC).isoformat(),
                "networks": [n for n in PLATFORM_NETWORKS if rt.network_exists(c, n)],
                "containers": shadow + unregistered,
            }
            api.call("POST", "/api/control/v1/topology/shadow", json=report)
            row(not shadow, "Shadow containers", ", ".join(x["name"] for x in shadow) or "none on the QSP networks")
            overlays = [x for x in unregistered if x.get("class") == "overlay"]
            unreg_only = [x for x in unregistered if x.get("class") == "unregistered"]
            if overlays:
                row(
                    True,
                    "Edge overlays",
                    ", ".join(f"{x['name']} ({','.join(x['networks'])})" for x in overlays),
                )
            if unreg_only:
                row(None, "Unregistered containers", ", ".join(x["name"] for x in unreg_only))

    # capability graph
    if gateway_up:
        graph = api.get("/api/control/v1/capabilities", params={"data_mode": mode})
        source = "live registry"
    else:
        graph = offline_graph(c, mode)
        source = "manifests of enabled modules"
    for cap, who in sorted(graph["required"].items()):
        providers = graph["provided"].get(cap)
        if providers:
            row(True, f"capability {cap}", f"{', '.join(providers)} → {', '.join(who)}")
        else:
            hint = remedy(c, cap, mode)
            row(False, f"capability {cap}", f"needed by {', '.join(who)}; no provider in mode {mode}. {hint}")
    for cap, who in sorted((graph.get("conflicts") or {}).items()):
        row(False, f"capability {cap}", f"several providers ({', '.join(who)}) – pick one in [data.routing]")
    # online sources & LLM: masked operator readiness (secret/contact values are NEVER printed)
    enabled = set(c.enabled())
    env = c.compose_env()
    check_online = mode in ("online", "hybrid")
    if "fred" in enabled or check_online:
        row(
            True,
            "fred: risk-free series",
            "FRED DTB3 (API key set)"
            if env.get("FRED_API_KEY")
            else "US Treasury TBILL13W (no FRED_API_KEY in .env – zero-key fallback)",
        )
    if "wikipedia" in enabled or check_online:
        row(
            None if not env.get("QSP_HTTP_CONTACT") else True,
            "wikipedia: contact in User-Agent",
            "set (masked)"
            if env.get("QSP_HTTP_CONTACT")
            else "QSP_HTTP_CONTACT not set – Wikimedia asks automated clients for contact info in .env",
        )
    if "news-flow" in enabled or check_online:
        row(
            None if not env.get("QSP_HTTP_CONTACT") else True,
            "news-flow: SEC EDGAR User-Agent",
            "enabled (contact set, masked)"
            if env.get("QSP_HTTP_CONTACT")
            else "RSS-only fallback (QSP_HTTP_CONTACT not set in .env)",
        )
    if "rnd-alpha-lab" in enabled or check_online:
        llm_url = (env.get("QSP_LLM_BASE_URL") or "mock://").strip()
        llm_key = bool(env.get("QSP_LLM_API_KEY"))
        is_local_llm = any(h in llm_url.lower() for h in ("localhost", "127.0.0.1", "host.docker.internal"))
        if llm_url.startswith("mock://"):
            llm_msg = "deterministic mock:// catalog (zero-key fallback)"
        elif is_local_llm:
            llm_msg = f"local OpenAI-compatible Ollama ({env.get('QSP_LLM_MODEL') or 'configured'})"
        elif llm_key:
            llm_msg = f"remote OpenAI-compatible endpoint (API key set, {env.get('QSP_LLM_MODEL') or 'configured'})"
        else:
            llm_msg = "mock:// fallback (remote LLM URL set without QSP_LLM_API_KEY)"
        row(True, "rnd-alpha-lab: LLM endpoint", llm_msg)
    if gateway_up:
        q = api.get("/api/data/v1/quarantine", params={"limit": 1})
        counts = {cap: v["distinct_rows"] for cap, v in q["capabilities"].items()}
        row(
            True if not counts else None,
            "Quarantine",
            "empty" if not counts else ", ".join(f"{cap} {n}" for cap, n in counts.items()) + " – see `qsp quarantine`",
        )
    console.print(table)
    console.print(f"[dim]capability graph from {source}, data mode [bold]{mode}[/bold][/dim]")
    raise typer.Exit(1 if failures else 0)


def offline_graph(c: Config, mode: str) -> dict[str, Any]:
    internal_caps = {
        "strategy.returns",
        "strategy.signals",
        "portfolio.holdings",
        "universe.active_basket",
        "portfolio.approved_orders",
    }
    mods = c.modules()
    routing = c.routing()
    required: dict[str, list[str]] = {"macro.us.rates": ["platform"]}
    provided: dict[str, list[str]] = {
        "portfolio.holdings": ["data-hub"],
        "portfolio.approved_orders": ["data-hub"],
    }
    for mid in c.enabled():
        m = mods.get(mid)
        if not m:
            continue
        if m.kind == "source":
            modes = m.manifest.get("data_modes", MODES)
            for cap in m.manifest["capabilities_provided"]:
                if mode == "hybrid":
                    ok = routing.get(cap) == mid if cap in routing else "simulated" in modes
                else:
                    ok = mode in modes
                if ok:
                    provided.setdefault(cap, []).append(mid)
        else:
            if m.kind == "universe":
                for cap in m.manifest.get("capabilities_provided", []):
                    provided.setdefault(cap, []).append(mid)
            for cap in m.manifest.get("capabilities_required", []):
                if cap not in internal_caps and not cap.startswith("strategy."):
                    required.setdefault(cap, []).append(mid)
    if mode == "replay":  # served from the frozen snapshot
        provided = {cap: ["qsp.lock snapshot"] for cap in required}
        provided["portfolio.holdings"] = ["data-hub"]
    return {"required": required, "provided": provided}


def remedy(c: Config, cap: str, mode: str) -> str:
    candidates = [m for m in c.modules().values() if m.kind == "source" and cap in m.manifest["capabilities_provided"]]
    in_mode = [m.module_id for m in candidates if mode in m.manifest.get("data_modes", MODES)]
    if in_mode:
        return f"Fix: qsp module add {in_mode[0]}"
    if candidates:
        modes = sorted({x for m in candidates for x in m.manifest.get("data_modes", [])})
        return f"Fix: qsp mode {modes[0]} (provided by {candidates[0].module_id})" if modes else ""
    return "No source module offers it yet."


def _attached(c: Config) -> dict[str, list[str]]:
    """container name -> QSP networks it is attached to (host-side view via docker network inspect)."""
    out: dict[str, list[str]] = {}
    for net in PLATFORM_NETWORKS:
        p = rt.run(
            ["docker", "network", "inspect", net, "--format", "{{range $id, $c := .Containers}}{{$c.Name}} {{end}}"],
            c,
            check=False,
            capture=True,
        )
        for name in p.stdout.split():
            out.setdefault(name, []).append(net)
    return out


def shadow_containers(c: Config, topo: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """What a socket-less map cannot see. Shadow: on a QSP network, but in no manifest and not core.
    Unregistered: declared by a module manifest on disk, but currently without a lease."""
    attached = _attached(c)
    core = {x["name"] for x in topo["core"]}
    live = {ct["name"] for m in topo["modules"] for ct in m["topology"]["containers"]}
    on_disk = {
        ct["name"] for md in c.modules().values() for ct in (md.manifest.get("topology") or {}).get("containers", [])
    }
    shadow: list[dict[str, Any]] = []
    unregistered: list[dict[str, Any]] = []
    for name, nets in sorted(attached.items()):
        if name in core or name in live:
            continue
        labels = rt.run(
            [
                "docker",
                "inspect",
                name,
                "--format",
                '{{index .Config.Labels "io.qsp.probe"}}|{{index .Config.Labels "io.qsp.role"}}|{{.Config.Image}}',
            ],
            c,
            check=False,
            capture=True,
        ).stdout.strip()
        parts = labels.split("|", 2)
        probe_flag = parts[0] if len(parts) > 0 else ""
        role_flag = parts[1] if len(parts) > 1 else ""
        image = parts[2] if len(parts) > 2 else ""
        if probe_flag == "1":
            continue  # transient isolation probe of the CLI itself
        if role_flag == "overlay" and nets in (["qsp_edge"], ["qsp_egress"]):
            item = {"name": name, "networks": nets, "image": image, "class": "overlay"}
            unregistered.append(item)
            continue
        cls = "unregistered" if name in on_disk else "shadow"
        item = {"name": name, "networks": nets, "image": image, "class": cls}
        (unregistered if name in on_disk else shadow).append(item)
    return shadow, unregistered


def docker_socket_mounts(c: Config) -> list[str]:
    """Names of QSP containers that mount the Docker socket (must be none)."""
    names = list(_attached(c))
    if not names:
        return []
    p = rt.run(
        ["docker", "inspect", *names, "--format", "{{.Name}}|{{range .Mounts}}{{.Source}} {{end}}"],
        c,
        check=False,
        capture=True,
    )
    return [line.split("|")[0].lstrip("/") for line in p.stdout.splitlines() if "docker.sock" in line]


def isolation_probe(c: Config) -> list[tuple[str, bool, str]]:
    """A throw-away container on qsp_compute must reach the data-hub compute API but nothing else."""
    s = c.subnets()
    code = (
        "import socket,json\n"
        "def t(h,p):\n"
        "  try:\n"
        "    socket.create_connection((h,p),timeout=2).close(); return True\n"
        "  except Exception: return False\n"
        f"print(json.dumps({{'hub': t('data-hub',8000), 'ingest': t('{s['ingest']}.10',8001),"
        " 'ingest_port': t('data-hub',8001), 'internet': t('1.1.1.1',443), 'simulator': t('simulator',8080)}))"
    )
    probe_cmd = ["docker", "run", "--rm", "--label", "io.qsp.probe=1", "--network", "qsp_compute", rt.BASE_IMAGE]
    probe_cmd += ["python", "-c", code]
    p = rt.run(
        probe_cmd,
        c,
        check=False,
        capture=True,
        timeout=60,
    )
    if p.returncode != 0:
        return [("Isolation probe", False, (p.stderr or "probe failed").strip()[-200:])]
    r = json.loads(p.stdout.strip().splitlines()[-1])
    return [
        ("compute → data-hub:8000", r["hub"], "reachable (causal read API)"),
        (
            "compute ↛ ingest listener",
            not (r["ingest"] or r["ingest_port"]),
            "blocked" if not (r["ingest"] or r["ingest_port"]) else "REACHABLE",
        ),
        ("compute ↛ simulator", not r["simulator"], "blocked" if not r["simulator"] else "REACHABLE"),
        ("compute ↛ internet", not r["internet"], "blocked" if not r["internet"] else "REACHABLE"),
    ]


# ======================================================================================================
# up / down
# ======================================================================================================


@app.command()
def up(
    fallback_include: bool = typer.Option(
        False, "--fallback-include", help="Force the single-project fallback adapter."
    ),
    monitoring: bool = typer.Option(
        False, help=f"Also start the observability module (short for `qsp module add {OBSERVABILITY_MODULE}`)."
    ),
    https: bool = typer.Option(
        False, "--https", help="Also start the hardened Caddy TLS overlay on https://127.0.0.1:<HTTPS_PORT>."
    ),
    egress_enforced: bool = typer.Option(
        False, "--egress-enforced", help="Also start the hardened Stage-2 Egress Allowlist Proxy overlay."
    ),
    no_build: bool = typer.Option(False, help="Skip image builds."),
    no_run: bool = typer.Option(False, help="Do not run the pipeline after start."),
) -> None:
    """Start the core and all enabled modules, sync the data mode, run the pipeline."""
    c = cfg()
    ok, version = rt.docker_ok(c)
    if not ok:
        die(f"Docker is not available: {version}")
    t0 = time.perf_counter()
    profiles: list[str] = []
    if monitoring and OBSERVABILITY_MODULE not in c.enabled():
        c.set_enabled(c.module(OBSERVABILITY_MODULE), True)
    with console.status("building shared base image (qsp-base) …"):
        if not no_build:
            rt.build_base(c)
    wanted = "include" if fallback_include or c.runtime == "include" else "projects"
    adapter = rt.adapter_for(c, wanted)
    with console.status(f"starting core ({adapter.name} adapter) …"):
        adapter.core_up(build=not no_build, profiles=profiles)
    console.print(f"{OK} core healthy: gateway · control-plane · data-hub · ui-workbench [dim]({adapter.name})[/dim]")
    if adapter.name == "projects" and c.runtime == "auto":
        passed, detail = rt.probe_cross_project(c)
        if passed:
            console.print(f"{OK} cross-project network probe: {detail}")
        else:
            console.print(f"{WARN} cross-project probe failed ({detail.strip()[:120]}) → switching to include adapter")
            adapter.core_down()
            adapter = rt.IncludeAdapter(c)
            adapter.core_up(build=not no_build, profiles=profiles)
    c.save_runtime_state(adapter=adapter.name, started_at=datetime.now(UTC).isoformat())

    mods = c.modules()
    enabled = [mods[m] for m in c.enabled() if m in mods]
    if not no_build:
        with console.status("building module images …"):
            for m in enabled:
                adapter.module_build(m)
    for m in enabled:
        with console.status(f"starting {m.module_id} …"):
            adapter.module_up(m, build=False)
        console.print(f"{OK} module {m.module_id} [dim]({m.kind})[/dim]")
    api = Api(c)
    for m in enabled:
        if rt.wait_until(lambda m=m: api.registered(m.module_id), register_timeout(m.kind)) is None:
            die(f"{m.module_id} did not register with the control-plane")
    sync_mode(c, api, c.data_mode)
    if not no_run:
        state = api.get("/api/data/v1/state")
        current = (
            state["replay_snapshot"] if state["mode"] == "replay" else state["active_snapshots"].get(state["mode"])
        )
        if not current:
            run_pipeline(api, None, refresh=True)
        else:
            console.print(f"{OK} snapshot {current[:12]} already active ({state['mode']}) – use `qsp run` to refresh")
        try:
            api.get("/api/data/v1/stats/calibration")
        except httpx.HTTPStatusError:
            calibrate_impl(api)
    if https:
        with console.status("starting hardened Caddy TLS overlay (qsp_edge only) …"):
            adapter.overlay_https_up()
        console.print(f"{OK} HTTPS overlay healthy → https://localhost:{c.https_port}")
    if egress_enforced:
        with console.status("starting hardened Stage-2 egress proxy overlay (qsp_egress only) …"):
            adapter.overlay_egress_up()
        console.print(f"{OK} Stage-2 Egress Allowlist Proxy healthy")
    console.print(f"\n[bold]QSP is up in {time.perf_counter() - t0:.0f}s[/bold] → http://localhost:{c.web_port}")


def register_timeout(kind: str) -> float:
    """Foreign images (Grafana runs its DB migrations on first start) take longer than SDK modules."""
    return 120.0 if kind == "observability" else 30.0


def sync_mode(c: Config, api: Api, mode: str) -> None:
    """Make the data-hub follow qsp.toml (mode, seed, routing) and qsp.lock for replay."""
    routing = c.routing()
    if mode == "replay":
        full = c.lock()
        lock = full.get("snapshot", {})
        if not lock.get("hash"):
            die("replay mode needs qsp.lock – run `qsp snapshot freeze` first")
        check_data_contract(full)
        r = api.call("GET", f"/api/data/v1/snapshots/{lock['hash']}")
        if r.status_code == 404:
            if lock.get("data_mode") == "simulated":
                rebuild_snapshot(c, api, lock)
            else:
                restore_bundle(c, api, lock)
        r = api.call(
            "PUT", "/api/data/v1/state/mode", json={"mode": "replay", "snapshot_hash": lock["hash"], "routing": routing}
        )
    else:
        r = api.call("PUT", "/api/data/v1/state/mode", json={"mode": mode, "rng_seed": c.seed, "routing": routing})
    if r.status_code >= 400:
        die(f"cannot switch to {mode}: {r.text}")
    extra = f" [dim](routing: {', '.join(f'{k} → {v}' for k, v in routing.items())})[/dim]" if mode == "hybrid" else ""
    console.print(f"{OK} data mode [bold]{mode}[/bold]{extra}")


def check_data_contract(lock: dict[str, Any]) -> None:
    """A frozen snapshot is only replayable under the data contract it was written with."""
    from qsp_core.contract import CAPABILITY_SCHEMAS, schema_fingerprint

    pinned = lock.get("contract", {}).get("data_contract", {})
    changed = [
        cap
        for cap in lock.get("snapshot", {}).get("partitions", {})
        if cap in pinned and (cap not in CAPABILITY_SCHEMAS or pinned[cap] != schema_fingerprint(cap))
    ]
    if changed:
        die(f"data contract changed since the snapshot was frozen: {changed} – re-run and freeze a new snapshot")


def bundle_path(c: Config, digest: str) -> Path:
    return c.state_dir / "snapshots" / f"{digest}.tar"


def export_bundle(c: Config, api: Api, digest: str, out: Path | None = None) -> tuple[Path, str]:
    r = api.call("GET", f"/api/data/v1/snapshots/{digest}/bundle", timeout=600)
    if r.status_code >= 400:
        die(f"bundle export failed: {r.text}")
    path = out or bundle_path(c, digest)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(r.content)
    return path, hashlib.sha256(r.content).hexdigest()


def import_bundle(api: Api, path: Path) -> dict[str, Any]:
    r = api.call(
        "POST",
        "/api/data/v1/snapshots/import",
        content=path.read_bytes(),
        headers={"Content-Type": "application/x-tar"},
        timeout=600,
    )
    if r.status_code >= 400:
        die(f"bundle {path.name} rejected: {r.text}")
    return r.json()


def restore_bundle(c: Config, api: Api, lock: dict[str, Any]) -> None:
    """Fresh volume, online or hybrid snapshot: it cannot be rebuilt from a seed, so import its bundle."""
    path = c.root / lock["bundle"] if lock.get("bundle") else bundle_path(c, lock["hash"])
    if not path.is_file():
        die(
            f"snapshot {lock['hash'][:12]} ({lock.get('data_mode')} data) is not in the store and its bundle "
            f"{path.relative_to(c.root).as_posix()} is missing – online data cannot be rebuilt from a seed. "
            "Import a bundle with `qsp snapshot import FILE`."
        )
    if lock.get("bundle_sha256") and hashlib.sha256(path.read_bytes()).hexdigest() != lock["bundle_sha256"]:
        die(f"bundle {path.name} does not match the sha256 pinned in qsp.lock")
    m = import_bundle(api, path)
    console.print(
        f"{OK} imported snapshot {m['snapshot_hash'][:12]} from {path.name} "
        f"(partitions and Merkle root verified: {m['verification']['verified']})"
    )


def rebuild_snapshot(c: Config, api: Api, lock: dict[str, Any]) -> None:
    """Fresh volume: regenerate the pinned snapshot from its seed and prove it is bit-identical."""
    console.print(f"{WARN} snapshot {lock['hash'][:12]} not in the store – rebuilding from seed {lock['rng_seed']} …")
    r = api.call("PUT", "/api/data/v1/state/mode", json={"mode": lock["data_mode"], "rng_seed": lock["rng_seed"]})
    r.raise_for_status()
    res = run_pipeline(api, None, refresh=True)
    if res["snapshot_hash"] != lock["hash"]:
        die(f"rebuilt snapshot {res['snapshot_hash'][:12]} != qsp.lock {lock['hash'][:12]} – not reproducible")
    api.call("POST", "/api/data/v1/snapshots/freeze", json={"snapshot_hash": lock["hash"]}).raise_for_status()
    console.print(f"{OK} rebuilt bit-identical snapshot {lock['hash'][:12]} (Merkle root verified)")


@app.command()
def down(volumes: bool = typer.Option(False, "--volumes", help="Also delete snapshots and results.")) -> None:
    """Stop modules (graceful drain) and the core."""
    c = cfg()
    adapter = rt.adapter_for(c)
    for m in c.modules().values():
        if adapter.name == "projects" and adapter.running(m):
            with console.status(f"draining {m.module_id} …"):
                adapter.module_down(m)
            console.print(f"{OK} {m.module_id} stopped")
    with console.status("stopping core …"):
        adapter.overlay_https_down()
        adapter.overlay_egress_down()
        adapter.core_down(volumes=volumes)
    console.print(f"{OK} core stopped" + (" and volumes removed" if volumes else ""))


# ======================================================================================================
# modules
# ======================================================================================================


@module_app.command("list")
def module_list() -> None:
    """Registered modules (live) and modules available on disk."""
    c = cfg()
    api = Api(c)
    live = {m["module_id"]: m for m in api.get("/api/control/v1/modules")} if api.up() else {}
    t = Table(title="modules")
    for col in ("module", "kind", "version", "status", "lease", "capabilities"):
        t.add_column(col)
    for mid, m in c.modules().items():
        lease = live.get(mid)
        caps = m.manifest["capabilities_provided"] if m.kind == "source" else m.manifest["capabilities_required"]
        t.add_row(
            mid,
            m.kind,
            m.manifest["version"],
            "[green]registered[/green]" if lease else "[dim]not running[/dim]",
            f"{lease['ttl_remaining']:.0f}s / {lease['heartbeats']} hb" if lease else "",
            ", ".join(caps),
        )
    console.print(t)


@module_app.command("add")
def module_add(module_id: str, no_build: bool = typer.Option(False)) -> None:
    """Hot-plug a module: build, start, wait for registration (timed)."""
    c = cfg()
    m = c.module(module_id)
    module_id = m.module_id  # a path argument resolves to the manifest's id
    api = Api(c)
    if not api.up():
        die("platform is not running – qsp up")
    problems = module_issues(m.path, c.root)
    if problems:
        die(f"{module_id} does not conform to the module contract:\n  - " + "\n  - ".join(problems))
    graph = api.get("/api/control/v1/capabilities")
    provided = graph["provided"]
    missing = [
        cap
        for cap in m.manifest.get("capabilities_required", [])
        if not cap.startswith("strategy.") and cap not in provided
    ]
    if missing and graph["data_mode"] != "replay":
        die(
            f"{module_id} needs {missing}, not provided in mode {graph['data_mode']}. "
            + "; ".join(remedy(c, cap, graph["data_mode"]) for cap in missing)
        )
    adapter = rt.adapter_for(c)
    if not no_build:
        with console.status(f"building {module_id} …"):
            adapter.module_build(m)
    t0 = time.perf_counter()
    adapter.module_up(m, build=False, wait=False)
    limit = register_timeout(m.kind)
    t_reg = rt.wait_until(lambda: api.registered(module_id), limit)
    if t_reg is None:
        die(f"{module_id} did not register within {limit:.0f}s")
    t_sd = rt.wait_until(lambda: api.in_sd_targets(module_id), 10)
    c.set_enabled(m, True)
    console.print(
        f"{OK} {module_id} registered {time.perf_counter() - t0:.1f}s after `compose up` "
        f"[dim](registry {t_reg:.1f}s, prometheus SD {t_sd or 0:.1f}s)[/dim]"
    )
    if m.kind in ("strategy", "allocator"):
        console.print(
            "[dim]  the scheduler backtests it automatically on the active snapshot (watch the workbench)[/dim]"
        )


@module_app.command("remove")
def module_remove(module_id: str) -> None:
    """Hot-unplug: SIGTERM → drain → unregister. Results stay in the store with provenance."""
    c = cfg()
    m = c.module(module_id)
    module_id = m.module_id  # a path argument resolves to the manifest's id
    api = Api(c)
    t0 = time.perf_counter()
    with console.status(f"draining {module_id} …"):
        rt.adapter_for(c).module_down(m)
    gone = rt.wait_until(lambda: not api.registered(module_id), 30)
    c.set_enabled(m, False)
    console.print(
        f"{OK} {module_id} removed; gone from registry {gone if gone is not None else -1:.1f}s "
        f"after stop began ({time.perf_counter() - t0:.1f}s total)"
    )


@module_app.command("init")
def module_init(
    module_id: str,
    kind: str = typer.Option("strategy", "--kind", help="strategy | source (online source; allocator follows in M7)"),
    label: str = typer.Option(None, help="Display name"),
) -> None:
    """Scaffold a complete, runnable module from templates/<kind>."""
    c = cfg()
    if not re.fullmatch(r"[a-z][a-z0-9-]{2,47}", module_id):
        die("module_id must match ^[a-z][a-z0-9-]{2,47}$")
    template = c.root / "templates" / kind
    if not template.exists():
        die(f"no template for kind {kind!r}")
    target = (
        c.root
        / "modules"
        / ("strategies" if kind == "strategy" else "meta" if kind in ("allocator", "risk_gatekeeper") else f"{kind}s")
        / module_id
    )
    if target.exists():
        die(f"{target.relative_to(c.root)} already exists")
    package = module_id.replace("-", "_")
    subs = {
        "__MODULE_ID__": module_id,
        "__PACKAGE__": package,
        "__LABEL__": label or module_id.removeprefix("strat-").replace("-", " ").title(),
        "__MODULE_DIR__": target.relative_to(c.root).as_posix(),
    }
    for src in template.rglob("*"):
        if "__pycache__" in src.parts:
            continue
        rel = src.relative_to(template).as_posix()
        for k, v in subs.items():
            rel = rel.replace(k, v)
        dst = target / rel
        if src.is_dir():
            dst.mkdir(parents=True, exist_ok=True)
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        text = src.read_text(encoding="utf-8")
        for k, v in subs.items():
            text = text.replace(k, v)
        dst.write_text(text, encoding="utf-8")
    console.print(
        f"{OK} created {target.relative_to(c.root)} – next: edit src/{package}/logic.py, then "
        f"`qsp module add {module_id}`"
    )


@module_app.command("promote")
def module_promote(
    module_id: str = typer.Argument(..., help="Staged strategy id under modules/strategies/_staged/."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip interactive confirmation prompt."),
    no_build: bool = typer.Option(False, help="Skip Docker build when hot-plugging."),
) -> None:
    """Verify conformance & causality of a staged R&D candidate, move to modules/strategies/, and hot-plug."""
    import shutil
    import subprocess

    c = cfg()
    staged_dir = c.root / "modules" / "strategies" / "_staged" / module_id
    if not staged_dir.is_dir():
        die(f"staged candidate {module_id!r} not found at {staged_dir}")
    target_dir = c.root / "modules" / "strategies" / module_id
    if target_dir.exists():
        die(f"{target_dir.relative_to(c.root)} already exists")

    sc_path = staged_dir / "scorecard.json"
    sc = json.loads(sc_path.read_text(encoding="utf-8")) if sc_path.is_file() else {}
    console.print(f"[bold]Promoting R&D candidate {module_id}[/bold]")
    console.print(
        f"  experiment={sc.get('experiment_id', '?')} attempt={sc.get('attempt', '?')} "
        f"model={sc.get('llm_model', '?')} trials={sc.get('trials', '?')}"
    )
    console.print(
        f"  IS Sharpe={sc.get('in_sample_sharpe')} · IS DSR={sc.get('in_sample_dsr')} · "
        f"breakeven={sc.get('breakeven_bps')} bps · cutoff={sc.get('train_cutoff_as_of')}"
    )
    console.print(f"  code_sha256={sc.get('code_sha256', '?')}")

    if not yes:
        ok_go = typer.confirm(
            f"Move {module_id} to modules/strategies/ and evaluate on full period (consumes hold-out budget)?"
        )
        if not ok_go:
            raise typer.Exit(1)

    shutil.move(str(staged_dir), str(target_dir))
    problems = module_issues(target_dir, c.root)
    if problems:
        shutil.move(str(target_dir), str(staged_dir))
        die(f"{module_id} failed contract conformance (rolled back to _staged):\n  - " + "\n  - ".join(problems))
    console.print(f"{OK} contract conformance passed")

    tests_dir = target_dir / "tests"
    if tests_dir.is_dir():
        p = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", str(tests_dir)],
            capture_output=True,
            text=True,
            check=False,
        )
        if p.returncode != 0:
            shutil.move(str(target_dir), str(staged_dir))
            die(f"{module_id} failed causality perturbation test (rolled back):\n{p.stdout}\n{p.stderr}")
        console.print(f"{OK} causality perturbation test passed")

    console.print(f"{OK} moved to {target_dir.relative_to(c.root)}")
    module_add(module_id, no_build=no_build)


@rnd_app.command("run")
def rnd_run(
    max_attempts: int = typer.Option(9, help="Maximum candidate proposals to evaluate."),
    cost_bps: float = typer.Option(10.0, help="Linear cost basis (bps) for in-sample scoring."),
    min_dsr: float = typer.Option(None, help="Override [rnd] min_in_sample_dsr."),
) -> None:
    """Trigger an R&D Alpha Lab experiment (admin token required; uses mock:// when zero-key)."""
    c = cfg()
    api = Api(c)
    payload: dict[str, Any] = {"max_attempts": max_attempts, "cost_bps": cost_bps}
    if min_dsr is not None:
        payload["min_in_sample_dsr"] = min_dsr
    with console.status("running R&D Alpha Lab experiment (AST -> sandbox -> perturbation -> DSR) …"):
        r = api.call(
            "POST",
            "/api/modules/rnd-alpha-lab/v1/experiments",
            params={"wait": "true"},
            json=payload,
            timeout=180.0,
        )
    if r.status_code >= 400:
        die(f"R&D experiment failed: {r.status_code} {r.text}")
    exp = r.json()
    if exp.get("status") != "succeeded":
        die(f"R&D experiment ended with status={exp.get('status')}: {exp.get('error')}")

    t = Table(title=f"R&D Experiment {exp['experiment_id']} (cutoff {exp['train_cutoff_as_of'][:10]})")
    for col in ("#", "candidate", "outcome", "IS Sharpe", "IS DSR", "breakeven", "staged_id", "reason"):
        t.add_column(col)
    for a in exp.get("attempts", []):
        sr = f"{a['in_sample_sharpe']:.2f}" if a.get("in_sample_sharpe") is not None else "–"
        dsr = f"{a['in_sample_dsr']:.3f}" if a.get("in_sample_dsr") is not None else "–"
        be = f"{a['breakeven_bps']:.1f}" if a.get("breakeven_bps") is not None else "–"
        t.add_row(
            str(a.get("attempt")),
            str(a.get("candidate_id")),
            str(a.get("outcome")),
            sr,
            dsr,
            be,
            str(a.get("staged_module_id") or ""),
            str(a.get("reason") or "")[:60],
        )
    console.print(t)
    console.print(
        f"{OK} {exp['n_attempts']} attempts recorded · counts={exp['counts']} · staged={len(exp.get('staged', []))}"
    )


@rnd_app.command("status")
def rnd_status() -> None:
    """Show R&D Alpha Lab funnel, trial-ledger integrity, staged candidates, and hold-out budget."""
    c = cfg()
    api = Api(c)
    r = api.call("GET", "/api/data/v1/rnd/summary")
    if r.status_code >= 400:
        die(f"rnd status failed: {r.status_code} {r.text}")
    d = r.json()
    led = d.get("ledger", {})
    hb = d.get("holdout_budget", {})
    tot = d.get("totals", {})
    console.print(
        f"cutoff={d.get('train_cutoff_as_of')} · experiments={tot.get('experiments', 0)} · "
        f"attempts={tot.get('attempts', 0)} · tokens={tot.get('tokens_total', 0)} · "
        f"ledger={'intact' if led.get('intact') else 'BROKEN'} (N={led.get('n_trials', 0)}) · "
        f"hold-out runs={hb.get('promoted_runs', 0)}"
    )
    console.print(f"outcomes: {tot.get('outcomes', {})}")
    staged_dir = c.root / "modules" / "strategies" / "_staged"
    on_disk = (
        sorted(p.name for p in staged_dir.iterdir() if p.is_dir() and not p.name.startswith("."))
        if staged_dir.exists()
        else []
    )
    console.print(f"staged on disk: {', '.join(on_disk) if on_disk else '(none)'}")


# ======================================================================================================
# modes, snapshots, pipeline, compare
# ======================================================================================================


@app.command()
def mode(new_mode: str = typer.Argument(..., help="simulated | online | hybrid | replay")) -> None:
    """Switch the data mode (qsp.toml + data-hub)."""
    if new_mode not in MODES:
        die(f"mode must be one of {MODES}")
    c = cfg()
    api = Api(c)
    if api.up():
        sync_mode(c, api, new_mode)
    c.set_mode(new_mode)
    console.print(f"{OK} qsp.toml data.mode = {new_mode}")


@snapshot_app.command("freeze")
def snapshot_freeze() -> None:
    """Verify (Merkle root) and pin the active snapshot in qsp.lock."""
    c = cfg()
    api = Api(c)
    r = api.call("POST", "/api/data/v1/snapshots/freeze", json={})
    if r.status_code >= 400:
        die(f"freeze failed: {r.text}")
    m = r.json()
    snapshot: dict[str, Any] = {
        "hash": m["snapshot_hash"],
        "data_mode": m["data_mode"],
        "max_event_time": str(m["max_event_time"]),
        "frozen_at": m["frozen_at"],
        "quarantined_rows": m["quarantined"],
    }
    if m.get("rng_seed") is not None:
        snapshot["rng_seed"] = m["rng_seed"]
    if m.get("routing"):
        snapshot["routing"] = m["routing"]
    if m["data_mode"] != "simulated":
        # online data cannot be regenerated: keep a portable bundle next to the lock (.qsp/ is git-ignored,
        # third-party data is never committed)
        path, sha = export_bundle(c, api, m["snapshot_hash"])
        snapshot["bundle"] = path.relative_to(c.root).as_posix()
        snapshot["bundle_sha256"] = sha
        console.print(f"{OK} bundle {snapshot['bundle']} ({path.stat().st_size / 2**20:.1f} MiB)")
    snapshot["partitions"] = {cap: v["partitions"] for cap, v in m["capabilities"].items()}
    snapshot["sources"] = {
        cap: f"{v.get('source')} ({v.get('data_mode', m['data_mode'])})" for cap, v in m["capabilities"].items()
    }
    modules: dict[str, Any] = {}
    for mid, md in c.modules().items():
        digest = rt.run(
            ["docker", "image", "inspect", f"qsp/{mid}:{md.manifest['version']}", "--format", "{{.Id}}"],
            c,
            check=False,
            capture=True,
        ).stdout.strip()
        modules[mid] = {"version": md.manifest["version"], "image": digest or "not built"}
    from qsp_core.contract import CAPABILITY_SCHEMAS, CONTRACT_VERSION, DATA_CONTRACT_VERSION, schema_fingerprint

    c.write_lock(
        {
            "snapshot": snapshot,
            "contract": {
                "module_contract": CONTRACT_VERSION,
                "data_contract_version": DATA_CONTRACT_VERSION,
                "data_contract": {cap: schema_fingerprint(cap) for cap in CAPABILITY_SCHEMAS},
            },
            "modules": modules,
        }
    )
    console.print(
        f"{OK} snapshot {m['snapshot_hash'][:12]} frozen (verified: {m['verification']['verified']}) → qsp.lock"
    )


@snapshot_app.command("export")
def snapshot_export(
    snapshot_hash: str = typer.Argument(None, help="Frozen snapshot (default: the one pinned in qsp.lock)."),
    out: Path = typer.Option(None, help="Target file (default .qsp/snapshots/<hash>.tar)."),
) -> None:
    """Write a frozen snapshot (manifest + partitions) to one portable tar file."""
    c = cfg()
    digest = snapshot_hash or c.lock().get("snapshot", {}).get("hash")
    if not digest:
        die("no snapshot given and none pinned in qsp.lock")
    path, sha = export_bundle(c, Api(c), digest, out)
    console.print(f"{OK} {path} ({path.stat().st_size / 2**20:.1f} MiB, sha256 {sha[:12]})")


@snapshot_app.command("import")
def snapshot_import(path: Path = typer.Argument(..., exists=True, dir_okay=False)) -> None:
    """Load a snapshot bundle; accepted only if every partition and the Merkle root verify."""
    m = import_bundle(Api(cfg()), path)
    console.print(
        f"{OK} snapshot {m['snapshot_hash'][:12]} ({m['data_mode']}) imported and frozen "
        f"(verified: {m['verification']['verified']}) – `qsp mode replay` after pinning it with qsp.lock"
    )


@app.command("quarantine")
def quarantine_cmd(
    capability: str = typer.Option(None, help="Only this capability."),
    limit: int = typer.Option(5, help="Examples per capability."),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Rows the ingest edge refused (schema, bitemporal and value rules), with reasons and examples."""
    params: dict[str, Any] = {"limit": limit}
    if capability:
        params["capability"] = capability
    q = Api(cfg()).get("/api/data/v1/quarantine", params=params)
    if as_json:
        print(json.dumps(q, indent=2, default=str))
        return
    if not q["capabilities"]:
        console.print(f"{OK} quarantine is empty")
        return
    t = Table(title="quarantine (never part of a snapshot)")
    for col in ("capability", "rows", "distinct", "deliveries", "reasons"):
        t.add_column(col, justify="right" if col in ("rows", "distinct", "deliveries") else "left")
    for cap, v in q["capabilities"].items():
        reasons = ", ".join(f"{k} {n}" for k, n in v["reasons"].items())
        t.add_row(cap, str(v["rows"]), str(v["distinct_rows"]), str(v["deliveries"]), reasons)
    console.print(t)
    for cap, v in q["capabilities"].items():
        for ex in v["latest"]:
            console.print(
                f"  [dim]{cap}[/dim] {ex.get('symbol')} event {str(ex.get('event_time'))[:19]} "
                f"known {str(ex.get('knowledge_time'))[:19]} → [yellow]{ex.get('reason')}[/yellow]"
            )


def run_pipeline(api: Api, modules: list[str] | None, refresh: bool, as_of: str | None = None) -> dict[str, Any]:
    r = api.call("POST", "/api/control/v1/pipeline/run", json={"modules": modules, "refresh": refresh, "as_of": as_of})
    if r.status_code >= 400:
        die(f"pipeline rejected: {r.text}")
    pid = r.json()["pipeline_id"]
    t0 = time.perf_counter()
    seen = 0
    with console.status("pipeline running …") as status:
        while True:
            p = api.get(f"/api/control/v1/pipeline/{pid}")
            for step in p["steps"][seen:]:
                info = step.get("snapshot_hash") or step.get("module_id") or ""
                if step["step"] == "refresh_failed":
                    console.print(f"  {WARN} refresh {info} failed (not required, last delivery kept): {step['error']}")
                    continue
                mode_note = f" ({step['data_mode']})" if step.get("data_mode") else ""
                console.print(f"  {OK} {step['step']} {str(info)[:16]}{mode_note}")
            seen = len(p["steps"])
            running = [m for m, s in p["runs"].items() if s["status"] == "running"]
            status.update(f"pipeline running … {', '.join(running) or 'preparing'} ({time.perf_counter() - t0:.0f}s)")
            if p["status"] != "running":
                break
            time.sleep(0.5)
    for mid, s in p["runs"].items():
        mark = OK if s["status"] == "succeeded" else FAIL
        console.print(f"  {mark} backtest {mid}: {s['status']}" + (f" – {s.get('error')}" if s.get("error") else ""))
    if p["status"] != "succeeded":
        die(f"pipeline {p['status']}: {p.get('error') or 'see failed runs'}")
    console.print(
        f"{OK} pipeline {pid} succeeded in {time.perf_counter() - t0:.0f}s "
        f"[dim](snapshot {p['snapshot_hash'][:12]}, mode {p['data_mode']})[/dim]"
    )
    return p


@app.command("run")
def run_cmd(
    modules: list[str] = typer.Argument(None, help="Strategies to run (default: all registered)."),
    no_refresh: bool = typer.Option(False, help="Reuse the active snapshot."),
    as_of: str = typer.Option(None, help="Backtest only with data known at this time (ISO)."),
) -> None:
    """Refresh sources → commit snapshot → backtest strategies (DAG from the capability graph)."""
    api = Api(cfg())
    run_pipeline(api, modules or None, refresh=not no_refresh, as_of=as_of)


def _fmt(v: Any, kind: str) -> str:
    if v is None:
        return "–"
    return {"pct": f"{v * 100:.1f}%", "num": f"{v:.2f}", "p": f"{v:.3f}", "bps": f"{v:.1f}"}[kind]


@app.command()
def compare(
    as_of: str = typer.Option(None, help="Time travel: only results/data known at this date."),
    cost_bps: float = typer.Option(None, help="Transaction costs per unit turnover."),
    risk_scale: float = typer.Option(1.0),
    calendar_policy: str = typer.Option(None),
    data_mode: str = typer.Option("current", help="current | any | <mode>"),
    allow_mixed_modes: bool = typer.Option(False, help="Explicitly allow comparing different data modes."),
    min_dsr: float = typer.Option(None, help="Exit 2 if any strategy's DSR is below this (CI gate)."),
    aum: float = typer.Option(0.0, help="Capital in dollars: adds square-root market impact (0 = linear costs)."),
    validate: bool = typer.Option(False, "--validate", help="Add PBO, walk-forward OOS/IS and the decision."),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Scorecard of all strategies: Sharpe, DSR verdict, costs, provenance."""
    c = cfg()
    d = c.compare_defaults()
    params = {
        "cost_bps": cost_bps if cost_bps is not None else d.get("cost_bps", 10),
        "risk_scale": risk_scale,
        "aum": aum,
        "calendar_policy": calendar_policy or d.get("calendar_policy", "intersection"),
        "data_mode": data_mode,
        "allow_mixed_modes": str(allow_mixed_modes or d.get("allow_mixed_modes", False)).lower(),
    }
    if as_of:
        params["as_of"] = as_of
    r = Api(c).call("GET", "/api/data/v1/compare/summary", params=params)
    if r.status_code == 409:
        body = r.json()
        console.print(f"{FAIL} [bold]provenance guard[/bold]: {body['message']}")
        for mid, m in body["modes"].items():
            console.print(f"    {mid}: \\[{m}]")
        console.print("  re-run with --allow-mixed-modes to compare anyway")
        raise typer.Exit(3)
    if r.status_code >= 400:
        die(f"compare failed: {r.text}")
    s = r.json()
    val: dict[str, dict[str, Any]] = {}
    if validate:
        v = Api(c).call("GET", "/api/data/v1/compare/validation", params=params)
        if v.status_code >= 400:
            die(f"validation failed: {v.text}")
        val = {row["module_id"]: row for row in v.json()["strategies"]}
        s["validation"] = list(val.values())
    if as_json:
        print(json.dumps(s, indent=2))
    else:
        t = Table(
            title=f"compare · {s['period']['start'][:10]} → {s['period']['end'][:10]} · "
            f"costs {params['cost_bps']} bps · {params['calendar_policy']}" + (f" · AUM ${aum:,.0f}" if aum else "")
        )
        cols = ["strategy", "mode", "Sharpe", "CAGR", "MaxDD", "turnover/yr", "break-even", "PSR", "DSR", "verdict"]
        if validate:
            cols += ["PBO", "OOS/IS", "decision"]
        for col in cols:
            t.add_column(col, justify="left" if col in ("strategy", "mode", "verdict", "decision") else "right")
        colors = {"green": "green", "yellow": "yellow", "red": "red", "grey": "dim"}
        decisions = {"fund": "green", "watch": "yellow", "reject": "red", "insufficient_data": "dim"}
        for k in s["strategies"]:
            prov = k["provenance"]
            extra = []
            if validate:
                row = val.get(k["module_id"], {})
                dec = row.get("decision", "insufficient_data")
                extra = [
                    _fmt(row.get("pbo"), "num"),
                    _fmt(row.get("oos_is_sharpe"), "num"),
                    f"[{decisions[dec]}]{dec}[/{decisions[dec]}]",
                ]
            t.add_row(
                k["module_id"],
                f"\\[{prov['data_mode']}] {prov['snapshot_hash'][:8]}",
                _fmt(k["sharpe"], "num"),
                _fmt(k["cagr"], "pct"),
                _fmt(k["max_drawdown"], "pct"),
                _fmt(k["ann_turnover"], "num"),
                f"{_fmt(k['breakeven_cost_bps'], 'bps')} bps",
                _fmt(k["psr"], "p"),
                f"{_fmt(k['dsr'], 'p')} (N={k['n_trials']})",
                f"[{colors[k['verdict']]}]{k['verdict']}[/{colors[k['verdict']]}]",
                *extra,
            )
        console.print(t)
        if s["mixed_data_modes"]:
            console.print(f"{WARN} mixed data modes on screen (allowed explicitly)")
    if min_dsr is not None:
        failing = [k["module_id"] for k in s["strategies"] if (k["dsr"] or 0) < min_dsr]
        if failing:
            console.print(f"{FAIL} DSR below {min_dsr}: {', '.join(failing)}")
            raise typer.Exit(2)
        console.print(f"{OK} all strategies DSR ≥ {min_dsr}")


@app.command()
def tearsheet(
    module_id: str = typer.Argument(..., help="Strategy module, e.g. strat-garch-breakout."),
    out: Path = typer.Option(None, "-o", "--out", help="Output file (default .qsp/reports/<module>.html)."),
    as_of: str = typer.Option(None, help="Time travel: only results/data known at this date."),
    cost_bps: float = typer.Option(None, help="Transaction costs per unit turnover."),
    aum: float = typer.Option(0.0, help="Capital in dollars for square-root market impact."),
    data_mode: str = typer.Option("current", help="current | any | <mode>"),
    with_json: bool = typer.Option(False, "--json", help="Also write the KPI JSON and run manifest next to it."),
) -> None:
    """Self-contained HTML tearsheet: scorecard, walk-forward, PBO, capacity, verdict, provenance."""
    c = cfg()
    params: dict[str, Any] = {
        "cost_bps": cost_bps if cost_bps is not None else c.compare_defaults().get("cost_bps", 10),
        "aum": aum,
        "data_mode": data_mode,
    }
    if as_of:
        params["as_of"] = as_of
    api = Api(c)
    r = api.call("GET", f"/api/data/v1/tearsheet/{module_id}", params=params)
    if r.status_code >= 400:
        die(f"tearsheet failed: {r.status_code} {r.text}")
    target = out or c.root / ".qsp" / "reports" / f"{module_id}.html"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(r.text, encoding="utf-8")
    console.print(f"{OK} tearsheet → {target}")
    if with_json:
        doc = api.call("GET", f"/api/data/v1/evaluation/{module_id}", params=params)
        if doc.status_code >= 400:
            die(f"evaluation failed: {doc.text}")
        body = doc.json()
        body.pop("series", None)  # the curves are in the HTML; the JSON keeps the numbers
        target.with_suffix(".json").write_text(json.dumps(body, indent=2), encoding="utf-8")
        v = body["verdict"]
        console.print(f"{OK} KPI JSON → {target.with_suffix('.json')} · decision [bold]{v['decision']}[/bold]")


@app.command()
def trials(module_id: str = typer.Argument(..., help="Strategy module.")) -> None:
    """Trial ledger of a strategy: configurations evaluated (the DSR's N) and the hash-chain check."""
    r = Api(cfg()).call("GET", f"/api/data/v1/trials/{module_id}")
    if r.status_code >= 400:
        die(f"trials failed: {r.text}")
    d = r.json()
    console.print(
        f"{OK if d['intact'] else FAIL} {module_id}: N = {d['n_trials']} "
        f"({d['distinct_configs']} configurations evaluated, {d['declared']} declared) · "
        f"{d['evaluations']} evaluations · chain {'intact' if d['intact'] else 'BROKEN'} · head {d['head'][:12]}"
    )
    raise typer.Exit(0 if d["intact"] else 1)


def calibrate_impl(api: Api, n: int = 400) -> dict[str, Any]:
    with console.status(f"calibrating PSR/DSR on {n} null strategies …"):
        r = api.call("POST", "/api/data/v1/stats/calibrate", json={"n": n})
    r.raise_for_status()
    res = r.json()
    lo, hi = res["band"]
    console.print(
        f"{OK if lo <= res['null_green_rate'] <= hi else FAIL} false-positive rate on noise "
        f"{res['null_green_rate']:.1%} (band {lo:.1%}–{hi:.1%})"
    )
    console.print(
        f"{OK} best-of-{res['best_of']} nulls 'significant': {res['best_of_green_uncorrected']:.0%} "
        f"uncorrected → {res['best_of_green_dsr']:.1%} with Deflated Sharpe"
    )
    console.print(
        f"{OK if res['power'] >= 0.95 else FAIL} power at true Sharpe {res['strong_signal_sr']}: {res['power']:.0%}"
    )
    return res


@app.command()
def calibrate(n: int = typer.Option(400, help="Null strategies per experiment.")) -> None:
    """Statistics self-test: false-positive rate, selection bias, power."""
    res = calibrate_impl(Api(cfg()), n)
    raise typer.Exit(0 if res["passed"] else 1)


@app.command()
def status() -> None:
    """Mode, snapshot, modules, last pipeline."""
    c = cfg()
    api = Api(c)
    if not api.up():
        die("platform is not running – qsp up")
    st = api.get("/api/data/v1/state")
    snap = st["replay_snapshot"] if st["mode"] == "replay" else st["active_snapshots"].get(st["mode"])
    console.print(
        f"mode [bold]{st['mode']}[/bold] · seed {st['rng_seed']} · snapshot {snap[:12] if snap else '–'} "
        f"· adapter {c.runtime_state().get('adapter', '?')} · http://localhost:{c.web_port}"
    )
    module_list()


# ======================================================================================================
# env & backfill (M11.5, Gate G15)
# ======================================================================================================


def _upsert_dotenv(path: Path, updates: dict[str, str], base_example: Path | None = None) -> None:
    """Safely update selected KEY=VALUE lines in git-ignored .env without clobbering existing secrets."""
    if path.is_file():
        lines = path.read_text(encoding="utf-8").splitlines()
    elif base_example is not None and base_example.is_file():
        lines = base_example.read_text(encoding="utf-8").splitlines()
    else:
        lines = []
    remaining = dict(updates)
    out: list[str] = []
    for ln in lines:
        stripped = ln.strip()
        matched_key: str | None = None
        if stripped and not stripped.startswith("#") and "=" in stripped:
            k = stripped.split("=", 1)[0].strip()
            if k in remaining:
                matched_key = k
        elif stripped.startswith("#") and "=" in stripped:
            cand = stripped.lstrip("#").strip().split("=", 1)[0].strip()
            if cand in remaining:
                matched_key = cand
        if matched_key is not None:
            out.append(f"{matched_key}={remaining.pop(matched_key)}")
        else:
            out.append(ln)
    if remaining:
        out.append("")
        for k, v in remaining.items():
            out.append(f"{k}={v}")
    path.write_text("\n".join(out).rstrip() + "\n", encoding="utf-8")


def _print_env_status_table(c: Config) -> None:
    env = c.compose_env()
    t = Table(title="qsp env status (masked — secret/contact values never printed)")
    t.add_column("subsystem")
    t.add_column("key")
    t.add_column("state")
    t.add_column("effective behavior")
    has_contact = bool(env.get("QSP_HTTP_CONTACT"))
    has_fred = bool(env.get("FRED_API_KEY"))
    llm_url = (env.get("QSP_LLM_BASE_URL") or "mock://").strip()
    has_llm_key = bool(env.get("QSP_LLM_API_KEY"))
    is_local_llm = any(h in llm_url.lower() for h in ("localhost", "127.0.0.1", "host.docker.internal"))
    t.add_row(
        "wikipedia & news-flow",
        "QSP_HTTP_CONTACT",
        "[green]set[/green]" if has_contact else "[yellow]empty[/yellow]",
        "Wikimedia + SEC EDGAR enabled" if has_contact else "RSS-only / fixture fallback",
    )
    t.add_row(
        "yahoo universe",
        "QSP_YAHOO_SYMBOLS",
        env.get("QSP_YAHOO_SYMBOLS") or "default (15)",
        f"incremental={env.get('QSP_YAHOO_INCREMENTAL') or 'auto'} · workers={env.get('QSP_YAHOO_WORKERS') or 'auto'}",
    )
    t.add_row(
        "fred",
        "FRED_API_KEY",
        "[green]set[/green]" if has_fred else "[dim]empty[/dim]",
        "FRED DTB3 via Docker secret" if has_fred else "US Treasury TBILL13W fallback",
    )
    llm_state = (
        "[dim]mock://[/dim]"
        if llm_url.startswith("mock://")
        else "[green]local ollama[/green]"
        if is_local_llm
        else "[green]key set[/green]"
        if has_llm_key
        else "[yellow]no key[/yellow]"
    )
    llm_eff = (
        "deterministic offline catalog"
        if llm_url.startswith("mock://")
        else f"local Ollama ({env.get('QSP_LLM_MODEL') or 'configured'}) w/ mock fallback"
        if is_local_llm
        else f"remote OpenAI-compatible ({env.get('QSP_LLM_MODEL') or 'configured'}, "
        f"effort={env.get('QSP_LLM_REASONING_EFFORT') or 'low'})"
        if has_llm_key
        else "mock:// fallback (no key)"
    )
    t.add_row("rnd-alpha-lab", "QSP_LLM_*", llm_state, llm_eff)
    t.add_row(
        "https overlay",
        "HTTPS_PORT",
        str(c.https_port),
        f"https://127.0.0.1:{c.https_port} (deploy/overlays/docker-compose.https.yml)",
    )
    console.print(t)


@env_app.command("init")
def env_init(
    contact: str = typer.Option("", "--contact", help="HTTP User-Agent contact (URL or email) for Wikimedia/SEC."),
    sp500: bool = typer.Option(False, "--sp500", help="Configure S&P-500 Yahoo & Wikipedia presets."),
    ollama: bool = typer.Option(False, "--ollama", help="Configure local Ollama endpoint for rnd-alpha-lab."),
    ollama_model: str = typer.Option("qwen2.5-coder:7b", "--ollama-model", help="Ollama model tag."),
    force: bool = typer.Option(False, "--force", help="Overwrite existing .env from .env.example first."),
) -> None:
    """Create or update the git-ignored local .env file with masked confirmation."""
    c = cfg()
    env_path = c.root / ".env"
    example_path = c.root / ".env.example"
    if force and example_path.is_file():
        env_path.write_text(example_path.read_text(encoding="utf-8"), encoding="utf-8")
    updates: dict[str, str] = {}
    if contact.strip():
        updates["QSP_HTTP_CONTACT"] = contact.strip()
    if sp500:
        updates["QSP_YAHOO_SYMBOLS"] = "sp500"
        updates["QSP_YAHOO_INCREMENTAL"] = "auto"
        updates["QSP_YAHOO_WORKERS"] = "auto"
        updates["QSP_WIKIPEDIA_SYMBOLS"] = "all"
    if ollama:
        updates["QSP_LLM_BASE_URL"] = "http://host.docker.internal:11434/v1"
        updates["QSP_LLM_MODEL"] = ollama_model.strip()
    _upsert_dotenv(env_path, updates, base_example=example_path)
    console.print(f"{OK} updated git-ignored .env (values masked)")
    _print_env_status_table(c)


@env_app.command("status")
def env_status() -> None:
    """Show masked .env readiness for online sources, LLM, and HTTPS overlay."""
    _print_env_status_table(cfg())


@app.command()
def backfill(
    symbols: str = typer.Option("sp500", "--symbols", help="Universe preset (sp500|sp100) or CSV symbol list."),
    include_wikipedia: bool = typer.Option(False, "--include-wikipedia", help="Also refresh wikipedia PIT/pageviews."),
    wait: bool = typer.Option(True, "--wait/--no-wait", help="Poll until the backfill pipeline finishes."),
    restore_mode: bool = typer.Option(
        True, "--restore-mode/--keep-hybrid", help="Restore the previous data mode after waiting."
    ),
    keep_modules: bool = typer.Option(
        False, "--keep-modules", help="Keep temporarily started source modules running after waiting."
    ),
    no_build: bool = typer.Option(False, "--no-build", help="Skip image builds when starting source modules."),
) -> None:
    """Run an incremental cached equity backfill into qsp_datastore (zero raw data in Git)."""
    c = cfg()
    api = Api(c)
    if not api.up():
        die("platform is not running – qsp up")
    dotenv_updates = {
        "QSP_YAHOO_SYMBOLS": symbols,
        "QSP_YAHOO_INCREMENTAL": "auto",
        "QSP_YAHOO_WORKERS": "auto",
    }
    if include_wikipedia and symbols.strip().lower() == "sp500":
        dotenv_updates["QSP_WIKIPEDIA_SYMBOLS"] = "all"
    _upsert_dotenv(c.root / ".env", dotenv_updates, base_example=c.root / ".env.example")

    adapter = rt.adapter_for(c)
    enabled_set = set(c.enabled())
    target_mods = ["yahoo"] + (["wikipedia"] if include_wikipedia else [])
    prev_state = api.get("/api/data/v1/state")
    prev_mode = str(prev_state["mode"])
    prev_routing = dict(prev_state.get("routing") or {})
    prev_replay = prev_state.get("replay_snapshot")

    for mid in target_mods:
        m = c.module(mid)
        # Always invoke module_up so Docker Compose recreates the container if .env changed.
        adapter.module_up(m, build=not no_build, wait=False)
        if rt.wait_until(lambda m=m: api.registered(m.module_id), 45.0) is None:
            die(f"{mid} did not register within 45s")

    try:
        if prev_mode != "online":
            # Route only the targeted backfill sources; leave all other capabilities on simulator.
            backfill_routing = {"equities.us.ohlcv": "yahoo"}
            if include_wikipedia:
                backfill_routing["equities.us.universe"] = "wikipedia"
                backfill_routing["alt.attention.pageviews"] = "wikipedia"
            rm = api.call(
                "PUT",
                "/api/data/v1/state/mode",
                json={"mode": "hybrid", "rng_seed": c.seed, "routing": backfill_routing},
            )
            if rm.status_code >= 400:
                die(f"cannot switch to hybrid mode for backfill: {rm.text}")

        # Non-empty sentinel list refreshes sources and commits the snapshot without re-running all strategies.
        r = api.call(
            "POST",
            "/api/control/v1/pipeline/run",
            json={"modules": ["__backfill_only__"], "refresh": True},
            timeout=600.0,
        )
        if r.status_code >= 400:
            die(f"backfill trigger failed: {r.text}")
        pid = r.json()["pipeline_id"]
        console.print(f"{OK} incremental backfill pipeline {pid[:12]} started (symbols={symbols})")
        if not wait:
            return

        deadline = time.monotonic() + 1800.0
        pipe: dict[str, Any] = {}
        while time.monotonic() < deadline:
            time.sleep(2.0)
            pr = api.call("GET", f"/api/control/v1/pipeline/{pid}", timeout=30.0)
            if pr.status_code >= 400:
                die(f"backfill poll failed: {pr.status_code} {pr.text}")
            pipe = pr.json()
            if pipe.get("status") != "running":
                break
        else:
            die(f"backfill pipeline {pid[:12]} timed out after 1800s")

        if pipe.get("status") != "succeeded":
            die(f"backfill pipeline {pid[:12]} failed: {pipe.get('error') or pipe.get('steps')}")

        snap = str(pipe.get("snapshot_hash") or "")
        console.print(f"{OK} backfill committed snapshot {snap[:12]} ({pipe.get('data_mode')})")
        for step in pipe.get("steps") or []:
            if step.get("step") in ("refresh", "refresh_failed"):
                res_obj = step.get("result") or {}
                console.print(
                    f"  · {step.get('module_id')}: {step.get('step')} "
                    f"pushed={res_obj.get('pushed', {})} "
                    f"errors={res_obj.get('failed') or res_obj.get('errors') or step.get('error') or {}}"
                )
    finally:
        if wait:
            if restore_mode and prev_mode != "online":
                payload: dict[str, Any] = {"mode": prev_mode, "routing": prev_routing}
                if prev_mode == "replay":
                    payload["snapshot_hash"] = prev_replay
                else:
                    payload["rng_seed"] = c.seed
                api.call("PUT", "/api/data/v1/state/mode", json=payload)
            if not keep_modules:
                for mid in target_mods:
                    if mid not in enabled_set:
                        adapter.module_down(c.module(mid))


@shadow_app.command("record")
def shadow_record(
    module_id: str = typer.Option("allocator", "--module", help="Source module providing strategy weights."),
    as_of: str = typer.Option(None, "--as-of", help="Causal as_of timestamp (defaults to active snapshot head)."),
    journal_dir: Path = typer.Option(Path(".qsp/shadow"), "--dir", help="Local gitignored shadow journal dir."),
) -> None:
    """Append current [online] target weights + snapshot Merkle hash to the local hash-chained shadow journal."""
    from qsp_core.shadow import ShadowJournal

    c = cfg()
    api = Api(c)
    ctx = api.get("/api/control/v1/context")
    eff_as_of = as_of or ctx.get("as_of") or datetime.now(UTC).isoformat()
    snap = str(ctx.get("snapshot_hash") or "unknown")
    merkle = snap
    if snap and snap != "unknown":
        sm_r = api.call("GET", f"/api/data/v1/snapshots/{snap}")
        if sm_r.status_code == 200:
            merkle = str(sm_r.json().get("merkle_root") or snap)
    weights: dict[str, float] = {}
    ev_r = api.call("GET", f"/api/data/v1/evaluation/{module_id}", params={"as_of": eff_as_of})
    if ev_r.status_code == 200:
        diag = ev_r.json().get("diagnostics") or {}
        if isinstance(diag.get("last_weights"), dict):
            weights = {str(k): float(v) for k, v in diag["last_weights"].items()}
        elif isinstance(diag.get("last_risk_contributions"), dict):
            weights = {str(k): float(v) for k, v in diag["last_risk_contributions"].items()}
    j = ShadowJournal(c.root / journal_dir if not journal_dir.is_absolute() else journal_dir)
    entry = j.record(
        as_of=eff_as_of,
        data_mode=str(ctx.get("mode") or "simulated"),
        snapshot_hash=snap,
        merkle_root=merkle,
        weights=weights,
        source_module=module_id,
    )
    if journal_dir == Path(".qsp/shadow"):
        with contextlib.suppress(Exception):
            api.call("POST", "/api/data/v1/ops/shadow/record", json={"as_of": eff_as_of})
    console.print(
        f"{OK} shadow seq={entry['seq']} recorded · as_of={eff_as_of} · mode={entry['data_mode']} · "
        f"l1_drift={entry['l1_drift']:.4f} · cusum={entry['cusum_stat']:.4f} "
        f"({'ALARM' if entry['cusum_alarm'] else 'ok'}) · head={entry['entry_sha256'][:12]}"
    )


@shadow_app.command("status")
def shadow_status(
    journal_dir: Path = typer.Option(Path(".qsp/shadow"), "--dir", help="Local gitignored shadow journal dir."),
) -> None:
    """Verify SHA-256 hash chain integrity and print latest Forward Paper Shadow Journal status."""
    from qsp_core.shadow import ShadowJournal

    c = cfg()
    j = ShadowJournal(c.root / journal_dir if not journal_dir.is_absolute() else journal_dir)
    st = j.verify_and_status()
    mark = OK if st["chain_intact"] else FAIL
    console.print(
        f"{mark} shadow journal entries={st['entries']} · chain_intact={st['chain_intact']} · "
        f"head={str(st['head_sha256'] or 'none')[:12]} · broker_connected=False"
    )
    if st["latest"]:
        lat = st["latest"]
        console.print(
            f"  latest seq={lat['seq']} as_of={lat['as_of']} mode={lat['data_mode']} "
            f"l1_drift={lat['l1_drift']:.4f} cusum_alarm={lat['cusum_alarm']}"
        )


@app.command("dossier")
def dossier_cmd(
    out: Path = typer.Option(Path(".qsp/dossier.html"), "--out", help="Output path for static HTML dossier."),
    as_of: str = typer.Option(None, "--as-of", help="Optional causal as_of timestamp."),
) -> None:
    """Export 1-click static single-file HTML Investment Committee Dossier (demo_main, zero scripts)."""
    c = cfg()
    api = Api(c)
    params = {"as_of": as_of} if as_of else {}
    r = api.call("GET", "/api/data/v1/dossier", params=params, timeout=60.0)
    if r.status_code >= 400:
        die(f"dossier failed: {r.status_code} {r.text}")
    target = out if out.is_absolute() else (c.root / out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(r.text, encoding="utf-8")
    console.print(f"{OK} wrote static HTML dossier ({len(r.text):,} bytes, 0 <script>) → {target}")


@parity_app.command("check")
def parity_check(
    journal_dir: Path = typer.Option(Path(".qsp/shadow"), "--dir", help="Local gitignored shadow journal dir."),
    tol: float = typer.Option(1e-12, "--tol", help="Maximum allowed weight L-infinity discrepancy."),
) -> None:
    """Compare latest Shadow Journal entry against active snapshot evaluation (target max_diff <= 1e-12)."""
    from qsp_core.parity import check_replay_parity
    from qsp_core.shadow import ShadowJournal

    c = cfg()
    j = ShadowJournal(c.root / journal_dir if not journal_dir.is_absolute() else journal_dir)
    st = j.verify_and_status()
    if not st["latest"]:
        die("shadow journal is empty – run `qsp shadow record` first")
    lat = st["latest"]
    api = Api(c)
    ev_r = api.call(
        "GET",
        f"/api/data/v1/evaluation/{lat['source_module']}",
        params={"as_of": lat["as_of"]},
        timeout=60.0,
    )
    replay_w: dict[str, float] = {}
    if ev_r.status_code == 200:
        diag = ev_r.json().get("diagnostics") or {}
        if isinstance(diag.get("last_weights"), dict):
            replay_w = {str(k): float(v) for k, v in diag["last_weights"].items()}
        elif isinstance(diag.get("last_risk_contributions"), dict):
            replay_w = {str(k): float(v) for k, v in diag["last_risk_contributions"].items()}
    res = check_replay_parity(lat, replay_w, tol=tol)
    mark = OK if res["passed"] else WARN
    console.print(
        f"{mark} parity status={res['status']} · max_abs_diff={res['max_abs_diff']:.3e} · tol={tol:.1e} · "
        f"as_of={res['as_of']}"
    )
    if not res["passed"]:
        raise typer.Exit(1)


@app.command("collect")
def collect_cmd(
    once: bool = typer.Option(True, "--once", help="Run one idempotent forward compact cycle on the active snapshot."),
) -> None:
    """Idempotent forward snapshot compaction & Merkle verification (M11.10, Gate G20)."""
    if not once:
        die("only --once mode is supported in local CLI runs")
    c = cfg()
    api = Api(c)
    r = api.call("POST", "/api/data/v1/snapshots/compact", timeout=120.0)
    if r.status_code >= 400:
        die(f"collect/compact failed: {r.status_code} {r.text}")
    doc = r.json()
    console.print(
        f"{OK} compacted snapshot {str(doc.get('snapshot_hash') or '')[:12]} · "
        f"deduped={doc.get('total_deduped', 0)} rows · capabilities={len(doc.get('capabilities') or {})}"
    )


@app.command("daily-run")
def daily_run_cmd(
    skip_collect: bool = typer.Option(False, "--skip-collect", help="Skip snapshot compaction step."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON summary."),
    journal_dir: Path = typer.Option(Path(".qsp/shadow"), "--dir", help="Local gitignored shadow journal dir."),
    tol: float = typer.Option(1e-12, "--tol", help="Parity L-infinity tolerance."),
) -> None:
    """Idempotent daily operator workflow: compact -> daily-check -> shadow record -> parity check."""
    from qsp_core.parity import check_replay_parity
    from qsp_core.shadow import ShadowJournal

    c = cfg()
    api = Api(c)
    compact_info: dict[str, Any] = {"skipped": skip_collect}
    if not skip_collect:
        comp_r = api.call("POST", "/api/data/v1/snapshots/compact", timeout=120.0)
        if comp_r.status_code < 400:
            cd = comp_r.json()
            compact_info = {
                "skipped": False,
                "snapshot_hash": cd.get("snapshot_hash"),
                "total_deduped": cd.get("total_deduped", 0),
            }
        else:
            compact_info = {"skipped": False, "status_code": comp_r.status_code, "note": "kept active snapshot"}

    dc = api.get("/api/data/v1/ops/daily-check")
    ctx = api.get("/api/control/v1/context")
    eff_as_of = str(ctx.get("as_of") or dc.get("max_event_time") or datetime.now(UTC).isoformat())
    snap = str(ctx.get("snapshot_hash") or dc.get("active_snapshot") or "unknown")
    merkle = snap
    if snap and snap != "unknown":
        sm_r = api.call("GET", f"/api/data/v1/snapshots/{snap}")
        if sm_r.status_code == 200:
            merkle = str(sm_r.json().get("merkle_root") or snap)

    weights: dict[str, float] = {}
    ev_r = api.call("GET", "/api/data/v1/evaluation/allocator", params={"as_of": eff_as_of}, timeout=60.0)
    if ev_r.status_code == 200:
        diag = ev_r.json().get("diagnostics") or {}
        if isinstance(diag.get("last_weights"), dict):
            weights = {str(k): float(v) for k, v in diag["last_weights"].items()}
        elif isinstance(diag.get("last_risk_contributions"), dict):
            weights = {str(k): float(v) for k, v in diag["last_risk_contributions"].items()}

    j = ShadowJournal(c.root / journal_dir if not journal_dir.is_absolute() else journal_dir)
    entry = j.record(
        as_of=eff_as_of,
        data_mode=str(ctx.get("mode") or dc.get("mode") or "simulated"),
        snapshot_hash=snap,
        merkle_root=merkle,
        weights=weights,
        source_module="allocator",
    )
    if journal_dir == Path(".qsp/shadow"):
        with contextlib.suppress(Exception):
            api.call("POST", "/api/data/v1/ops/shadow/record", json={"as_of": eff_as_of})

    parity_res = check_replay_parity(entry, weights, tol=tol)
    overall_ok = bool(dc.get("merkle_ok") and dc.get("ledgers_intact") and parity_res["passed"])
    summary = {
        "ok": overall_ok,
        "mode": dc.get("mode"),
        "snapshot_hash": snap,
        "compact": compact_info,
        "daily_check_status": dc.get("status"),
        "merkle_ok": dc.get("merkle_ok"),
        "ledgers_intact": dc.get("ledgers_intact"),
        "veto_count": dc.get("veto_count", 0),
        "shadow_seq": entry["seq"],
        "shadow_cusum_alarm": bool(entry["cusum_alarm"]),
        "parity_status": parity_res["status"],
        "parity_max_abs_diff": parity_res["max_abs_diff"],
        "headline": (dc.get("operator_digest") or {}).get("headline") or "",
    }
    if as_json:
        console.print(json.dumps(summary, indent=2))
    else:
        mark = OK if overall_ok else WARN
        console.print(
            f"{mark} daily-run · mode={summary['mode']} · snap={snap[:12]} · "
            f"merkle={summary['merkle_ok']} · ledgers={summary['ledgers_intact']} · "
            f"shadow=#{summary['shadow_seq']} · parity={summary['parity_status']} "
            f"({summary['parity_max_abs_diff']:.3e}) · vetoes={summary['veto_count']}"
        )
        if summary["headline"]:
            console.print(f"  {summary['headline']}")
    if not overall_ok:
        raise typer.Exit(1)


@mutate_app.command("status")
def mutate_status() -> None:
    """Show the deterministic zero-LLM structural mutation campaign table."""
    c = cfg()
    api = Api(c)
    doc = api.get("/api/data/v1/mutations/campaign")
    s = doc.get("summary") or {}
    console.print(
        f"{OK} Mutations: total={s.get('total', 0)} · max_gen=G{s.get('max_generation', 1)} · "
        f"upgrades={s.get('champion_upgrades', 0)} · "
        f"offspring={s.get('orthogonal_offspring', 0)} · rejected={s.get('rejected_mutants', 0)} "
        f"(fragile peaks={s.get('fragile_peaks_caught', 0)}) · app_llm_calls={doc.get('app_llm_calls', 0)}"
    )
    t = Table(title="Structural Mutation Campaign (0 App-LLM Calls · G1–G4)")
    for col in ("Gen", "ID", "Parent", "Operator", "Path", "Parent SR", "Mut Net/AT SR", "TO Saved", "Δk", "Plateau"):
        t.add_column(col)
    for e in doc.get("entries") or []:
        pm = e.get("parent_metrics") or {}
        mm = e.get("mutant_metrics") or {}
        pl = e.get("plateau") or {}
        p_sr = f"{pm['net_sharpe']:+.2f}" if pm.get("net_sharpe") is not None else "n/a"
        m_sr = f"{mm['net_sharpe']:+.2f}" if mm.get("net_sharpe") is not None else "n/a"
        at_sr = f"{mm['after_tax_sharpe']:+.2f}" if mm.get("after_tax_sharpe") is not None else "n/a"
        cls_txt = str(e.get("classification") or "")
        cls_col = (
            f"[green]{cls_txt}[/green]"
            if cls_txt in ("CHAMPION_UPGRADE", "ORTHOGONAL_OFFSPRING")
            else f"[yellow]{cls_txt}[/yellow]"
        )
        t.add_row(
            f"G{e.get('generation', 1)}",
            str(e.get("mutation_id") or ""),
            str(e.get("parent_id") or ""),
            str(e.get("operator_badge") or e.get("operator_id") or ""),
            cls_col,
            p_sr,
            f"{m_sr} / {at_sr}",
            f"{e.get('turnover_saved_pct', 0):.1f}%",
            f"{e.get('delta_params', 0):+d}",
            f"{pl.get('plateau_stability_score', 0):.3f}",
        )
    console.print(t)


@mutate_app.command("run")
def mutate_run(
    parent: str = typer.Option(..., "--parent", help="Parent strategy module_id or prior G1-G3 mutation_id."),
    op: str = typer.Option(..., "--op", help="Operator ID (e.g. OP_DSP_FILTER_SWAP or OP_CROSSOVER_BLEND)."),
    cost_bps: float = typer.Option(10.0, "--cost-bps", help="Linear cost bps for evaluation."),
    parent_b: str | None = typer.Option(None, "--parent-b", help="Optional second parent for OP_CROSSOVER_BLEND."),
) -> None:
    """Run one deterministic zero-LLM mutation operator against the active snapshot."""
    c = cfg()
    api = Api(c)
    payload: dict[str, Any] = {"parent_id": parent, "operator_id": op, "cost_bps": cost_bps}
    if parent_b:
        payload["parent_b_id"] = parent_b
    r = api.call(
        "POST",
        "/api/data/v1/mutations/run",
        json=payload,
        timeout=120.0,
    )
    if r.status_code >= 400:
        die(f"mutate run failed: {r.status_code} {r.text}")
    doc = r.json()
    e = doc.get("entry") or {}
    mm = e.get("mutant_metrics") or {}
    pl = e.get("plateau") or {}
    console.print(
        f"{OK} {e.get('mutation_id')} · {e.get('classification')} ({e.get('classification_reason')}) · "
        f"Net SR={mm.get('net_sharpe')} · DE-Tax SR={mm.get('after_tax_sharpe')} · "
        f"Plateau={pl.get('plateau_stability_score')} · app_llm_calls={doc.get('app_llm_calls', 0)}"
    )


def main() -> None:
    try:
        app()
    except rt.DockerError as exc:
        console.print(f"{FAIL} {exc}")
        sys.exit(1)
    except httpx.ConnectError:
        console.print(f"{FAIL} platform not reachable – is it running? (qsp up)")
        sys.exit(1)
