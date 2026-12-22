"""Static module conformance: manifest ↔ compose file ↔ the zero-trust invariants of PLAN 3.6.

One implementation, used by ``qsp module add`` (refuses a non-conforming module), ``qsp doctor``, the pytest
conformance suite and the CI matrix – so a new module is checked by exactly the rules the platform runs on.
The live half (health, manifest, metrics answered at runtime) is checked by the control-plane after every
registration and shown in the topology map.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError
from qsp_core.contract import ALLOWED_NETWORKS, CONTRACT_VERSION, ModuleManifest, egress_allows

PLATFORM_NETWORKS = {"qsp_edge", "qsp_compute", "qsp_ingest", "qsp_egress"}
CORE_ONLY_VOLUMES = {"qsp_datastore"}
DOCKER_SOCKET = "docker.sock"


def _service_networks(svc: dict[str, Any]) -> set[str]:
    nets = svc.get("networks") or []
    return set(nets) if isinstance(nets, list) else set(nets.keys())


def hardening_issues(name: str, svc: dict[str, Any]) -> list[str]:
    """Invariant 6 (and 1, 4): limits, healthcheck, non-root, read-only root fs, no capabilities, no socket."""
    issues: list[str] = []
    need = {
        "read_only": svc.get("read_only") is True,
        "cap_drop: [ALL]": svc.get("cap_drop") == ["ALL"],
        "no-new-privileges": "no-new-privileges:true" in (svc.get("security_opt") or []),
        "cpus": svc.get("cpus") is not None,
        "mem_limit": svc.get("mem_limit") is not None,
        "pids_limit": svc.get("pids_limit") is not None,
        "healthcheck": bool((svc.get("healthcheck") or {}).get("test")),
        "stop_grace_period": svc.get("stop_grace_period") is not None,
        "logging limits": bool((svc.get("logging") or {}).get("options")),
    }
    issues += [f"{name}: missing {k}" for k, ok in need.items() if not ok]
    user = str(svc.get("user", ""))
    if not user or user.split(":")[0] in ("0", "root"):
        issues.append(f"{name}: must run as an explicit non-root user (user: uid:gid)")
    if svc.get("privileged"):
        issues.append(f"{name}: privileged containers are forbidden")
    if svc.get("network_mode") == "host" or svc.get("pid") == "host":
        issues.append(f"{name}: host network/pid namespaces are forbidden")
    for v in svc.get("volumes") or []:
        src = v.split(":")[0] if isinstance(v, str) else str(v.get("source", ""))
        if DOCKER_SOCKET in src:
            issues.append(f"{name}: mounts the Docker socket (root on the host) – forbidden")
    return issues


def module_issues(module_dir: Path, repo_root: Path) -> list[str]:
    """All conformance violations of one module directory (empty list = conforming)."""
    issues: list[str] = []
    mpath, cpath = module_dir / "module.manifest.json", module_dir / "docker-compose.yml"
    for p in (mpath, cpath):
        if not p.is_file():
            return [f"missing {p.name}"]
    try:
        m = ModuleManifest.model_validate(json.loads(mpath.read_text(encoding="utf-8")))
    except (ValidationError, json.JSONDecodeError) as exc:
        return [f"manifest invalid: {exc}"]
    if m.contract not in ("1.2", CONTRACT_VERSION):
        issues.append(f"manifest contract {m.contract} – modules in the repository use 1.2 or {CONTRACT_VERSION}")
    if m.topology is None:
        return [*issues, "manifest has no topology block (mandatory for modules in the repository)"]
    t = m.topology
    if "qsp_egress" in t.networks and m.egress is None:
        issues.append("module joins qsp_egress without egress.allow (contract 1.2, E19)")
    if m.egress is not None:
        index = module_dir / "tests" / "fixtures" / "index.json"
        if index.is_file():  # the offline fixtures must not exercise hosts the module may not reach
            hosts = {r.get("host") for r in json.loads(index.read_text(encoding="utf-8"))}
            outside = sorted(h for h in hosts if h and not egress_allows(m.egress.allow, h))
            if outside:
                issues.append(f"fixtures use hosts outside egress.allow: {outside}")
    spec = yaml.safe_load(cpath.read_text(encoding="utf-8")) or {}
    if spec.get("name") != t.compose_project:
        issues.append(f"compose project name {spec.get('name')!r} != topology.compose_project {t.compose_project!r}")

    # top-level networks: platform networks external by fixed name, or the module's private DB pair network
    top = spec.get("networks") or {}
    for key, net in top.items():
        net = net or {}
        if key in PLATFORM_NETWORKS:
            if not (net.get("external") and net.get("name") == key):
                issues.append(f"network {key} must be declared external with name {key}")
        elif key == f"qsp_db_{m.module_id}":
            if not net.get("internal"):
                issues.append(f"{key} must be internal (invariant 10)")
        else:
            issues.append(f"unknown network {key} (only platform networks or qsp_db_{m.module_id})")
    for vol in (spec.get("volumes") or {}).values():
        if (vol or {}).get("name") in CORE_ONLY_VOLUMES:
            issues.append("only the data-hub may mount qsp_datastore (invariant 4)")

    services: dict[str, dict[str, Any]] = spec.get("services") or {}
    declared = {c.name: c for c in t.containers}
    seen: set[str] = set()
    used_platform: set[str] = set()
    for sname, svc in services.items():
        cname = svc.get("container_name")
        if not cname:
            issues.append(f"{sname}: container_name required (the topology map identifies containers by name)")
            continue
        seen.add(cname)
        c = declared.get(cname)
        if c is None:
            issues.append(f"{sname}: container {cname} not declared in topology.containers")
            continue
        nets = _service_networks(svc)
        platform = nets & PLATFORM_NETWORKS
        used_platform |= platform
        if c.role == "sandbox":
            if svc.get("network_mode") != "none" or nets:
                issues.append(f"{sname}: sandbox containers need network_mode: none and no networks")
        elif platform != set(c.networks):
            issues.append(f"{sname}: networks {sorted(platform)} != declared {sorted(c.networks)} (invariant 12)")
        forbidden = platform - ALLOWED_NETWORKS[m.kind]
        if forbidden:
            issues.append(f"{sname}: a {m.kind} module may not join {sorted(forbidden)} (invariants 2/3)")
        if c.role == "main" and svc.get("hostname") != m.module_id:
            issues.append(f"{sname}: the main container's hostname must be the module_id (DNS name, gateway route)")
        if svc.get("ports"):
            issues.append(f"{sname}: publishes ports – only the gateway may (invariant 1)")
        for v in svc.get("volumes") or []:
            src = v.split(":")[0] if isinstance(v, str) else str(v.get("source", ""))
            if src in CORE_ONLY_VOLUMES:
                issues.append(f"{sname}: mounts qsp_datastore (invariant 4)")
        labels = svc.get("labels") or {}
        if labels.get("io.qsp.module_id") != m.module_id:
            issues.append(f"{sname}: label io.qsp.module_id must be {m.module_id}")
        build = svc.get("build")
        if build:
            dockerfile = repo_root / build.get("dockerfile", "Dockerfile")
            if not dockerfile.is_file():
                issues.append(f"{sname}: Dockerfile {build.get('dockerfile')} not found")
        issues += hardening_issues(sname, svc)
    missing = set(declared) - seen
    if missing:
        issues.append(f"topology.containers without compose service: {sorted(missing)}")
    if used_platform != set(t.networks):
        issues.append(f"topology.networks {sorted(t.networks)} != compose networks {sorted(used_platform)}")
    return issues


def core_issues(core_compose: Path) -> list[str]:
    """Invariants 1, 4 and 6 for the platform core."""
    spec = yaml.safe_load(core_compose.read_text(encoding="utf-8"))
    issues: list[str] = []
    for name, svc in spec["services"].items():
        if svc.get("profiles"):
            continue
        issues += hardening_issues(name, svc)
        if svc.get("ports") and name != "gateway":
            issues.append(f"{name}: only the gateway publishes a host port (invariant 1)")
        for p in svc.get("ports") or []:
            if not str(p).startswith("127.0.0.1:"):
                issues.append(f"{name}: host port must bind to 127.0.0.1 ({p})")
        for v in svc.get("volumes") or []:
            if str(v).split(":")[0] in CORE_ONLY_VOLUMES and name != "data-hub":
                issues.append(f"{name}: only the data-hub mounts qsp_datastore (invariant 4)")
    nets = spec["networks"]
    for n in ("qsp_compute", "qsp_ingest"):
        if not nets[n].get("internal"):
            issues.append(f"{n} must be internal (no internet)")
    if nets["qsp_edge"].get("internal"):
        issues.append("qsp_edge must not be internal (Docker publishes ports only from non-internal networks)")
    return issues
