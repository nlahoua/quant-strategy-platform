"""Runtime adapters.

* ``projects`` (primary): the core and every module are separate compose projects on shared external
  networks – a module's lifecycle never touches anything else.
* ``include`` (fallback): one rendered compose project with a profile per module, for hosts where
  cross-project networking misbehaves. Same images, same networks, same behaviour.
"""

from __future__ import annotations

import os
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

import yaml

from .config import Config, ModuleDef

CORE_COMPOSE = Path("deploy/core/docker-compose.yml")
FALLBACK_COMPOSE = Path("deploy/fallback/docker-compose.generated.yml")
HTTPS_OVERLAY_COMPOSE = Path("deploy/overlays/docker-compose.https.yml")
EGRESS_OVERLAY_COMPOSE = Path("deploy/overlays/docker-compose.egress-enforced.yml")
BASE_IMAGE = "qsp-base:local"


class DockerError(RuntimeError):
    pass


def run(
    cmd: list[str], cfg: Config, check: bool = True, capture: bool = False, timeout: float | None = None
) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, **cfg.compose_env()}
    proc = subprocess.run(
        cmd,
        cwd=cfg.root,
        env=env,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=capture,
        timeout=timeout,
    )
    if check and proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()[-2000:] if capture else ""
        raise DockerError(f"command failed ({proc.returncode}): {' '.join(cmd)}\n{detail}")
    return proc


def docker_ok(cfg: Config) -> tuple[bool, str]:
    try:
        p = run(["docker", "version", "--format", "{{.Server.Version}}"], cfg, check=False, capture=True, timeout=20)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False, "docker CLI not found or not responding"
    return p.returncode == 0, (p.stdout.strip() or p.stderr.strip())


def build_base(cfg: Config) -> None:
    run(["docker", "build", "-q", "-t", BASE_IMAGE, "-f", "docker/base.Dockerfile", "."], cfg, capture=True)


def network_exists(cfg: Config, name: str) -> bool:
    return run(["docker", "network", "inspect", name], cfg, check=False, capture=True).returncode == 0


EGRESS_ICC_OPT = "com.docker.network.bridge.enable_icc"


def egress_icc(cfg: Config) -> str | None:
    """Value of enable_icc on qsp_egress ('false' expected), None if the network does not exist."""
    p = run(
        ["docker", "network", "inspect", "qsp_egress", "--format", f'{{{{index .Options "{EGRESS_ICC_OPT}"}}}}'],
        cfg,
        check=False,
        capture=True,
    )
    return p.stdout.strip() if p.returncode == 0 else None


def ensure_egress(cfg: Config) -> None:
    """qsp_egress: internet, but no traffic between the containers on it (enable_icc=false). A container there
    must not be able to reach another online ingestor or the R&D module – and through them the ingest zone."""
    icc = egress_icc(cfg)
    if icc == "false":
        return
    if icc is not None:  # legacy network without the option: recreate it if nothing is attached
        attached = run(
            ["docker", "network", "inspect", "qsp_egress", "--format", "{{len .Containers}}"], cfg, capture=True
        ).stdout.strip()
        if attached != "0":
            raise DockerError("qsp_egress allows inter-container traffic and is in use – run `qsp down` first")
        run(["docker", "network", "rm", "qsp_egress"], cfg, capture=True)
    run(
        [
            "docker",
            "network",
            "create",
            "--driver",
            "bridge",
            "--label",
            "io.qsp.network=egress",
            "--opt",
            f"{EGRESS_ICC_OPT}=false",
            "--subnet",
            cfg.subnets()["egress"],
            "qsp_egress",
        ],
        cfg,
        capture=True,
    )


def probe_cross_project(cfg: Config) -> tuple[bool, str]:
    """Two throw-away containers, created independently, must reach each other by name on qsp_compute."""
    name = f"qsp-probe-{uuid.uuid4().hex[:6]}"
    try:
        run(
            [
                "docker",
                "run",
                "-d",
                "--rm",
                "--name",
                name,
                "--network",
                "qsp_compute",
                "--label",
                "io.qsp.probe=1",
                BASE_IMAGE,
                "python",
                "-m",
                "http.server",
                "8099",
            ],
            cfg,
            capture=True,
        )
        code = (
            "import urllib.request,time\n"
            "for i in range(30):\n"
            "  try:\n"
            f"    urllib.request.urlopen('http://{name}:8099/', timeout=1); print('ok'); break\n"
            "  except Exception: time.sleep(0.2)\n"
            "else: raise SystemExit(1)"
        )
        p = run(
            ["docker", "run", "--rm", "--network", "qsp_compute", BASE_IMAGE, "python", "-c", code],
            cfg,
            check=False,
            capture=True,
            timeout=60,
        )
        return p.returncode == 0, "DNS + TCP across independently created containers" if p.returncode == 0 else p.stderr
    except DockerError as exc:
        return False, str(exc)
    finally:
        run(["docker", "rm", "-f", name], cfg, check=False, capture=True)


# ---------------------------------------------------------------------------------------------------
# adapters
# ---------------------------------------------------------------------------------------------------


class ProjectsAdapter:
    name = "projects"

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg

    def core_up(self, build: bool = True, profiles: list[str] | None = None) -> None:
        cmd = ["docker", "compose", "-f", str(CORE_COMPOSE)]
        for p in profiles or []:
            cmd += ["--profile", p]
        cmd += ["up", "-d", "--wait", "--remove-orphans"] + (["--build"] if build else [])
        run(cmd, self.cfg, capture=True)
        ensure_egress(self.cfg)

    def core_down(self, volumes: bool = False) -> None:
        run(
            ["docker", "compose", "-f", str(CORE_COMPOSE), "down", "--remove-orphans"]
            + (["--volumes"] if volumes else []),
            self.cfg,
            capture=True,
        )
        run(["docker", "network", "rm", "qsp_egress"], self.cfg, check=False, capture=True)

    def module_up(self, m: ModuleDef, build: bool = True, wait: bool = True) -> None:
        cmd = ["docker", "compose", "-f", str(m.compose.relative_to(self.cfg.root)), "up", "-d"]
        cmd += (["--build"] if build else []) + (["--wait"] if wait else [])
        run(cmd, self.cfg, capture=True)

    def module_build(self, m: ModuleDef) -> None:
        run(
            ["docker", "compose", "-f", str(m.compose.relative_to(self.cfg.root)), "build", "-q"],
            self.cfg,
            capture=True,
        )

    def module_down(self, m: ModuleDef) -> None:
        # SIGTERM -> draining -> unregister; SIGKILL only after stop_grace_period
        run(
            ["docker", "compose", "-f", str(m.compose.relative_to(self.cfg.root)), "down", "--remove-orphans"],
            self.cfg,
            capture=True,
        )

    def running(self, m: ModuleDef) -> bool:
        p = run(["docker", "ps", "-q", "--filter", f"label=io.qsp.module_id={m.module_id}"], self.cfg, capture=True)
        return bool(p.stdout.strip())

    def overlay_https_up(self) -> None:
        cmd = [
            "docker",
            "compose",
            "-p",
            "qsp-overlay-https",
            "-f",
            str(HTTPS_OVERLAY_COMPOSE),
            "up",
            "-d",
            "--build",
            "--wait",
        ]
        run(cmd, self.cfg, capture=True)

    def overlay_https_down(self) -> None:
        run(
            ["docker", "compose", "-p", "qsp-overlay-https", "-f", str(HTTPS_OVERLAY_COMPOSE), "down"],
            self.cfg,
            check=False,
            capture=True,
        )

    def overlay_egress_up(self) -> None:
        cmd = [
            "docker",
            "compose",
            "-p",
            "qsp-overlay-egress",
            "-f",
            str(EGRESS_OVERLAY_COMPOSE),
            "up",
            "-d",
            "--wait",
        ]
        run(cmd, self.cfg, capture=True)

    def overlay_egress_down(self) -> None:
        run(
            ["docker", "compose", "-p", "qsp-overlay-egress", "-f", str(EGRESS_OVERLAY_COMPOSE), "down"],
            self.cfg,
            check=False,
            capture=True,
        )


class IncludeAdapter(ProjectsAdapter):
    """One generated compose project (``qsp``) with a profile per module."""

    name = "include"

    def render(self) -> Path:
        root = self.cfg.root
        core = yaml.safe_load((root / CORE_COMPOSE).read_text(encoding="utf-8"))
        merged: dict[str, Any] = {
            "name": "qsp",
            "services": {},
            "networks": dict(core["networks"]),
            "volumes": dict(core.get("volumes") or {}),
        }
        for name, svc in core["services"].items():
            svc = dict(svc)
            if "build" in svc:
                svc["build"] = {**svc["build"], "context": str(root)}
            merged["services"][name] = svc
        for m in self.cfg.modules().values():
            spec = yaml.safe_load(m.compose.read_text(encoding="utf-8"))
            for name, svc in spec["services"].items():
                svc = dict(svc)
                if "build" in svc:
                    svc["build"] = {**svc["build"], "context": str(root)}
                svc["profiles"] = [f"mod-{m.module_id}"]
                merged["services"][name] = svc
            for vname, vol in (spec.get("volumes") or {}).items():  # module-owned volumes (e.g. prometheus)
                merged["volumes"][vname] = vol
            for nname, net in (spec.get("networks") or {}).items():  # module networks (e.g. qsp_egress)
                if nname not in merged["networks"]:
                    merged["networks"][nname] = net
            for sname, sec in (spec.get("secrets") or {}).items():  # module secrets (if any)
                merged.setdefault("secrets", {})[sname] = sec
        out = root / FALLBACK_COMPOSE
        out.parent.mkdir(parents=True, exist_ok=True)
        header = "# GENERATED by `qsp up --fallback-include` from deploy/core and modules/*/*/docker-compose.yml\n"
        out.write_text(header + yaml.safe_dump(merged, sort_keys=False), encoding="utf-8")
        return out

    def _base(self) -> list[str]:
        return ["docker", "compose", "-f", str(FALLBACK_COMPOSE), "-p", "qsp"]

    def core_up(self, build: bool = True, profiles: list[str] | None = None) -> None:
        ensure_egress(self.cfg)
        self.render()
        cmd = self._base()
        for p in profiles or []:
            cmd += ["--profile", p]
        cmd += ["up", "-d", "--wait"] + (["--build"] if build else [])
        run(cmd, self.cfg, capture=True)

    def core_down(self, volumes: bool = False) -> None:
        ensure_egress(self.cfg)
        self.render()
        profiles: list[str] = []
        for m in self.cfg.modules().values():
            profiles += ["--profile", f"mod-{m.module_id}"]
        run(
            self._base() + profiles + ["down", "--remove-orphans"] + (["--volumes"] if volumes else []),
            self.cfg,
            capture=True,
        )
        run(["docker", "network", "rm", "qsp_egress"], self.cfg, check=False, capture=True)

    @staticmethod
    def services(m: ModuleDef) -> list[str]:
        return list(yaml.safe_load(m.compose.read_text(encoding="utf-8"))["services"])

    def module_up(self, m: ModuleDef, build: bool = True, wait: bool = True) -> None:
        ensure_egress(self.cfg)
        self.render()
        cmd = [*self._base(), "--profile", f"mod-{m.module_id}", "up", "-d"]
        cmd += (["--build"] if build else []) + (["--wait"] if wait else []) + self.services(m)
        run(cmd, self.cfg, capture=True)

    def module_build(self, m: ModuleDef) -> None:
        self.render()
        cmd = [*self._base(), "--profile", f"mod-{m.module_id}", "build", "-q", *self.services(m)]
        run(cmd, self.cfg, capture=True)

    def module_down(self, m: ModuleDef) -> None:
        base = [*self._base(), "--profile", f"mod-{m.module_id}"]
        run([*base, "stop", *self.services(m)], self.cfg, capture=True)
        run([*base, "rm", "-f", *self.services(m)], self.cfg, capture=True)


def adapter_for(cfg: Config, name: str | None = None) -> ProjectsAdapter:
    name = name or cfg.runtime_state().get("adapter") or ("include" if cfg.runtime == "include" else "projects")
    return IncludeAdapter(cfg) if name == "include" else ProjectsAdapter(cfg)


def wait_until(pred, timeout: float, interval: float = 0.25) -> float | None:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        if pred():
            return time.perf_counter() - t0
        time.sleep(interval)
    return None
