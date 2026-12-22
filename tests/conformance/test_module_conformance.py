"""Module Contract v1.2 conformance, parametrised over every module in the repository and over a module freshly
scaffolded from the template (invariant 9). New modules are picked up automatically."""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import pytest
import yaml
from qsp_cli.conformance import core_issues, module_issues

ROOT = Path(__file__).resolve().parents[2]
MODULE_DIRS = sorted(p.parent for p in ROOT.glob("modules/*/*/module.manifest.json"))


@pytest.mark.parametrize("module_dir", MODULE_DIRS, ids=lambda p: p.name)
def test_repository_module_conforms(module_dir: Path) -> None:
    assert module_issues(module_dir, ROOT) == []


def test_core_conforms() -> None:
    assert core_issues(ROOT / "deploy" / "core" / "docker-compose.yml") == []


def scaffold(tmp_path: Path, module_id: str = "strat-fresh-probe", kind: str = "strategy") -> tuple[Path, Path]:
    """Render templates/<kind> exactly as `qsp module init` does, into a throw-away repo copy."""
    repo = tmp_path / "repo"
    folder = "strategies" if kind == "strategy" else "meta" if kind in ("allocator", "risk_gatekeeper") else f"{kind}s"
    target = repo / "modules" / folder / module_id
    subs = {
        "__MODULE_ID__": module_id,
        "__PACKAGE__": module_id.replace("-", "_"),
        "__LABEL__": "Fresh Probe",
        "__MODULE_DIR__": f"modules/{folder}/{module_id}",
    }
    template = ROOT / "templates" / kind
    for src in template.rglob("*"):
        if src.is_dir() or "__pycache__" in src.parts:
            continue
        rel = src.relative_to(template).as_posix()
        for k, v in subs.items():
            rel = rel.replace(k, v)
        text = src.read_text(encoding="utf-8")
        for k, v in subs.items():
            text = text.replace(k, v)
        (target / rel).parent.mkdir(parents=True, exist_ok=True)
        (target / rel).write_text(text, encoding="utf-8")
    return repo, target


def test_fresh_template_module_conforms(tmp_path: Path) -> None:
    repo, target = scaffold(tmp_path)
    assert module_issues(target, repo) == []


def test_fresh_risk_gatekeeper_template_conforms(tmp_path: Path) -> None:
    repo, target = scaffold(tmp_path, "probe-gatekeeper", kind="risk_gatekeeper")
    assert module_issues(target, repo) == []


def test_fresh_source_template_conforms_and_its_tests_pass(tmp_path: Path) -> None:
    """`qsp module init x --kind source` yields an online source that conforms and passes its own fixture test."""
    repo, target = scaffold(tmp_path, "probe-source", kind="source")
    assert module_issues(target, repo) == []
    manifest = json.loads((target / "module.manifest.json").read_text(encoding="utf-8"))
    assert manifest["topology"]["networks"] == ["qsp_ingest", "qsp_egress"] and manifest["data_modes"] == ["online"]
    import subprocess
    import sys

    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(target / "tests")],
        capture_output=True,
        text=True,
        cwd=target,
    )
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]


def test_online_sources_join_egress_and_ingest_only() -> None:
    """Invariant 3: online sources reach the internet and ingest only; offline curated reference-data is ingest-only."""
    for d in MODULE_DIRS:
        m = json.loads((d / "module.manifest.json").read_text(encoding="utf-8"))
        if m["kind"] == "source" and "online" in m.get("data_modes", []):
            if m.get("module_id") == "reference-data":
                assert set(m["topology"]["networks"]) == {"qsp_ingest"}, d.name
            else:
                assert set(m["topology"]["networks"]) == {"qsp_ingest", "qsp_egress"}, d.name


def test_online_sources_declare_their_egress_hosts() -> None:
    """Contract 1.2 / E19 stage 1: every module on qsp_egress names the hosts it may contact."""
    for d in MODULE_DIRS:
        m = json.loads((d / "module.manifest.json").read_text(encoding="utf-8"))
        if "qsp_egress" in m["topology"]["networks"]:
            assert m.get("egress", {}).get("allow"), d.name


def test_egress_rules_are_enforced_by_the_checker(tmp_path: Path) -> None:
    repo, target = scaffold(tmp_path, "probe-source", kind="source")
    mpath = target / "module.manifest.json"
    m = json.loads(mpath.read_text(encoding="utf-8"))
    no_allow = {k: v for k, v in m.items() if k != "egress"}
    mpath.write_text(json.dumps(no_allow), encoding="utf-8")
    assert any("without egress.allow" in i for i in module_issues(target, repo))
    mpath.write_text(json.dumps({**m, "egress": {"allow": ["api.example.org"]}}), encoding="utf-8")
    assert any("fixtures use hosts outside egress.allow" in i for i in module_issues(target, repo))


# ---- the checker must catch violations (otherwise a green suite proves nothing) -----------------------


def _mutated(tmp_path: Path, mutate) -> list[str]:
    repo, target = scaffold(tmp_path)
    path = target / "docker-compose.yml"
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    svc = spec["services"]["strat-fresh-probe"]
    mutate(spec, svc)
    path.write_text(yaml.safe_dump(spec), encoding="utf-8")
    return module_issues(target, repo)


@pytest.mark.parametrize(
    ("name", "mutate", "expected"),
    [
        ("host port", lambda spec, s: s.update(ports=["8080:8080"]), "only the gateway"),
        (
            "docker socket",
            lambda spec, s: s.update(volumes=["/var/run/docker.sock:/var/run/docker.sock"]),
            "Docker socket",
        ),
        ("datastore", lambda spec, s: s.update(volumes=["qsp_datastore:/data"]), "qsp_datastore"),
        ("writable root fs", lambda spec, s: s.pop("read_only"), "read_only"),
        ("capabilities", lambda spec, s: s.pop("cap_drop"), "cap_drop"),
        ("root user", lambda spec, s: s.update(user="0:0"), "non-root"),
        ("no memory limit", lambda spec, s: s.pop("mem_limit"), "mem_limit"),
        ("no healthcheck", lambda spec, s: s.pop("healthcheck"), "healthcheck"),
        ("privileged", lambda spec, s: s.update(privileged=True), "privileged"),
        (
            "strategy on ingest",
            lambda spec, s: (
                s.update(networks=["qsp_compute", "qsp_ingest"]),
                spec["networks"].update(qsp_ingest={"external": True, "name": "qsp_ingest"}),
            ),
            "may not join",
        ),
        ("wrong project", lambda spec, s: spec.update(name="other"), "compose project name"),
        ("wrong hostname", lambda spec, s: s.update(hostname="elsewhere"), "hostname"),
    ],
)
def test_checker_catches(tmp_path: Path, name: str, mutate, expected: str) -> None:
    issues = _mutated(tmp_path, mutate)
    assert any(expected in i for i in issues), (name, issues)


def test_manifest_network_drift_is_caught(tmp_path: Path) -> None:
    repo, target = scaffold(tmp_path)
    mpath = target / "module.manifest.json"
    m = json.loads(mpath.read_text(encoding="utf-8"))
    m2 = copy.deepcopy(m)
    m2["topology"]["containers"][0]["name"] = "qsp-renamed"
    mpath.write_text(json.dumps(m2), encoding="utf-8")
    issues = module_issues(target, repo)
    assert any("not declared in topology.containers" in i for i in issues)
    shutil.rmtree(repo)
