"""Observability module as code: Prometheus only uses HTTP-SD, the dashboards are generated and current, and every
metric queried by a dashboard or a rule is actually exported by the platform (no silently empty panels)."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
MOD = ROOT / "modules" / "observability" / "grafana_observability"
METRIC_DEF = re.compile(r"\b(?:Counter|Gauge|Histogram|Summary)\(\s*\"([a-zA-Z_:][a-zA-Z0-9_:]*)\"")
METRIC_REF = re.compile(r"\b((?:qsp_|qsp:)[a-zA-Z0-9_:]+|up)\b")
SUFFIXES = ("_bucket", "_sum", "_count", "_created")


def exported() -> set[str]:
    names = {"up"}
    for py in [*ROOT.glob("services/*/*/*.py"), *ROOT.glob("libs/qsp_core/src/qsp_core/*.py")]:
        names |= set(METRIC_DEF.findall(py.read_text(encoding="utf-8")))
    rules = yaml.safe_load((MOD / "prometheus" / "rules" / "qsp.rules.yml").read_text(encoding="utf-8"))
    names |= {r["record"] for g in rules["groups"] for r in g["rules"] if "record" in r}
    return names


def referenced(expr: str) -> set[str]:
    out = set()
    for name in METRIC_REF.findall(expr):
        for suf in SUFFIXES:
            if name.endswith(suf) and not name.startswith("qsp:"):
                name = name[: -len(suf)]
        out.add(name)
    return out


def dashboard_exprs() -> dict[str, list[str]]:
    out = {}
    for f in (MOD / "grafana" / "dashboards").glob("*.json"):
        d = json.loads(f.read_text(encoding="utf-8"))
        exprs = [t["expr"] for p in d["panels"] for t in p.get("targets", [])]
        exprs += [v["definition"] for v in d["templating"]["list"]]
        out[f.name] = exprs
    return out


def test_prometheus_uses_http_sd_only() -> None:
    cfg = yaml.safe_load((MOD / "prometheus" / "prometheus.yml").read_text(encoding="utf-8"))
    for job in cfg["scrape_configs"]:
        assert set(job) <= {"job_name", "http_sd_configs", "scrape_interval", "scrape_timeout"}, job
        assert [sd["url"] for sd in job["http_sd_configs"]] == ["http://control-plane:8000/v1/prometheus/targets"]


def test_every_queried_metric_is_exported() -> None:
    known = exported()
    rules = yaml.safe_load((MOD / "prometheus" / "rules" / "qsp.rules.yml").read_text(encoding="utf-8"))
    sources = {"rules": [r["expr"] for g in rules["groups"] for r in g["rules"]], **dashboard_exprs()}
    missing = {src: sorted(referenced(e) - known) for src, exprs in sources.items() for e in exprs}
    assert not {k: v for k, v in missing.items() if v}, missing


def test_dashboards_are_generated_and_current(tmp_path, monkeypatch) -> None:
    spec = importlib.util.spec_from_file_location("build_dashboards", MOD / "grafana" / "build_dashboards.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "OUT", tmp_path)
    mod.main()
    for f in tmp_path.glob("*.json"):
        committed = (MOD / "grafana" / "dashboards" / f.name).read_text(encoding="utf-8")
        assert f.read_text(encoding="utf-8") == committed, f"{f.name} is stale – run build_dashboards.py"
    for name, exprs in dashboard_exprs().items():
        templating = json.loads((MOD / "grafana" / "dashboards" / name).read_text(encoding="utf-8"))["templating"]
        assert {v["name"] for v in templating["list"]} == {"module", "kind"}, name
        assert exprs


def test_grafana_provisioning_points_at_module_prometheus() -> None:
    ds = yaml.safe_load((MOD / "grafana" / "provisioning" / "datasources" / "prometheus.yml").read_text("utf-8"))
    assert ds["datasources"][0]["url"] == "http://qsp-obs-prometheus:9090"
    assert ds["datasources"][0]["uid"] == "prometheus"
