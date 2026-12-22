"""Dashboards as code: generates the Grafana dashboard JSON committed next to this file.

    uv run python modules/observability/grafana_observability/grafana/build_dashboards.py

Every dashboard uses the template variables ``$module`` and ``$kind`` (values from the registry labels that
Prometheus receives through HTTP service discovery), so a hot-plugged module appears without any change here.
``tests/unit/test_observability.py`` checks that the generated files are current and that every metric they
query is exported by the platform.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

OUT = Path(__file__).resolve().parent / "dashboards"
DS = {"type": "prometheus", "uid": "prometheus"}
SEL = 'module_id=~"$module", kind=~"$kind"'  # target labels from the registry

# Validated categorical order (same palette as the workbench) and the fixed status colours.
STATUS = {"good": "#0aac23", "warning": "#fbb315", "critical": "#dc3c3d"}


class Board:
    def __init__(self, uid: str, title: str, description: str) -> None:
        self.uid, self.title, self.description = uid, title, description
        self.panels: list[dict[str, Any]] = []
        self.y = 0
        self.x = 0
        self.row_h = 0

    def _place(self, w: int, h: int) -> dict[str, int]:
        if self.x + w > 24:
            self.x, self.y = 0, self.y + self.row_h
            self.row_h = 0
        pos = {"x": self.x, "y": self.y, "w": w, "h": h}
        self.x += w
        self.row_h = max(self.row_h, h)
        return pos

    def row(self, title: str) -> None:
        if self.x:
            self.x, self.y = 0, self.y + self.row_h
        self.panels.append(
            {
                "type": "row",
                "title": title,
                "collapsed": False,
                "gridPos": {"x": 0, "y": self.y, "w": 24, "h": 1},
                "id": len(self.panels) + 1,
                "panels": [],
            }
        )
        self.y += 1
        self.row_h = 0

    def _panel(self, kind: str, title: str, targets: list[tuple[str, str]], w: int, h: int, **extra: Any) -> None:
        self.panels.append(
            {
                "id": len(self.panels) + 1,
                "type": kind,
                "title": title,
                "description": extra.pop("description", ""),
                "datasource": DS,
                "gridPos": self._place(w, h),
                "targets": [
                    {"refId": chr(65 + i), "datasource": DS, "expr": expr, "legendFormat": legend}
                    for i, (expr, legend) in enumerate(targets)
                ],
                **extra,
            }
        )

    def stat(self, title: str, expr: str, w: int = 6, unit: str = "short", thresholds: list | None = None, **kw):
        steps = thresholds or [{"color": "text", "value": None}]
        self._panel(
            "stat",
            title,
            [(expr, "")],
            w,
            4,
            fieldConfig={"defaults": {"unit": unit, "thresholds": {"mode": "absolute", "steps": steps}}},
            options={"colorMode": "value", "graphMode": "none", "reduceOptions": {"calcs": ["lastNotNull"]}},
            **kw,
        )

    def ts(self, title: str, targets: list[tuple[str, str]], w: int = 12, unit: str = "short", **kw) -> None:
        self._panel(
            "timeseries",
            title,
            targets,
            w,
            8,
            fieldConfig={
                "defaults": {
                    "unit": unit,
                    "custom": {"lineWidth": 2, "fillOpacity": 0, "showPoints": "never", "spanNulls": True},
                }
            },
            options={"legend": {"displayMode": "list", "placement": "bottom"}, "tooltip": {"mode": "multi"}},
            **kw,
        )

    def table(self, title: str, targets: list[tuple[str, str]], w: int = 12, **kw) -> None:
        self._panel(
            "table",
            title,
            [(e, legend) for e, legend in targets],
            w,
            8,
            transformations=[{"id": "reduce", "options": {"reducers": ["lastNotNull"]}}],
            **kw,
        )

    def json(self) -> dict[str, Any]:
        label_var = {
            "type": "query",
            "datasource": DS,
            "refresh": 2,  # on time range change: new modules appear
            "includeAll": True,
            "multi": True,
            "allValue": ".*",
            "current": {"selected": True, "text": "All", "value": "$__all"},
        }
        return {
            "uid": self.uid,
            "title": self.title,
            "description": self.description,
            "tags": ["qsp"],
            "timezone": "utc",
            "schemaVersion": 41,
            "version": 1,
            "editable": False,
            "graphTooltip": 1,
            "refresh": "10s",
            "time": {"from": "now-1h", "to": "now"},
            "links": [
                {"type": "dashboards", "tags": ["qsp"], "asDropdown": True, "title": "QSP dashboards"},
            ],
            "templating": {
                "list": [
                    {
                        **label_var,
                        "name": "kind",
                        "label": "kind",
                        "query": {"query": "label_values(up, kind)", "refId": "kind"},
                        "definition": "label_values(up, kind)",
                    },
                    {
                        **label_var,
                        "name": "module",
                        "label": "module",
                        "query": {"query": 'label_values(up{kind=~"$kind"}, module_id)', "refId": "module"},
                        "definition": 'label_values(up{kind=~"$kind"}, module_id)',
                    },
                ]
            },
            "panels": self.panels,
        }


def green_if_at_least(v: float) -> list[dict[str, Any]]:
    return [{"color": STATUS["critical"], "value": None}, {"color": STATUS["good"], "value": v}]


def zero_is_good() -> list[dict[str, Any]]:
    return [{"color": STATUS["good"], "value": None}, {"color": STATUS["critical"], "value": 1}]


def platform() -> Board:
    b = Board(
        "qsp-platform",
        "QSP · Platform overview",
        "Registry, leases and scrape health. Targets come from the control-plane (HTTP-SD), never from Docker.",
    )
    b.stat("Registered modules", "sum(qsp_registry_modules)")
    b.stat("Targets up", f"sum(up{{{SEL}}})", thresholds=green_if_at_least(1))
    b.stat(
        "Lease expirations (1h)",
        "sum(increase(qsp_lease_expirations_total[1h])) or vector(0)",
        thresholds=zero_is_good(),
    )
    b.stat(
        "Isolation violations (1h)",
        "sum(increase(qsp_isolation_violations_total[1h])) or vector(0)",
        thresholds=zero_is_good(),
    )
    b.ts("Modules by kind", [("qsp_registry_modules", "{{module_kind}}")])
    b.ts("Scrape health by module", [(f"up{{{SEL}}}", "{{module_id}}")], description="1 = scraped successfully")
    b.ts("Registrations (5m)", [("sum by (module_kind) (increase(qsp_registrations_total[5m]))", "{{module_kind}}")])
    b.ts(
        "Re-registrations (5m)",
        [(f"sum by (module_id) (increase(qsp_module_reregistrations_total{{{SEL}}}[5m]))", "{{module_id}}")],
        description="Leases re-acquired after a control-plane restart or a lost lease (backoff with jitter)",
    )
    b.table(
        "Contract conformance and isolation probes",
        [
            ('qsp_module_conformance{module=~"$module"}', "{{module}} contract"),
            ('qsp_isolation_probes_green{module=~"$module"}', "{{module}} probes"),
        ],
        w=24,
        description="1 = passed. Conformance: health, manifest and metrics answered after registration.",
    )
    return b


def runs() -> Board:
    b = Board("qsp-runs", "QSP · Runs & strategies", "Backtest jobs per module, duration and lease status.")
    b.ts(
        "Jobs by status (15m)",
        [(f"sum by (module_id, status) (increase(qsp_module_runs_total{{{SEL}}}[15m]))", "{{module_id}} {{status}}")],
    )
    b.ts(
        "Job duration p95",
        [('qsp:module_run_duration_seconds:p95{module_id=~"$module"}', "{{module_id}}")],
        unit="s",
    )
    b.ts("Lease held", [(f"qsp_module_registered{{{SEL}}}", "{{module_id}}")], description="1 while the lease is valid")
    b.ts(
        "Job duration (mean, 15m)",
        [
            (
                f"sum by (module_id) (rate(qsp_module_run_duration_seconds_sum{{{SEL}}}[15m])) / "
                f"sum by (module_id) (rate(qsp_module_run_duration_seconds_count{{{SEL}}}[15m]))",
                "{{module_id}}",
            )
        ],
        unit="s",
    )
    return b


def datahub() -> Board:
    b = Board(
        "qsp-data-hub",
        "QSP · data-hub",
        "Ingest, quarantine, snapshots, causal reads (token-attributed) and compare-engine latency.",
    )
    b.stat("Snapshot age", "max(qsp_snapshot_age_seconds)", unit="s")
    b.stat("Compare p95", 'max(qsp:compare_latency_seconds:p95{endpoint="summary"})', unit="s")
    b.stat(
        "Reads refused (1h)",
        'sum(increase(qsp_reads_total{result=~"unauthorized|forbidden|holdout_protected"}[1h])) or vector(0)',
        thresholds=zero_is_good(),
    )
    b.stat("Provenance rejections (1h)", "sum(increase(qsp_provenance_rejections_total[1h])) or vector(0)")
    b.ts(
        "Ingest rows (5m)",
        [("sum by (capability, result) (increase(qsp_ingest_rows_total[5m]))", "{{capability}} {{result}}")],
    )
    b.ts("Compare-engine latency p95", [("qsp:compare_latency_seconds:p95", "{{endpoint}}")], unit="s")
    b.ts(
        "Reads by principal kind and result (5m)",
        [("sum by (principal_kind, result) (increase(qsp_reads_total[5m]))", "{{principal_kind}} {{result}}")],
    )
    b.ts("Dataset reads (5m)", [("sum by (capability) (increase(qsp_dataset_requests_total[5m]))", "{{capability}}")])
    b.table(
        "Latest as_of read per principal (audit)",
        [("qsp_read_max_as_of_timestamp * 1000", "{{principal}}")],
        w=12,
        fieldConfig={"defaults": {"unit": "dateTimeAsIso"}},
    )
    b.ts(
        "Causality and provenance rejections (5m)",
        [
            ("sum(increase(qsp_causality_rejections_total[5m]))", "missing/invalid as_of"),
            ("sum by (reason) (increase(qsp_provenance_rejections_total[5m]))", "{{reason}}"),
        ],
    )
    return b


def network() -> Board:
    b = Board(
        "qsp-network",
        "QSP · Network & isolation",
        "Runtime isolation probes, zone checks and the metrics proxy. Self-reported probes are operational "
        "telemetry; the network itself stays the boundary (see qsp doctor and the G1 gate).",
    )
    b.stat("Probe reports green", 'sum(qsp_isolation_probes_green{module=~"$module"})', thresholds=green_if_at_least(1))
    b.stat(
        "Modules failing probes",
        'count(qsp_isolation_probes_green{module=~"$module"} == 0) or vector(0)',
        thresholds=zero_is_good(),
    )
    b.stat(
        "Zone mismatches (24h)",
        'sum(increase(qsp_isolation_violations_total{reason="zone_mismatch"}[24h])) or vector(0)',
        thresholds=zero_is_good(),
    )
    b.stat(
        "Metrics proxy errors (1h)",
        'sum(increase(qsp_metrics_proxy_requests_total{result!="ok"}[1h])) or vector(0)',
        thresholds=zero_is_good(),
    )
    b.ts(
        "Isolation violations",
        [
            (
                'sum by (module, reason) (increase(qsp_isolation_violations_total{module=~"$module"}[5m]))',
                "{{module}} {{reason}}",
            )
        ],
    )
    b.ts("Probes green by module", [('qsp_isolation_probes_green{module=~"$module"}', "{{module}}")])
    b.ts(
        "Metrics proxy (ingest-zone modules, 5m)",
        [("sum by (result) (increase(qsp_metrics_proxy_requests_total[5m]))", "{{result}}")],
    )
    b.ts(
        "Lease-agent targets",
        [("qsp_agent_target_up", "{{target}}")],
        description="Health of foreign images behind a lease-agent",
    )
    return b


def rnd() -> Board:
    b = Board(
        "qsp-rnd",
        "QSP · R&D Alpha Lab",
        "Autonomous R&D candidate funnel, LLM token/latency budget, trial-ledger accounting, and hold-out barrier.",
    )
    b.stat("Total R&D trials (N)", "sum(qsp_rnd_trials_total) or vector(0)")
    b.stat("Staged candidates", 'sum(qsp_rnd_candidates_total{outcome="staged"}) or vector(0)')
    b.stat(
        "Budget used ratio",
        "max(qsp_rnd_budget_used_ratio) or vector(0)",
        unit="percentunit",
        thresholds=[
            {"color": STATUS["good"], "value": None},
            {"color": STATUS["warning"], "value": 0.75},
            {"color": STATUS["critical"], "value": 0.95},
        ],
    )
    b.stat(
        "Hold-out violations (1h)",
        'sum(increase(qsp_reads_total{result="holdout_protected"}[1h])) or vector(0)',
        thresholds=zero_is_good(),
    )
    b.ts(
        "Candidate outcomes (cumulative)",
        [("qsp:rnd_candidates_by_outcome:sum", "{{outcome}}")],
    )
    b.ts(
        "LLM request latency p95",
        [
            (
                "histogram_quantile(0.95, sum by (le, model, outcome) "
                "(rate(qsp_rnd_llm_request_duration_seconds_bucket[15m])))",
                "{{model}} {{outcome}}",
            )
        ],
        unit="s",
    )
    b.ts(
        "LLM tokens consumed (cumulative)",
        [("sum by (model, direction) (qsp_rnd_llm_tokens_total)", "{{model}} {{direction}}")],
    )
    b.table(
        "Candidate funnel breakdown",
        [("sum by (outcome) (qsp_rnd_candidates_total)", "{{outcome}}")],
        w=12,
    )
    return b


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for board in (platform(), runs(), datahub(), network(), rnd()):
        path = OUT / f"{board.uid}.json"
        path.write_text(json.dumps(board.json(), indent=2) + "\n", encoding="utf-8")
        print(f"wrote {path.name}: {len(board.panels)} panels")


if __name__ == "__main__":
    main()
