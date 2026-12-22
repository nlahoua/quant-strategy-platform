# Grafana with datasource and dashboards baked in (dashboards as code; no bind mounts, so the module runs
# unchanged under both runtime adapters and on remote Docker hosts).
FROM grafana/grafana:12.1.0
COPY modules/observability/grafana_observability/grafana/provisioning /etc/grafana/provisioning
COPY modules/observability/grafana_observability/grafana/dashboards /etc/grafana/dashboards
