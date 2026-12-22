# Generic lease-agent (qsp_core.lease_agent) carrying this module's manifest.
ARG QSP_BASE=qsp-base:local
FROM ${QSP_BASE}
COPY modules/observability/grafana_observability/module.manifest.json /app/module.manifest.json
ENV QSP_MANIFEST=/app/module.manifest.json
EXPOSE 8081
CMD ["python", "-m", "qsp_core.lease_agent"]
