ARG QSP_BASE=qsp-base:local
FROM ${QSP_BASE}
WORKDIR /app
COPY modules/meta/risk-gatekeeper/module.manifest.json /app/module.manifest.json
COPY modules/meta/risk-gatekeeper/src /app/src
ENV PYTHONPATH=/app/src:/opt/qsp_core/src:/opt/qsp_sdk/src QSP_MANIFEST=/app/module.manifest.json
USER 10001:10001
EXPOSE 8080
CMD ["python", "-m", "risk_gatekeeper_mod.main"]
