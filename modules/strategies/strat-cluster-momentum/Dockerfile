ARG QSP_BASE=qsp-base:local
FROM ${QSP_BASE}
COPY modules/strategies/strat-cluster-momentum/src /app/src
COPY modules/strategies/strat-cluster-momentum/module.manifest.json /app/module.manifest.json
ENV PYTHONPATH=/app/src:/opt/qsp_core/src QSP_MANIFEST=/app/module.manifest.json
EXPOSE 8080
CMD ["python", "-m", "cluster_momentum.main"]
