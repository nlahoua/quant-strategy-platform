ARG QSP_BASE=qsp-base:local
FROM ${QSP_BASE}
COPY libs/qsp_core/src/qsp_core /opt/qsp_core/src/qsp_core
COPY modules/meta/portfolio-optimizer/src /app/src
COPY modules/meta/portfolio-optimizer/module.manifest.json /app/module.manifest.json
ENV PYTHONPATH=/app/src:/opt/qsp_core/src QSP_MANIFEST=/app/module.manifest.json
EXPOSE 8080
CMD ["python", "-m", "portfolio_optimizer.main"]
