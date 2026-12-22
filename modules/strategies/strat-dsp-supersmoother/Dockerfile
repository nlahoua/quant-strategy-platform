ARG QSP_BASE=qsp-base:local
FROM ${QSP_BASE}
COPY modules/strategies/strat-dsp-supersmoother/src /app/src
COPY modules/strategies/strat-dsp-supersmoother/module.manifest.json /app/module.manifest.json
ENV PYTHONPATH=/app/src:/opt/qsp_core/src QSP_MANIFEST=/app/module.manifest.json
EXPOSE 8080
CMD ["python", "-m", "dsp_supersmoother.main"]
