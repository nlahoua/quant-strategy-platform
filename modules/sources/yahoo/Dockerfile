ARG QSP_BASE=qsp-base:local
FROM ${QSP_BASE}
COPY modules/sources/yahoo/src /app/src
COPY modules/sources/yahoo/module.manifest.json /app/module.manifest.json
ENV PYTHONPATH=/app/src:/opt/qsp_core/src QSP_MANIFEST=/app/module.manifest.json
EXPOSE 8080
CMD ["python", "-m", "yahoo_source.main"]
