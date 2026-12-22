ARG QSP_BASE=qsp-base:local
FROM ${QSP_BASE}
COPY __MODULE_DIR__/src /app/src
COPY __MODULE_DIR__/module.manifest.json /app/module.manifest.json
ENV PYTHONPATH=/app/src:/opt/qsp_core/src QSP_MANIFEST=/app/module.manifest.json
EXPOSE 8080
CMD ["python", "-m", "__PACKAGE__.main"]
