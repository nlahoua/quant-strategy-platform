ARG QSP_BASE=qsp-base:local
FROM ${QSP_BASE}
COPY modules/sources/news-flow/src /app/src
COPY modules/sources/news-flow/module.manifest.json /app/module.manifest.json
ENV PYTHONPATH=/app/src:/opt/qsp_core/src \
    QSP_MANIFEST=/app/module.manifest.json \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1
EXPOSE 8080
CMD ["python", "-m", "news_flow_source.main"]
