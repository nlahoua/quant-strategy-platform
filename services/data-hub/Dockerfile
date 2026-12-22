ARG QSP_BASE=qsp-base:local
FROM ${QSP_BASE}
USER root
COPY docker/requirements-data-hub.txt /tmp/requirements-data-hub.txt
RUN pip install --no-cache-dir -r /tmp/requirements-data-hub.txt && rm /tmp/requirements-data-hub.txt \
 && mkdir -p /data && chown 10001:10001 /data
USER 10001:10001
COPY libs/qsp_core/src/qsp_core /opt/qsp_core/src/qsp_core
COPY services/data-hub/data_hub /app/data_hub
COPY config/portfolios/demo_portfolio.toml /app/config/portfolios/demo_portfolio.toml
COPY docs/evidence/system_benchmarks.json /app/docs/evidence/system_benchmarks.json
COPY docs/evidence/mutation_campaign.json /app/docs/evidence/mutation_campaign.json
COPY docs/evidence/live_data_reconciliation.json /app/docs/evidence/live_data_reconciliation.json
ENV PYTHONPATH=/app:/opt/qsp_core/src QSP_DATA_DIR=/data
VOLUME ["/data"]
EXPOSE 8000 8001
CMD ["python", "-m", "data_hub.main"]
