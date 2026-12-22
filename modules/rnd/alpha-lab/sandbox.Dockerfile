ARG QSP_BASE=qsp-base:local
FROM ${QSP_BASE}
USER root
RUN mkdir -p /spool/requests /spool/responses /spool/jobs && chown -R 10001:10001 /spool
COPY modules/rnd/alpha-lab/src /app/src
RUN chown -R 10001:10001 /app
USER 10001:10001
ENV PYTHONPATH=/app/src:/opt/qsp_core/src
CMD ["python", "-m", "rnd_alpha_lab.sandbox_worker"]
