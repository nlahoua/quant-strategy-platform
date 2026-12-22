ARG QSP_BASE=qsp-base:local
FROM ${QSP_BASE}
USER root
RUN mkdir -p /spool/requests /spool/responses /spool/jobs /staged && chown -R 10001:10001 /spool /staged
COPY modules/rnd/alpha-lab/src /app/src
COPY modules/rnd/alpha-lab/module.manifest.json /app/module.manifest.json
RUN chown -R 10001:10001 /app
USER 10001:10001
ENV PYTHONPATH=/app/src:/opt/qsp_core/src QSP_MANIFEST=/app/module.manifest.json
EXPOSE 8080
CMD ["python", "-m", "rnd_alpha_lab.main"]
