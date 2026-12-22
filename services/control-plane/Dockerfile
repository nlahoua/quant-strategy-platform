ARG QSP_BASE=qsp-base:local
FROM ${QSP_BASE}
COPY services/control-plane/control_plane /app/control_plane
ENV PYTHONPATH=/app:/opt/qsp_core/src
EXPOSE 8000
CMD ["python", "-m", "control_plane.main"]
