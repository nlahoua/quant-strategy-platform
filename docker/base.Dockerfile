# Shared runtime for every Python service and module: pinned dependencies + qsp_core, non-root user.
FROM python:3.12-slim-bookworm

# Containers get a CPU quota (cpus: 0.5-1.0) but see every host core: one BLAS/OpenMP thread avoids oversubscribing
# the quota (measured: the S1 backtest ran more than 10x slower with one thread per host core).
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/tmp \
    PYTHONPATH=/opt/qsp_core/src:/opt/qsp_sdk/src \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

RUN apt-get update && apt-get -y upgrade && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 qsp && useradd --uid 10001 --gid qsp --no-create-home --home-dir /tmp --shell /usr/sbin/nologin qsp

COPY docker/requirements-base.txt /tmp/requirements-base.txt
RUN pip install --no-cache-dir -r /tmp/requirements-base.txt && rm /tmp/requirements-base.txt

COPY libs/qsp_core/src /opt/qsp_core/src
COPY libs/qsp_sdk/src /opt/qsp_sdk/src
RUN python -c "import qsp_core, qsp_sdk, numpy, pandas, pyarrow, arch, fastapi; print('qsp_core', qsp_core.__version__)"

WORKDIR /app
USER 10001:10001
