"""Networkless R&D execution sandbox worker (runs inside qsp-rnd-sandbox, network_mode: none).

Polls ``/spool/requests/*.json`` and executes untrusted candidate code inside a resource-limited
subprocess reading ONLY Arrow inputs bounded by ``train_cutoff_as_of`` and writing ONLY weight frames.
"""

from __future__ import annotations

import builtins
import gc
import json
import logging
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as pa_ipc

log = logging.getLogger("qsp.rnd.sandbox")

SPOOL_DIR = Path(os.environ.get("QSP_SPOOL_DIR", "/spool"))
READY_PATH = Path(os.environ.get("QSP_SANDBOX_READY", "/tmp/sandbox.ready"))
TIMEOUT_S = float(os.environ.get("QSP_SANDBOX_TIMEOUT_S", "5"))
RLIMIT_CPU_S = int(os.environ.get("QSP_SANDBOX_RLIMIT_CPU_S", "5"))
RLIMIT_AS_MB = int(os.environ.get("QSP_SANDBOX_RLIMIT_AS_MB", "1536"))
RLIMIT_FSIZE_MB = int(os.environ.get("QSP_SANDBOX_RLIMIT_FSIZE_MB", "32"))
POLL_S = 0.15

_SAFE_BUILTIN_NAMES = (
    "abs",
    "all",
    "any",
    "bool",
    "dict",
    "enumerate",
    "float",
    "int",
    "isinstance",
    "len",
    "list",
    "max",
    "min",
    "pow",
    "range",
    "round",
    "set",
    "sorted",
    "str",
    "sum",
    "tuple",
    "zip",
    "ValueError",
    "TypeError",
    "KeyError",
    "IndexError",
    "RuntimeError",
    "ArithmeticError",
    "ZeroDivisionError",
    "FloatingPointError",
    "MemoryError",
)
_ALLOWED_MODULES = frozenset({"math", "numpy", "pandas", "qsp_core.bitemporal"})


def _safe_import(name: str, globals_: Any = None, locals_: Any = None, fromlist: Any = (), level: int = 0) -> Any:
    del globals_, locals_
    if level and level > 0:
        raise ImportError("relative imports are forbidden in sandbox")
    root = name.split(".", 1)[0]
    if name not in _ALLOWED_MODULES and root not in {"math", "numpy", "pandas"}:
        raise ImportError(f"import denied in sandbox: {name}")
    return builtins.__import__(name, None, None, fromlist, 0)


def _apply_limits() -> None:
    if sys.platform == "win32":
        return
    import resource

    resource.setrlimit(resource.RLIMIT_CPU, (RLIMIT_CPU_S, RLIMIT_CPU_S))
    mem_bytes = RLIMIT_AS_MB * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
    fsize_bytes = RLIMIT_FSIZE_MB * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_FSIZE, (fsize_bytes, fsize_bytes))


def _write_df_arrow(df: pd.DataFrame, path: Path) -> None:
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"weights() must return a pandas.DataFrame, got {type(df).__name__}")
    out = df.copy()
    out.index = pd.DatetimeIndex(out.index, name="ts")
    if out.index.tz is None:
        out.index = out.index.tz_localize("UTC")
    else:
        out.index = out.index.tz_convert("UTC")
    out.columns = [str(c) for c in out.columns]
    arr = out.to_numpy(dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError("weights() returned NaN or infinite values")
    table = pa.Table.from_pandas(out.astype(float), preserve_index=True)
    with pa.OSFile(str(path), "wb") as sink, pa_ipc.new_file(sink, table.schema) as writer:
        writer.write_table(table)


def _read_df_arrow(path: Path) -> pd.DataFrame:
    with pa.memory_map(str(path), "r") as src:
        table = pa_ipc.open_file(src).read_all()
    return table.to_pandas()


def _run_child(job_dir: Path) -> int:
    from qsp_core.bitemporal import PointInTimeView

    meta = json.loads((job_dir / "meta.json").read_text(encoding="utf-8"))
    code = (job_dir / "candidate.py").read_text(encoding="utf-8")
    as_of = pd.Timestamp(meta["as_of"])
    if as_of.tz is None:
        as_of = as_of.tz_localize("UTC")
    params = meta.get("params") or {}

    # Apply strict OS limits after heavy C-extension imports settle, before executing untrusted code.
    _apply_limits()

    safe_builtins = {name: getattr(builtins, name) for name in _SAFE_BUILTIN_NAMES}
    safe_builtins["__import__"] = _safe_import
    env: dict[str, Any] = {"__builtins__": safe_builtins}
    exec(compile(code, "<candidate>", "exec"), env, env)
    fn = env.get("weights")
    if not callable(fn):
        raise ValueError("candidate module does not define callable weights(view, params=None)")

    # Run base and perturbed frames sequentially and free each immediately to halve peak RSS
    # inside the 768m sandbox container on real 500-stock (~1.36M row) online snapshots.
    base_df = _read_df_arrow(job_dir / "bars.arrow")
    base_view = PointInTimeView(base_df, as_of)
    w_base = fn(base_view, params)
    _write_df_arrow(w_base, job_dir / "weights.arrow")
    del base_df, base_view, w_base
    gc.collect()

    pert_df = _read_df_arrow(job_dir / "bars_perturbed.arrow")
    pert_view = PointInTimeView(pert_df, as_of)
    w_pert = fn(pert_view, params)
    _write_df_arrow(w_pert, job_dir / "weights_perturbed.arrow")
    del pert_df, pert_view, w_pert
    gc.collect()
    return 0


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.stem + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
        os.replace(tmp_name, path)
    except Exception:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def execute_request(req_path: Path) -> None:
    req = json.loads(req_path.read_text(encoding="utf-8"))
    job_id = str(req["job_id"])
    job_dir = Path(req["job_dir"])
    timeout_s = float(req.get("timeout_s", TIMEOUT_S))
    resp_path = SPOOL_DIR / "responses" / f"{job_id}.json"

    t0 = time.perf_counter()
    status = "ok"
    reason = "ok"
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "rnd_alpha_lab.sandbox_worker", "--child", str(job_dir)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode != 0:
            cpu_sig = getattr(signal, "SIGXCPU", 24)
            if proc.returncode in (-cpu_sig, 128 + cpu_sig):
                status = "timeout"
                reason = f"sandbox CPU limit exceeded ({RLIMIT_CPU_S}s)"
            else:
                status = "rejected_sandbox"
                stderr_tail = (proc.stderr or proc.stdout or "").strip().splitlines()
                msg = stderr_tail[-1] if stderr_tail else f"exit code {proc.returncode}"
                reason = f"sandbox execution failed: {msg[:240]}"
    except subprocess.TimeoutExpired:
        status = "timeout"
        reason = f"sandbox wall-clock timeout ({timeout_s:.1f}s)"
    except Exception as exc:
        status = "rejected_sandbox"
        reason = f"sandbox error: {exc.__class__.__name__}: {exc}"
    finally:
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        _write_json_atomic(resp_path, {"job_id": job_id, "status": status, "reason": reason, "latency_ms": dt_ms})
        req_path.unlink(missing_ok=True)


def serve_worker() -> None:
    logging.basicConfig(
        level=os.environ.get("QSP_LOG_LEVEL", "INFO"),
        format='{"ts":"%(asctime)s","level":"%(levelname)s","logger":"%(name)s","msg":"%(message)s"}',
    )
    for sub in ("requests", "responses", "jobs"):
        (SPOOL_DIR / sub).mkdir(parents=True, exist_ok=True)
    READY_PATH.write_text("ready\n", encoding="utf-8")
    log.info("rnd-sandbox ready (spool=%s, timeout=%ss, rlimit_as=%sMB)", SPOOL_DIR, TIMEOUT_S, RLIMIT_AS_MB)

    stop = False

    def _handle_stop(_sig: int, _frame: Any) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    req_dir = SPOOL_DIR / "requests"
    try:
        while not stop:
            pending = sorted(req_dir.glob("*.json"))
            if not pending:
                time.sleep(POLL_S)
                continue
            for req_path in pending:
                if stop:
                    break
                try:
                    execute_request(req_path)
                except Exception:
                    log.exception("failed handling sandbox request %s", req_path.name)
                    req_path.unlink(missing_ok=True)
    finally:
        READY_PATH.unlink(missing_ok=True)


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--child":
        try:
            sys.exit(_run_child(Path(sys.argv[2])))
        except MemoryError as exc:
            print(f"MemoryError: {exc}", file=sys.stderr)
            sys.exit(2)
        except Exception as exc:
            print(f"{exc.__class__.__name__}: {exc}", file=sys.stderr)
            sys.exit(1)
    serve_worker()


if __name__ == "__main__":
    main()
