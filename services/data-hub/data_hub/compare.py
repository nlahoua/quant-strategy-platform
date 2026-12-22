"""compare-engine: cross-strategy analytics over the results store (DuckDB + Arrow).

* run selection with the cross-mode provenance guard
* calendar harmonisation (intersection | union_ffill | weekly | monthly); mixed calendars (crypto every day, equities
  on sessions) are aligned by compounding, and the annualisation follows the observed calendar density (M4)
* cost (bps x turnover) and risk scaling applied *inside the query*, so sliders cost one SQL round trip
* excess returns over the risk-free rate of each run's own snapshot (as known at as_of)
* scorecard (PSR / DSR verdict), LTTB-downsampled curves, correlation matrix
* square-root market impact at a chosen AUM, priced from the per-bar ``impact_unit`` a strategy publishes (M3)
* the Deflated Sharpe's N from the trial ledger and its var(SR) from the run's parameter grid (M3)
* full evaluation (walk-forward, CSCV/PBO, capacity, investment-committee verdict) and the tearsheet (M3)
* factor attribution (Fama-French five factors + momentum from the run's own snapshot, Newey-West) (M4)
"""

from __future__ import annotations

import gc
import math
import threading
from collections import OrderedDict
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import qsp_core.evaluate as evaluate
from qsp_core import diagnostics, stats
from qsp_core.engine import breakeven_cost_bps
from qsp_core.trials import TrialLedger

from .store import SnapshotError, Store, connect

POLICIES = ("intersection", "union_ffill", "weekly", "monthly")
PERIODS_PER_YEAR = {"1h": 365.0 * 24, "1d": 365.0, "1w": 365.0 / 7, "1mo": 12.0}
SESSIONS_PER_YEAR = 252.0  # daily rows of an exchange calendar (equities)
FACTOR_NAMES = ("MKT_RF", "SMB", "HML", "RMW", "CMA", "MOM")
# how each frame column combines when several bars fall onto one row of the common calendar
_AGG = {
    "net": "compound",
    "bench": "compound",
    "gross": "sum",
    "turnover": "sum",
    "impact_unit": "sum",
    "exposure": "mean",
    "net_exposure": "mean",
}


def periods_per_year(index: pd.Index, bucket: str) -> float:
    """Annualisation of a calendar: daily rows are 365 a year for crypto (every day) and 252 for an exchange
    calendar; the observed row density decides, so a crypto-only selection keeps exactly 365."""
    if bucket != "1d" or len(index) < 20:
        return PERIODS_PER_YEAR[bucket]
    span_days = (pd.Timestamp(index[-1]) - pd.Timestamp(index[0])) / pd.Timedelta(days=1)
    density = (len(index) - 1) / max(span_days / 365.25, 1e-9)
    return SESSIONS_PER_YEAR if density < (SESSIONS_PER_YEAR + 365.0) / 2 else PERIODS_PER_YEAR["1d"]


def align(frame: pd.DataFrame, index: pd.Index, how: str = "compound") -> pd.DataFrame:
    """Put rows of ``frame`` onto the common calendar ``index``: a row between two common rows goes to the later
    one (returns are compounded, flows summed, levels averaged); rows before the first or after the last common
    row are outside the common period and dropped. A frame whose rows all lie on ``index`` is only reindexed, so
    a single-calendar selection keeps its numbers bit for bit."""
    if len(index) == 0:
        return frame.iloc[0:0]
    t = frame.index
    inside = (t >= index[0]) & (t <= index[-1])
    sub = frame[inside]
    if sub.index.isin(index).all():
        return sub.reindex(index)
    # rows are sorted by time, so every target row collects a contiguous run of bars: reduce with NumPy
    pos = index.searchsorted(sub.index, side="left")
    starts = np.flatnonzero(np.r_[True, pos[1:] != pos[:-1]])
    vals = sub.to_numpy(dtype=float)
    present = ~np.isnan(vals)
    counts = np.add.reduceat(present.astype(np.int64), starts, axis=0)
    if how == "compound":
        logs = np.log1p(np.maximum(np.where(present, vals, 0.0), -1 + 1e-9))
        agg = np.expm1(np.add.reduceat(logs, starts, axis=0))
    else:
        agg = np.add.reduceat(np.where(present, vals, 0.0), starts, axis=0)
        if how == "mean":
            with np.errstate(invalid="ignore", divide="ignore"):
                agg = agg / counts
    out = np.full((len(index), vals.shape[1]), np.nan)
    out[pos[starts]] = np.where(counts > 0, agg, np.nan)
    return pd.DataFrame(out, index=index, columns=frame.columns)


class MixedModesError(Exception):
    def __init__(self, detail: dict[str, Any]):
        super().__init__("mixed data modes")
        self.detail = detail


class SelectionError(Exception):
    pass


@dataclass
class Params:
    as_of: datetime | None = None
    cost_bps: float = 10.0
    risk_scale: float = 1.0
    calendar_policy: str = "intersection"
    modules: list[str] | None = None
    data_mode: str = "current"  # current | any | <mode>
    runs: list[str] | None = None
    allow_mixed_modes: bool = False
    scope: str = "registered"  # registered = modules currently plugged in | all = everything in the store
    aum: float = 0.0  # capital in dollars for square-root impact; 0 = linear costs only (as before M3)


class CompareEngine:
    def __init__(self, store: Store, registered=lambda: None, ledger: TrialLedger | None = None) -> None:
        self.store = store
        self.registered = registered  # () -> set[str] | None (None = registry unknown, no filter)
        self.ledger = ledger
        self._rf_cache: OrderedDict[str, Any] = OrderedDict()
        self._schema_cache: OrderedDict[str, frozenset[str]] = OrderedDict()
        self._trials_cache: OrderedDict[tuple, pd.DataFrame | None] = OrderedDict()
        self._trials_raw_cache: OrderedDict[tuple, tuple | None] = OrderedDict()
        self._trials_sparse_cache: OrderedDict[tuple, tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self._trials_base_cache: OrderedDict[tuple, tuple[np.ndarray, np.ndarray, np.ndarray]] = OrderedDict()
        self._returns_raw_cache: OrderedDict[tuple, dict[str, Any]] = OrderedDict()
        self._frame_cache: OrderedDict[tuple, dict[str, Any]] = OrderedDict()  # write-once, tightly bounded LRU
        self._summary_cache: OrderedDict[tuple, dict[str, Any]] = OrderedDict()
        self._timeseries_cache: OrderedDict[tuple, dict[str, Any]] = OrderedDict()
        self._validation_cache: OrderedDict[tuple, dict[str, Any]] = OrderedDict()
        self._native: dict[str, str] = {}  # snapshot hash -> data mode it was committed in (manifests are immutable)
        self._lock = threading.Lock()

    @staticmethod
    def _lru_put(cache: OrderedDict, key: Any, value: Any, max_size: int, *, collect: bool = False) -> None:
        evicted = False
        if key in cache:
            cache.move_to_end(key)
        while len(cache) >= max_size:
            cache.popitem(last=False)
            evicted = True
        cache[key] = value
        if collect and evicted:
            gc.collect()

    def _result_cache_key(self, runs: list[dict[str, Any]], p: Params) -> tuple[Any, ...]:
        run_sig = tuple(
            sorted((r["run_id"], len(self.ledger.entries(r["module_id"])) if self.ledger else 0) for r in runs)
        )
        return (
            run_sig,
            p.cost_bps,
            p.risk_scale,
            p.aum,
            naive_utc(p.as_of) if p.as_of else None,
            p.calendar_policy,
            p.data_mode,
            p.allow_mixed_modes,
            p.scope,
        )

    # ---- selection ------------------------------------------------------------------------------
    def origin(self, run: dict[str, Any]) -> str:
        """The data origin the cross-mode guard compares. A replay is keyed by the native mode of its frozen
        snapshot: since snapshots of online and hybrid data can be frozen and replayed (bundles), "replay" alone no
        longer says whether the data are synthetic or real."""
        if run["data_mode"] != "replay":
            return str(run["data_mode"])
        digest = run["snapshot_hash"]
        if digest not in self._native:
            try:
                self._native[digest] = str(self.store.snapshot(digest).get("data_mode", "unknown"))
            except SnapshotError:
                return "replay(unknown)"
        return f"replay({self._native[digest]})"

    def select(self, p: Params) -> list[dict[str, Any]]:
        runs = self.store.runs()
        if p.runs:
            chosen = [r for r in runs if r["run_id"] in p.runs]
            if len(chosen) != len(set(p.runs)):
                raise SelectionError("unknown run_id in selection")
        else:
            state = self.store.state()
            mode = state["mode"] if p.data_mode == "current" else p.data_mode
            current = self.store.current_snapshot(mode) if mode != "any" else None
            plugged = self.registered() if (p.scope == "registered" and not p.modules) else None
            latest: dict[str, dict[str, Any]] = {}
            for r in runs:  # sorted by commit time: the last one wins
                if p.modules and r["module_id"] not in p.modules:
                    continue
                if plugged is not None and r["module_id"] not in plugged:
                    continue
                if mode != "any" and r["data_mode"] != mode:
                    continue
                if current and r["snapshot_hash"] != current:
                    continue
                latest[r["module_id"]] = r
            chosen = list(latest.values())
        modes = {r["module_id"]: self.origin(r) for r in chosen}
        if len(set(modes.values())) > 1 and not p.allow_mixed_modes:
            raise MixedModesError(
                {
                    "error": "mixed_data_modes",
                    "message": "Selected results come from different data modes. Comparing simulated with real or "
                    "replayed data is blocked unless allow_mixed_modes=true.",
                    "modes": modes,
                }
            )
        return sorted(chosen, key=lambda r: r["module_id"])

    # ---- risk-free rate ---------------------------------------------------------------------------
    # FRED DTB3 when available, else the US Treasury 13-week bill rate (same instrument, discount basis)
    def _rf_daily(self, snapshot: str, as_of: pd.Timestamp) -> pd.Series:
        key = f"{snapshot}:{as_of.isoformat()}"
        with self._lock:
            if key in self._rf_cache:
                return self._rf_cache[key]
        try:
            files = self.store.files(snapshot, "macro.us.rates")
        except Exception:
            return pd.Series(dtype=float)
        with connect() as con:
            df = con.execute(
                """
            SELECT event_time, value FROM read_parquet(?)
            WHERE symbol IN ('DTB3', 'TBILL13W') AND knowledge_time <= ? AND event_time <= ?
            QUALIFY row_number() OVER (
                PARTITION BY event_time ORDER BY (symbol = 'DTB3') DESC, knowledge_time DESC
            ) = 1
            ORDER BY event_time
            """,
                [files, as_of.to_pydatetime(), as_of.to_pydatetime()],
            ).df()
        s = (df.set_index("event_time")["value"] / 365.0) if not df.empty else pd.Series(dtype=float)
        with self._lock:
            self._lru_put(self._rf_cache, key, s, 32)
        return s

    # ---- core query --------------------------------------------------------------------------------
    def frame(self, runs: list[dict[str, Any]], p: Params, resolution: str = "1d") -> dict[str, pd.DataFrame]:
        """Bucketed net returns per module, harmonised by the calendar policy.

        Results are write-once, so a frame is cached by its run ids and query parameters: the workbench asks for the
        scorecard and the curves with the same parameters back to back. Callers must not modify the frames."""
        if not runs:
            raise SelectionError("no results match the selection – run a pipeline first (qsp run)")
        if p.calendar_policy not in POLICIES:
            raise SelectionError(f"calendar_policy must be one of {POLICIES}")
        key = (
            tuple(sorted(r["run_id"] for r in runs)),
            p.cost_bps,
            p.risk_scale,
            p.aum,
            naive_utc(p.as_of) if p.as_of else None,
            p.calendar_policy,
            resolution,
        )
        with self._lock:
            hit = self._frame_cache.get(key)
            if hit is not None:
                self._frame_cache.move_to_end(key)
        if hit is not None:
            return hit
        out = self._frame(runs, p, resolution)
        with self._lock:
            self._lru_put(self._frame_cache, key, out, 48)
        return out

    def _returns_raw(self, run_id: str, module_id: str, bucket: str) -> dict[str, Any] | None:
        """Read one immutable returns.parquet into sorted NumPy arrays + bucket starts (write-once cache)."""
        key = (run_id, bucket)
        with self._lock:
            if key in self._returns_raw_cache:
                self._returns_raw_cache.move_to_end(key)
                return self._returns_raw_cache[key]
        path = self.store.result_dir(run_id) / "returns.parquet"
        cols = self._columns([str(path)])
        interval = {"1h": "1 hour", "1d": "1 day", "1w": "1 week", "1mo": "1 month"}[bucket]
        has_imp = "impact_unit" in cols
        has_bench = "benchmark_return" in cols
        extra_sql = ""
        if has_imp:
            extra_sql += ", coalesce(impact_unit, 0.0) AS impact_unit"
        if has_bench:
            extra_sql += ", coalesce(benchmark_return, 0.0) AS benchmark_return"
        # bars are labelled at their close: shift by 1 µs so a bar closing at 00:00 belongs to the day before
        sql = f"""
            SELECT ts,
                   time_bucket(INTERVAL '{interval}', ts - INTERVAL 1 MICROSECOND) AS t,
                   gross_return,
                   turnover,
                   gross_exposure,
                   net_exposure
                   {extra_sql}
            FROM read_parquet($f)
            ORDER BY ts
        """
        with connect() as con:
            df = con.execute(sql, {"f": str(path)}).df()
        if df.empty:
            raw: dict[str, Any] = {
                "module_id": module_id,
                "ts": np.empty(0, dtype="datetime64[ns]"),
                "starts": np.empty(0, dtype=np.int64),
                "labels": pd.DatetimeIndex([]),
                "has_imp": has_imp,
                "has_bench": has_bench,
            }
        else:
            ts_idx = pd.DatetimeIndex(df["ts"].to_numpy())
            if ts_idx.tz is not None:  # compared with as_of, which is naive UTC
                ts_idx = ts_idx.tz_convert("UTC").tz_localize(None)
            label = pd.DatetimeIndex(df["t"].to_numpy())
            codes = label.asi8
            starts = np.flatnonzero(np.r_[True, codes[1:] != codes[:-1]])
            raw = {
                "module_id": module_id,
                "ts": ts_idx.to_numpy("datetime64[ns]"),
                "starts": starts,
                "labels": label[starts],
                "gross": df["gross_return"].to_numpy(dtype=float),
                "turnover": df["turnover"].to_numpy(dtype=float),
                "exposure": df["gross_exposure"].to_numpy(dtype=float),
                "net_exposure": df["net_exposure"].to_numpy(dtype=float),
                "has_imp": has_imp,
                "has_bench": has_bench,
                "impact_unit": df["impact_unit"].to_numpy(dtype=float) if has_imp else None,
                "benchmark_return": df["benchmark_return"].to_numpy(dtype=float) if has_bench else None,
            }
        with self._lock:
            self._lru_put(self._returns_raw_cache, key, raw, 48)
        return raw

    def _frame(self, runs: list[dict[str, Any]], p: Params, resolution: str) -> dict[str, Any]:
        bucket = {"weekly": "1w", "monthly": "1mo"}.get(p.calendar_policy, resolution)
        as_of = naive_utc(p.as_of) if p.as_of else None
        as_of_ns = as_of.to_datetime64() if as_of is not None else None
        raws = [r for run in runs if (r := self._returns_raw(run["run_id"], run["module_id"], bucket)) is not None]
        any_imp = any(r["has_imp"] for r in raws)
        any_bench = any(r["has_bench"] for r in raws)
        names = ["net", "gross", "turnover", "exposure", "net_exposure"]
        if any_imp:
            names.append("impact_unit")
        if any_bench:
            names.append("bench")

        per_mod: dict[str, dict[str, pd.Series]] = {n: {} for n in names}
        s = float(p.risk_scale)
        c_frac = float(p.cost_bps) / 1e4
        imp_mult = (s**1.5) * math.sqrt(float(p.aum)) if (any_imp and p.aum > 0) else 0.0
        any_rows = False

        for raw in raws:
            ts = raw["ts"]
            cut = int(np.searchsorted(ts, as_of_ns, side="right")) if as_of_ns is not None else len(ts)
            if cut == 0:
                continue
            any_rows = True
            starts = raw["starts"]
            n_b = int(np.searchsorted(starts, cut, side="left"))
            b_starts = starts[:n_b]
            b_labels = raw["labels"][:n_b].rename("t")
            mid = raw["module_id"]

            gross = raw["gross"][:cut]
            turn = raw["turnover"][:cut]
            exp = raw["exposure"][:cut]
            nexp = raw["net_exposure"][:cut]
            net_bar = 1.0 + s * (gross - c_frac * turn)
            if imp_mult > 0.0 and raw["has_imp"]:
                net_bar = net_bar - imp_mult * raw["impact_unit"][:cut]
            log_net = np.log(np.maximum(net_bar, 1e-9))

            def _mean_reduce(arr: np.ndarray, _starts: np.ndarray = b_starts) -> np.ndarray:
                valid = np.isfinite(arr)
                cnt = np.add.reduceat(valid.astype(np.int64), _starts)
                sm = np.add.reduceat(np.where(valid, arr, 0.0), _starts)
                with np.errstate(invalid="ignore", divide="ignore"):
                    return np.where(cnt > 0, sm / cnt, np.nan)

            per_mod["net"][mid] = pd.Series(np.expm1(np.add.reduceat(log_net, b_starts)), index=b_labels)
            per_mod["gross"][mid] = pd.Series(np.add.reduceat(gross, b_starts), index=b_labels)
            per_mod["turnover"][mid] = pd.Series(np.add.reduceat(turn, b_starts), index=b_labels)
            per_mod["exposure"][mid] = pd.Series(_mean_reduce(exp), index=b_labels)
            per_mod["net_exposure"][mid] = pd.Series(_mean_reduce(nexp), index=b_labels)
            if raw["has_imp"]:
                per_mod["impact_unit"][mid] = pd.Series(
                    np.add.reduceat(raw["impact_unit"][:cut], b_starts), index=b_labels
                )
            if raw["has_bench"]:
                log_b = np.log(np.maximum(1.0 + raw["benchmark_return"][:cut], 1e-9))
                per_mod["bench"][mid] = pd.Series(np.expm1(np.add.reduceat(log_b, b_starts)), index=b_labels)

        if not any_rows:
            raise SelectionError("no observations up to as_of")
        all_mods = sorted({m for d in per_mod.values() for m in d})
        union_idx = pd.DatetimeIndex(sorted({ts for s in per_mod["net"].values() for ts in s.index}), name="t")
        out: dict[str, Any] = {}
        for n in names:
            frame = pd.DataFrame(per_mod[n]).reindex(index=union_idx, columns=all_mods)
            frame.index.name = "t"
            frame.columns.name = "module_id"
            out[n] = frame
        if p.calendar_policy == "union_ffill":
            bench_cols = set(per_mod.get("bench", {}))
            filled: dict[str, Any] = {}
            for n, v in out.items():
                if n in ("net", "gross", "turnover", "impact_unit"):
                    filled[n] = v.fillna(0.0)
                elif n == "bench":
                    b_df = v.copy()
                    for col in bench_cols:
                        if col in b_df.columns:
                            s_col = b_df[col]
                            first_ok = s_col.first_valid_index()
                            last_ok = s_col.last_valid_index()
                            if first_ok is not None and last_ok is not None:
                                b_df.loc[first_ok:last_ok, col] = s_col.loc[first_ok:last_ok].fillna(0.0)
                    filled[n] = b_df
                else:
                    filled[n] = v
            out = filled
        else:  # intersection (also for weekly / monthly buckets)
            keep = out["net"].notna().all(axis=1)
            if keep.all() or out["net"].shape[1] == 1:
                out = {n: v[keep] for n, v in out.items()}
            else:  # mixed calendars: compound the bars between two common rows into the later one
                common = out["net"].index[keep]
                if len(common) == 0:
                    raise SelectionError("the selected strategies have no period in common")
                out = {n: align(v, common, _AGG[n]) for n, v in out.items()}
        out["bucket"] = bucket
        out["ppy"] = periods_per_year(out["net"].index, bucket)
        return out

    def _columns(self, files: list[str]) -> frozenset[str]:
        """Columns present in any of the result files (optional columns are additive since M3)."""
        cols: set[str] = set()
        for f in files:
            if f not in self._schema_cache:
                self._lru_put(self._schema_cache, f, frozenset(pq.read_schema(f).names), 64)
            cols |= self._schema_cache[f]
        return frozenset(cols)

    # ---- trials (parameter grid) -----------------------------------------------------------------------
    def trials_frame(self, run: dict[str, Any], p: Params, bucket: str) -> pd.DataFrame | None:
        """Bucketed net returns of every configuration of the run's grid at the selected costs.

        Results are write-once, so the raw per-bar matrix is read once per run and bucket; costs, risk scale and
        as_of are then applied in NumPy (a cost-slider step costs milliseconds, not a Parquet scan)."""
        raw = self._trials_raw(run["run_id"], bucket)
        if raw is None:
            return None
        as_of = naive_utc(p.as_of) if p.as_of else None
        key = (run["run_id"], p.cost_bps, p.risk_scale, as_of, bucket)
        with self._lock:
            if key in self._trials_cache:
                self._trials_cache.move_to_end(key)
                return self._trials_cache[key]
        ts, starts, labels, configs, gross, turnover = raw
        raw_key = (run["run_id"], bucket)
        base_key = (run["run_id"], p.risk_scale, as_of, bucket)
        with self._lock:
            sparse = self._trials_sparse_cache.get(raw_key)
            base = self._trials_base_cache.get(base_key)
        if sparse is None:
            t_rows = np.flatnonzero((turnover != 0.0).any(axis=1))
            t_buckets = np.searchsorted(starts, t_rows, side="right") - 1
            sparse = (t_rows, t_buckets)
            with self._lock:
                self._lru_put(self._trials_sparse_cache, raw_key, sparse, 32)
        t_rows, t_buckets = sparse
        if base is None:
            present = ~np.isnan(gross)
            if as_of is not None:
                present &= (ts <= as_of.to_datetime64())[:, None]
            with np.errstate(invalid="ignore"):
                log0 = np.log(np.maximum(1.0 + p.risk_scale * gross, 1e-9))
            log0 = np.where(present, log0, 0.0)
            base_sums = np.add.reduceat(log0, starts, axis=0)
            counts = np.add.reduceat(present.astype(np.int64), starts, axis=0)
            base_t_log = log0[t_rows] if t_rows.size else np.empty((0, gross.shape[1]), dtype=float)
            base = (base_sums, counts, base_t_log)
            with self._lock:
                self._lru_put(self._trials_base_cache, base_key, base, 48)

        base_sums, counts, base_t_log = base
        if p.cost_bps == 0.0 or t_rows.size == 0:
            sums = base_sums
        else:
            t_present = ~np.isnan(gross[t_rows])
            if as_of is not None:
                t_present &= (ts[t_rows] <= as_of.to_datetime64())[:, None]
            with np.errstate(invalid="ignore"):
                new_t_log = np.log(
                    np.maximum(1.0 + p.risk_scale * (gross[t_rows] - p.cost_bps / 1e4 * turnover[t_rows]), 1e-9)
                )
            new_t_log = np.where(t_present, new_t_log, 0.0)
            sums = base_sums.copy()
            np.add.at(sums, t_buckets, new_t_log - base_t_log)

        net = np.where(counts > 0, np.expm1(sums), np.nan)
        keep = counts.any(axis=1)
        m = pd.DataFrame(net[keep], index=labels[keep].rename("t"), columns=configs)
        m.columns.name = "config_id"
        m = m if len(m) else None
        with self._lock:
            self._lru_put(self._trials_cache, key, m, 96)
        return m

    def _trials_raw(self, run_id: str, bucket: str) -> tuple | None:
        """Per-bar gross return and turnover of every configuration (rows sorted by time, one column per config)
        plus the row offsets of each calendar bucket, labelled exactly as the scorecard query labels them."""
        key = (run_id, bucket)
        with self._lock:
            if key in self._trials_raw_cache:
                self._trials_raw_cache.move_to_end(key)
                return self._trials_raw_cache[key]
        path = self.store.result_dir(run_id) / "trials.parquet"
        if not path.exists():
            return None
        interval = {"1h": "1 hour", "1d": "1 day", "1w": "1 week", "1mo": "1 month"}[bucket]
        sql = f"""
            SELECT ts, time_bucket(INTERVAL '{interval}', ts - INTERVAL 1 MICROSECOND) AS t,
                   config_id, gross_return, turnover
            FROM read_parquet($f) ORDER BY ts
        """
        with connect() as con:
            df = con.execute(sql, {"f": str(path)}).df()
        if df.empty:
            return None
        # O(N) sorted NumPy index-scatter instead of two DataFrame.pivot() calls (fast on 5-min grids)
        ts_vals = df["ts"].to_numpy()
        cfg_vals = df["config_id"].astype(str).to_numpy()
        gross_vals = df["gross_return"].to_numpy(dtype=float)
        turn_vals = np.nan_to_num(df["turnover"].to_numpy(dtype=float))

        u_ts, first_idx, row_idx = np.unique(ts_vals, return_index=True, return_inverse=True)
        u_cfg, col_idx = np.unique(cfg_vals, return_inverse=True)
        n_rows, n_cols = len(u_ts), len(u_cfg)
        gross_mat = np.full((n_rows, n_cols), np.nan, dtype=float)
        turn_mat = np.zeros((n_rows, n_cols), dtype=float)
        gross_mat[row_idx, col_idx] = gross_vals
        turn_mat[row_idx, col_idx] = turn_vals

        label = pd.DatetimeIndex(df["t"].iloc[first_idx].to_numpy())
        codes = label.asi8
        starts = np.flatnonzero(np.r_[True, codes[1:] != codes[:-1]])
        ts_idx = pd.DatetimeIndex(u_ts)
        if ts_idx.tz is not None:  # compared with as_of, which is naive UTC
            ts_idx = ts_idx.tz_convert("UTC").tz_localize(None)
        raw = (
            ts_idx.to_numpy("datetime64[ns]"),
            starts,
            label[starts],
            [str(c) for c in u_cfg],
            gross_mat,
            turn_mat,
        )
        traded_rows = np.flatnonzero((turn_mat != 0.0).any(axis=1))
        traded_buckets = np.searchsorted(starts, traded_rows, side="right") - 1
        with self._lock:
            while len(self._trials_raw_cache) >= 32:
                evict_key, _ = self._trials_raw_cache.popitem(last=False)
                self._trials_sparse_cache.pop(evict_key, None)
            self._trials_raw_cache[key] = raw
            self._trials_sparse_cache[key] = (traded_rows, traded_buckets)
        return raw

    def trial_sharpes(self, run_id: str, cost_bps: float = 10.0) -> dict[str, tuple[float | None, int]]:
        """Per-period (daily) Sharpe of every configuration at a reference cost, as recorded in the ledger."""
        m = self.trials_frame({"run_id": run_id}, Params(cost_bps=cost_bps), "1d")
        if m is None:
            return {}
        out: dict[str, tuple[float | None, int]] = {}
        for cid in m.columns:
            sr = stats.sharpe_per_period(m[cid].to_numpy())
            out[str(cid)] = (sr if math.isfinite(sr) else None, int(m[cid].notna().sum()))
        return out

    def trial_stats(self, run: dict[str, Any], p: Params, index: pd.Index, bucket: str, rf: np.ndarray) -> dict:
        """N from the ledger (distinct configurations ever evaluated, at least the declared trials) and var(SR)
        from the run's grid on the same calendar, costs and excess-return basis as the scorecard."""
        declared = int(run.get("trials", 1))
        summary = self.ledger.summary(run["module_id"], declared) if self.ledger else {"n_trials": declared}
        m = self.trials_frame(run, p, bucket)
        var_sr = None
        if m is not None and m.shape[1] >= 2:
            aligned = align(m, pd.Index(index)).fillna(0.0).sub(rf, axis=0)
            arr = aligned.to_numpy(dtype=float)
            if arr.shape[0] >= 2 and np.isfinite(arr).all():
                sd = arr.std(axis=0, ddof=1)
                means = arr.mean(axis=0)
                with np.errstate(divide="ignore", invalid="ignore"):
                    col_sr = np.where(sd > 0, means / sd, np.nan)
                valid_sr = col_sr[np.isfinite(col_sr)]
                var_sr = float(np.var(valid_sr, ddof=1)) if valid_sr.size >= 2 else None
            else:
                srs = [stats.sharpe_per_period(arr[:, j]) for j in range(arr.shape[1])]
                srs = [x for x in srs if math.isfinite(x)]
                var_sr = float(np.var(srs, ddof=1)) if len(srs) >= 2 else None
        if var_sr is None:
            var_sr = summary.get("var_sr")
        return {**summary, "var_sr": var_sr, "grid_size": int(m.shape[1]) if m is not None else 0}

    def _rf_for(self, run: dict[str, Any], index: pd.DatetimeIndex, bucket: str, as_of: pd.Timestamp) -> np.ndarray:
        daily = self._rf_daily(run["snapshot_hash"], as_of)
        if daily.empty:
            return np.zeros(len(index))
        daily = daily.reindex(pd.date_range(daily.index.min(), max(daily.index.max(), index.max()), freq="1D")).ffill()
        if bucket == "1h":
            return daily.reindex(index.floor("1D")).fillna(0.0).to_numpy() / 24.0
        if bucket == "1d":  # a row after a weekend (exchange calendar) earns the rate of every calendar day
            days = index.floor("1D")
            gap = np.r_[1.0, ((days[1:] - days[:-1]) / pd.Timedelta(days=1)).to_numpy(float)] if len(days) else []
            return daily.reindex(days).fillna(0.0).to_numpy() * np.maximum(gap, 1.0)
        days = 7 if bucket == "1w" else 30.4
        return daily.reindex(index.floor("1D")).fillna(0.0).to_numpy() * days

    # ---- endpoints ---------------------------------------------------------------------------------
    def summary(self, p: Params) -> dict[str, Any]:
        runs = self.select(p)
        cache_key = self._result_cache_key(runs, p)
        with self._lock:
            hit = self._summary_cache.get(cache_key)
            if hit is not None:
                self._summary_cache.move_to_end(cache_key)
        if hit is not None:
            return hit
        fr = self.frame(runs, p)
        net, bucket = fr["net"], fr["bucket"]
        ppy = fr["ppy"]
        as_of = naive_utc(p.as_of) if p.as_of else pd.Timestamp(net.index.max())
        years = max(len(net) / ppy, 1e-9)
        rf_by_snap: dict[str, np.ndarray] = {}
        rows = []
        for run in runs:
            mid = run["module_id"]
            if mid not in net.columns:
                continue
            r = net[mid].to_numpy()
            snap = run["snapshot_hash"]
            rf = rf_by_snap.get(snap)
            if rf is None:
                rf = self._rf_for(run, net.index, bucket, as_of)
                rf_by_snap[snap] = rf
            gross_r = p.risk_scale * fr["gross"][mid].to_numpy(dtype=float)
            gross_sr = stats.sharpe(gross_r - rf, ppy)
            raw_wf = ((run.get("params") or {}).get("diagnostics") or {}).get("waterfall")
            trials = self.trial_stats(run, p, net.index, bucket, rf)
            k = stats.kpis(r, ppy, rf=rf, n_trials=int(trials["n_trials"]), var_sr=trials["var_sr"])
            k.update(
                {
                    "trials": trials,
                    "has_impact_model": "impact_unit" in fr,
                    "module_id": mid,
                    "label": run.get("label", mid),
                    "color": run.get("color"),
                    "gross_sharpe": gross_sr,
                    "breakeven_cost_bps": breakeven_cost_bps(
                        fr["gross"][mid].to_numpy(), fr["turnover"][mid].to_numpy()
                    ),
                    "ann_turnover": float(fr["turnover"][mid].sum() / years),
                    "avg_gross_exposure": float(fr["exposure"][mid].mean()),
                    "provenance": {**_provenance(run), "data_origin": self.origin(run)},
                }
            )
            if isinstance(raw_wf, list) and raw_wf:
                k["waterfall"] = [_finite(w) if isinstance(w, dict) else w for w in raw_wf]
            rows.append(_finite(k))
        out = {
            "params": _params(p, bucket),
            "mixed_data_modes": len({self.origin(r) for r in runs}) > 1,
            "period": {
                "start": str(net.index.min()),
                "end": str(net.index.max()),
                "n": len(net),
                "periods_per_year": ppy,
            },
            "strategies": rows,
        }
        with self._lock:
            self._lru_put(self._summary_cache, cache_key, out, 48)
        return out

    def timeseries(self, p: Params, max_points: int = 1200, resolution: str = "1d") -> dict[str, Any]:
        runs = self.select(p)
        cache_key = (self._result_cache_key(runs, p), max_points, resolution)
        with self._lock:
            hit = self._timeseries_cache.get(cache_key)
            if hit is not None:
                self._timeseries_cache.move_to_end(cache_key)
        if hit is not None:
            return hit
        fr = self.frame(runs, p, resolution=resolution)
        net = fr["net"]
        # epoch seconds (bucket start); unit-safe: pandas 3 may store datetimes as us, not ns
        x = ((net.index - pd.Timestamp(0)) / pd.Timedelta(seconds=1)).to_numpy(dtype=float)
        out = []
        for run in runs:
            mid = run["module_id"]
            if mid not in net.columns:
                continue
            r = net[mid].fillna(0.0).to_numpy()
            eq = stats.equity_curve(r)
            dd = stats.drawdown(r)
            ex, ey = stats.lttb(x, eq, max_points)
            dx, dy = stats.lttb(x, dd, max_points)
            out.append(
                {
                    "module_id": mid,
                    "label": run.get("label", mid),
                    "color": run.get("color"),
                    "data_mode": run["data_mode"],
                    "points_raw": len(x),
                    "equity": {"t": ex.tolist(), "v": ey.tolist()},
                    "drawdown": {"t": dx.tolist(), "v": dy.tolist()},
                }
            )
        result = {
            "params": _params(p, fr["bucket"]),
            "max_points": max_points,
            "mixed_data_modes": len({self.origin(r) for r in runs}) > 1,
            "series": out,
        }
        with self._lock:
            self._lru_put(self._timeseries_cache, cache_key, result, 48)
        return result

    def evaluation(self, module_id: str, p: Params, bootstrap: int = 1000, common: bool = False) -> dict[str, Any]:
        """The full evaluation of one strategy (scorecard by category, walk-forward, CSCV/PBO, capacity, factor
        attribution, verdict).

        By default on the strategy's own calendar (its full history); with ``common`` on the common calendar of the
        whole selection (aligned like the scorecard), so the scorecard's columns and its committee decision use the
        same numbers."""
        runs = self.select(p)
        run = next((r for r in runs if r["module_id"] == module_id), None)
        if run is None:
            raise SelectionError(f"no result of {module_id} matches the selection")
        frames = self._scenario_frames(runs if common else [run], p)
        doc = self._evaluate(run, p, frames, bootstrap)
        doc["calendar"] = f"common ({p.calendar_policy} of the selection)" if common else "own"
        return doc

    def _scenario_frames(self, runs: list[dict[str, Any]], p: Params) -> dict[float, dict[str, Any]]:
        """Frames at the base cost, frictionless and twice the cost (the evaluation's cost scenarios)."""
        out = {p.cost_bps: self.frame(runs, p)}
        for c in (0.0, 2 * p.cost_bps):
            if c not in out:
                out[c] = self.frame(runs, replace(p, cost_bps=c))
        return out

    def _evaluate(
        self, run: dict[str, Any], p: Params, frames: dict[float, dict[str, Any]], bootstrap: int
    ) -> dict[str, Any]:
        module_id = run["module_id"]
        fr = frames[p.cost_bps]
        bucket, ppy = fr["bucket"], fr["ppy"]
        idx = pd.DatetimeIndex(fr["net"].index)
        as_of = naive_utc(p.as_of) if p.as_of else pd.Timestamp(idx.max())
        rf = self._rf_for(run, idx, bucket, as_of)

        def col(name: str) -> np.ndarray | None:
            return fr[name][module_id].to_numpy(dtype=float) if name in fr else None

        scenarios = [
            (name, c, frames[c]["net"][module_id].to_numpy(dtype=float))
            for name, c in (("frictionless", 0.0), ("base", p.cost_bps), ("stress 2×", 2 * p.cost_bps))
        ]
        trials = self.trials_frame(run, p, bucket)
        raw_params = run.get("params") or {}
        raw_grid = raw_params.get("grid")
        param_grid = raw_grid if isinstance(raw_grid, dict) else None
        params = {k: v for k, v in raw_params.items() if k != "grid"}
        inp = evaluate.Inputs(
            module_id=module_id,
            index=idx,
            gross=fr["gross"][module_id].to_numpy(dtype=float),
            turnover=fr["turnover"][module_id].to_numpy(dtype=float),
            periods_per_year=ppy,
            bucket=bucket,
            cost_bps=p.cost_bps,
            label=run.get("label", module_id),
            color=run.get("color"),
            risk_scale=p.risk_scale,
            aum=p.aum,
            gross_exposure=col("exposure"),
            net_exposure=col("net_exposure"),
            impact_unit=col("impact_unit"),
            benchmark=col("bench"),
            rf=rf,
            trials_net=align(trials, idx) if trials is not None else None,
            trial_summary=self.trial_stats(run, p, idx, bucket, rf),
            provenance={**_provenance(run), "data_origin": self.origin(run)},
            params=params,
            param_grid=param_grid,
            diagnostics=dict((run.get("params") or {}).get("diagnostics") or {}),
            net=col("net"),
            scenarios=scenarios,
            bootstrap=bootstrap,
            factors=self._factors_for(run, idx, bucket, as_of),
        )
        doc = evaluate.evaluate(inp)
        doc["params_query"] = _params(p, bucket)
        return doc

    def validation(self, p: Params) -> dict[str, Any]:
        """Scorecard columns that need the grid: PBO, OOS/IS Sharpe, capacity and the committee decision – on the
        common calendar of the selection, aligned exactly like the scorecard."""
        rows = []
        runs = self.select(p)
        cache_key = self._result_cache_key(runs, p)
        with self._lock:
            hit = self._validation_cache.get(cache_key)
        if hit is not None:
            return hit
        frames = self._scenario_frames(runs, p) if runs else {}
        for run in runs:
            mid = run["module_id"]
            if mid not in frames[p.cost_bps]["net"].columns:
                continue
            d = self._evaluate(run, p, frames, bootstrap=0)
            rows.append(
                {
                    "module_id": mid,
                    "dsr": d["kpis"]["robustness"]["dsr"],
                    "sharpe": d["kpis"]["performance"]["sharpe"],
                    "pbo": d["pbo"].get("pbo"),
                    "prob_oos_loss": d["pbo"].get("prob_oos_loss"),
                    "oos_is_sharpe": d["walk_forward"].get("oos_is_sharpe"),
                    "walk_forward_windows": len(d["walk_forward"].get("windows") or []),
                    "capacity_half_sharpe": d["capacity"].get("capacity_half_sharpe"),
                    "n_trials": d["trials"].get("n_trials"),
                    "grid_size": d["trials"].get("grid_size"),
                    "criteria": d["verdict"]["criteria"],
                    "decision": d["verdict"]["decision"],
                }
            )
        out = {"params": _params(p, "1d"), "strategies": rows}
        with self._lock:
            self._lru_put(self._validation_cache, cache_key, out, 16)
        return out

    # ---- factor attribution ------------------------------------------------------------------------
    def _factors_daily(self, snapshot: str, as_of: pd.Timestamp) -> pd.DataFrame:
        """Daily FF5 + momentum returns of the run's own snapshot, latest vintage known at as_of."""
        key = f"factors:{snapshot}:{as_of.isoformat()}"
        with self._lock:
            if key in self._rf_cache:
                return self._rf_cache[key]  # type: ignore[return-value]
        try:
            files = self.store.files(snapshot, "equities.us.factors")
        except Exception:
            files = []
        df = pd.DataFrame()
        if files:
            with connect() as con:
                df = con.execute(
                    """
                SELECT event_time, symbol, value FROM read_parquet(?)
                WHERE knowledge_time <= ? AND event_time <= ?
                QUALIFY row_number() OVER (PARTITION BY symbol, event_time ORDER BY knowledge_time DESC) = 1
                """,
                    [files, as_of.to_pydatetime(), as_of.to_pydatetime()],
                ).df()
        if not df.empty:
            df["event_time"] = pd.DatetimeIndex(df["event_time"]).map(naive_utc)
            df = df.pivot(index="event_time", columns="symbol", values="value").sort_index()
            df = df[[c for c in FACTOR_NAMES if c in df.columns]].dropna()
        with self._lock:
            self._lru_put(self._rf_cache, key, df, 16)
        return df

    def _factors_for(
        self, run: dict[str, Any], index: pd.DatetimeIndex, bucket: str, as_of: pd.Timestamp
    ) -> pd.DataFrame | None:
        """Factor returns compounded onto the rows of ``index`` (each factor day goes to the row whose bucket
        contains it); rows after the last published factor day are NaN (the library lags by about two months)."""
        daily = self._factors_daily(run["snapshot_hash"], as_of)
        if daily.empty or len(index) < 2:
            return None
        step = {"1h": pd.Timedelta(hours=1), "1d": pd.Timedelta(days=1), "1w": pd.Timedelta(days=7)}.get(
            bucket, pd.Timedelta(days=31)
        )
        days = daily.index
        pos = index.searchsorted(days, side="right") - 1
        ok = (pos >= 0) & (days < index[-1] + step)
        if not ok.any():
            return None
        sub = daily[ok]
        with np.errstate(invalid="ignore"):
            out = np.expm1(np.log1p(sub).groupby(index[pos[ok]]).sum())
        out = out.reindex(index).fillna(0.0)
        out.loc[(index < days[0]) | (index > days[-1])] = np.nan
        return out

    def correlations(self, p: Params) -> dict[str, Any]:
        runs = self.select(p)
        net = self.frame(runs, p)["net"]
        corr = net.corr()
        labels = list(corr.columns)
        return {
            "params": _params(p, "1d"),
            "modules": labels,
            "matrix": [[_f(corr.loc[a, b]) for b in labels] for a in labels],
            "n_obs": len(net),
        }

    def compare_diff(self, champion: str, challenger: str, p: Params) -> dict[str, Any]:
        """Paired Champion vs. Challenger Sharpe diff (JKM/LW-HAC), causal regimes, and multi-strategy matrices."""
        runs = self.select(p)
        run_map = {r["module_id"]: r for r in runs}
        if champion not in run_map:
            raise SelectionError(f"champion module {champion!r} not in active selection")
        if challenger not in run_map:
            raise SelectionError(f"challenger module {challenger!r} not in active selection")
        fr = self.frame(runs, p)
        net = fr["net"]
        if champion not in net.columns or challenger not in net.columns:
            raise SelectionError("selected strategies have no overlapping return observations")
        bucket, ppy = fr["bucket"], fr["ppy"]
        idx = pd.DatetimeIndex(net.index)
        as_of = naive_utc(p.as_of) if p.as_of else pd.Timestamp(idx.max())
        run_a, run_b = run_map[champion], run_map[challenger]
        rf = self._rf_for(run_a, idx, bucket, as_of)
        r_a = net[champion].to_numpy(dtype=float)
        r_b = net[challenger].to_numpy(dtype=float)
        turn_a = fr["turnover"][champion].to_numpy(dtype=float) if "turnover" in fr else None
        turn_b = fr["turnover"][challenger].to_numpy(dtype=float) if "turnover" in fr else None
        bench_df = fr.get("bench")
        bench_a = (
            bench_df[champion].to_numpy(dtype=float) if bench_df is not None and champion in bench_df.columns else None
        )
        bench_b = (
            bench_df[challenger].to_numpy(dtype=float)
            if bench_df is not None and challenger in bench_df.columns
            else None
        )

        def _valid_ref(arr: np.ndarray | None) -> bool:
            return bool(
                arr is not None
                and int(np.isfinite(arr).sum()) >= diagnostics.VOL_MIN_BARS
                and float(np.nanstd(arr, ddof=1)) > 1e-12
            )

        shared_bench: np.ndarray | None = bench_a if _valid_ref(bench_a) else (bench_b if _valid_ref(bench_b) else None)
        ref_series: np.ndarray | None = shared_bench

        diff = diagnostics.champion_challenger_diff(
            idx,
            r_a,
            r_b,
            label_a=str(run_a.get("label", champion)),
            label_b=str(run_b.get("label", challenger)),
            rf=rf,
            periods_per_year=ppy,
            turnover_a=turn_a,
            turnover_b=turn_b,
        )
        regime_a = diagnostics.regime_decomposition(r_a, rf=rf, periods_per_year=ppy, benchmark=shared_bench)
        regime_b = diagnostics.regime_decomposition(r_b, rf=rf, periods_per_year=ppy, benchmark=shared_bench)
        regime_corrs = diagnostics.multi_strategy_regime_correlations(net, reference_series=ref_series)
        return evaluate.clean(
            {
                "params": _params(p, bucket),
                "period": {
                    "start": str(idx.min()),
                    "end": str(idx.max()),
                    "n": len(idx),
                    "bucket": bucket,
                    "periods_per_year": ppy,
                },
                "champion": champion,
                "challenger": challenger,
                "modules": [
                    {"module_id": r["module_id"], "label": str(r.get("label", r["module_id"]))}
                    for r in runs
                    if r["module_id"] in net.columns
                ],
                "mixed_data_modes": len({self.origin(r) for r in runs}) > 1,
                "diff": diff,
                "regime_champion": regime_a,
                "regime_challenger": regime_b,
                "regime_correlations": regime_corrs,
            }
        )


def naive_utc(ts: Any) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    return t.tz_convert("UTC").tz_localize(None) if t.tzinfo is not None else t


def _provenance(run: dict[str, Any]) -> dict[str, Any]:
    keys = ("data_mode", "snapshot_hash", "rng_seed", "module_version", "run_id", "as_of", "created_at")
    return {k: run.get(k) for k in keys}


def _params(p: Params, bucket: str) -> dict[str, Any]:
    return {
        "as_of": p.as_of.isoformat() if p.as_of else None,
        "cost_bps": p.cost_bps,
        "risk_scale": p.risk_scale,
        "aum": p.aum,
        "scope": p.scope,
        "calendar_policy": p.calendar_policy,
        "bucket": bucket,
        "data_mode": p.data_mode,
        "allow_mixed_modes": p.allow_mixed_modes,
    }


def _f(v: Any) -> Any:
    if isinstance(v, float | np.floating):
        return float(v) if math.isfinite(v) else None
    return v


def _finite(d: dict[str, Any]) -> dict[str, Any]:
    return {k: (_finite(v) if isinstance(v, dict) else _f(v)) for k, v in d.items()}
