"""Milestone M8.6 (Gate G14) unit, reference-parity, causality & endpoint tests.

Covers:
1. Reference parity <= 1e-10 against scipy.signal / numpy / csgraph for:
   - causal IIR low-pass (Butterworth & Bessel via sosfilt)
   - Bode frequency response & group delay (freqz_sos / group_delay)
   - Welch PSD & normalized Shannon spectral entropy
   - Mantegna Minimum Spanning Tree (csgraph.minimum_spanning_tree)
   - 2-state local-linear-trend Kalman filter (matrix recursion & vectorized panel)
2. Exact Haar MODWT additive reconstruction.
3. Bit-identical future-perturbation causality (max_abs_diff == 0.0) across EVERY
   causal operator in ``qsp_core.dsp``, ``regime_pulse``, and ALL 6 configurations of
   ``strat-dsp-kalman``'s parameter grid.
4. Static source audit forbidding ``filtfilt`` / ``sosfiltfilt`` everywhere outside
   ``qsp_core.dsp#zero_phase_iir_diagnostic``.
5. Marchenko-Pastur RMT covariance symmetry, noise bulk shrinkage, and strict SPD
   (min_eig > 0) including rank-deficient T < N matrices.
6. ``GET /v1/dsp/indices`` returns 400 without ``as_of``, 401 without token,
   403 ``holdout_protected`` for R&D ceiling violations, and causal 200 with all 5 indices.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from dsp_kalman import logic as dsp_logic
from fastapi.testclient import TestClient
from qsp_core import dsp, math_spec, regime, sim
from qsp_core.arrowio import frame_to_table, table_to_ipc
from qsp_core.bitemporal import PointInTimeView
from qsp_core.contract import CAPABILITY_SCHEMAS
from qsp_core.portfolio import estimate_cov, marchenko_pastur_cov
from scipy import signal
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree

ROOT = Path(__file__).resolve().parents[2]


# --------------------------------------------------------------------------------------------------
# 1. Reference parity (<= 1e-10)
# --------------------------------------------------------------------------------------------------


def test_iir_lowpass_parity_against_scipy_sosfilt() -> None:
    rng = np.random.default_rng(7)
    x = np.cumsum(rng.normal(0.0, 0.02, 240)) + 4.0
    cutoff = 20.0
    wn = 2.0 / cutoff
    for kind, builder in (
        ("butterworth", lambda: signal.butter(2, wn, btype="low", output="sos")),
        ("bessel", lambda: signal.bessel(2, wn, btype="low", norm="phase", output="sos")),
    ):
        sos = builder()
        zi = signal.sosfilt_zi(sos) * x[0]
        ref, _ = signal.sosfilt(sos, x, zi=zi)
        got = np.asarray(dsp.causal_iir_lowpass(x, cutoff_period=cutoff, kind=kind, order=2), dtype=float)
        assert np.max(np.abs(got - ref)) <= 1e-12


def test_bode_group_delay_parity_against_scipy() -> None:
    bode = dsp.bode_group_delay(cutoff_period=20.0, order=2, n_freqs=128)
    w = bode["omega"]
    sos = signal.butter(2, 2.0 / 20.0, btype="low", output="sos")
    _, h = signal.sosfreqz(sos, worN=w)
    ref_mag = 20.0 * np.log10(np.maximum(np.abs(h), 1e-12))
    b, a = signal.sos2tf(sos)
    _, ref_gd = signal.group_delay((b, a), w=w)
    assert np.max(np.abs(bode["butterworth_mag_db"] - ref_mag)) <= 1e-12
    assert np.max(np.abs(bode["butterworth_gd"] - np.real(ref_gd))) <= 1e-12
    assert np.allclose(bode["sma_gd"], 9.5, atol=1e-12)


def test_welch_psd_and_rolling_entropy_parity() -> None:
    rng = np.random.default_rng(19)
    r = rng.normal(0.0, 0.015, 160)
    freqs_ref, psd_ref = signal.welch(r[-64:], fs=1.0, window="hann", nperseg=32, detrend="constant")
    snap = dsp.welch_psd_snapshot(r[-64:], nperseg=32)
    assert np.max(np.abs(snap["freqs"] - freqs_ref)) <= 1e-12
    assert np.max(np.abs(snap["psd"] - psd_ref)) <= 1e-12

    # Rolling entropy at last index must match scipy.signal.welch on r[-64:]
    roll = dsp.rolling_welch_entropy(r, window=64, nperseg=32)
    assert abs(roll["spectral_entropy"][-1] - snap["spectral_entropy"]) <= 1e-10
    assert abs(roll["snr_db"][-1] - snap["snr_db"]) <= 1e-10


def test_mst_parity_against_scipy_csgraph() -> None:
    rng = np.random.default_rng(11)
    x = rng.normal(0.0, 1.0, (120, 6))
    corr = np.corrcoef(x, rowvar=False)
    dist = np.sqrt(np.maximum(0.0, 2.0 * (1.0 - corr)))
    ref = minimum_spanning_tree(csr_matrix(np.triu(dist + 1e-12, k=1)))
    mst = dsp.correlation_mst(corr, labels=[f"A{i}" for i in range(6)])
    assert len(mst["edges"]) == 5
    got_sum = sum(e["distance"] for e in mst["edges"])
    ref_sum = float(ref.sum()) - 5 * 1e-12
    assert abs(got_sum - ref_sum) <= 1e-10


def test_kalman_vectorized_matches_1d_exact() -> None:
    rng = np.random.default_rng(23)
    idx = pd.date_range("2024-01-01", periods=100, freq="B", tz="UTC")
    a = np.cumsum(rng.normal(0.0005, 0.015, 100)) + 4.0
    b = np.cumsum(rng.normal(-0.0002, 0.02, 100)) + 3.5
    b[:10] = np.nan
    b[45:48] = np.nan
    panel = pd.DataFrame({"A": a, "B": b}, index=idx)
    vec = dsp.kalman_trend(panel, q=1e-3, r_obs=1e-2)
    for col in ("A", "B"):
        one = dsp.kalman_trend_1d(panel[col].to_numpy(), q=1e-3, r_obs=1e-2)
        np.testing.assert_allclose(vec["level"][col].to_numpy(), one["level"], atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(vec["velocity"][col].to_numpy(), one["velocity"], atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(vec["velocity_z"][col].to_numpy(), one["velocity_z"], atol=1e-12, equal_nan=True)


def test_haar_modwt_sum_and_energy_shares() -> None:
    rng = np.random.default_rng(31)
    x = rng.normal(0.0, 0.02, 128)
    out = dsp.causal_modwt(x, wavelet="haar", levels=3, energy_span=16)
    # Energy shares must sum to 1.0 at every valid index
    sums = np.sum(out["energy_shares"], axis=0)
    assert np.allclose(sums, 1.0, atol=1e-12)
    assert out["details"].shape == (3, 128)
    # Exact causal Haar additive reconstruction: sum(W_j) + V_J == x
    # Note: MODWT Haar has W_j = 0.5*(V_{j-1,t} - V_{j-1,t-step}), V_j = 0.5*(V_{j-1,t} + V_{j-1,t-step}),
    # so W_j + V_j = V_{j-1,t} EXACTLY at every sample t!
    recon = np.sum(out["details"], axis=0) + out["smooth"]
    assert np.max(np.abs(recon - x)) <= 1e-14


# --------------------------------------------------------------------------------------------------
# 2. Bit-identical future-perturbation causality across all operators & all 6 grid configs
# --------------------------------------------------------------------------------------------------


def test_all_dsp_operators_future_perturbation_bit_identical() -> None:
    rng = np.random.default_rng(99)
    n = 220
    cut = 140
    ret_a = rng.normal(0.0004, 0.015, n)
    ret_b = ret_a.copy()
    ret_b[cut:] += rng.normal(0.5, 0.8, n - cut)  # massive future shock
    px_a = np.cumsum(ret_a) + 5.0
    px_b = np.cumsum(ret_b) + 5.0

    # Kalman 1D
    ka, kb = dsp.kalman_trend_1d(px_a), dsp.kalman_trend_1d(px_b)
    for k in ("level", "velocity", "velocity_var", "velocity_z"):
        np.testing.assert_array_equal(ka[k][:cut], kb[k][:cut])

    # Butterworth & Bessel sosfilt
    for kind in ("butterworth", "bessel"):
        ya = np.asarray(dsp.causal_iir_lowpass(px_a, 20.0, kind=kind))
        yb = np.asarray(dsp.causal_iir_lowpass(px_b, 20.0, kind=kind))
        np.testing.assert_array_equal(ya[:cut], yb[:cut])

    # Ehlers SuperSmoother
    sa = np.asarray(dsp.ehlers_supersmoother(px_a, 20.0))
    sb = np.asarray(dsp.ehlers_supersmoother(px_b, 20.0))
    np.testing.assert_array_equal(sa[:cut], sb[:cut])

    # Causal MODWT (Haar & db2)
    for wav in ("haar", "db2"):
        ma = dsp.causal_modwt(ret_a, wavelet=wav, levels=4)
        mb = dsp.causal_modwt(ret_b, wavelet=wav, levels=4)
        np.testing.assert_array_equal(ma["details"][:, :cut], mb["details"][:, :cut])
        np.testing.assert_array_equal(ma["smooth"][:cut], mb["smooth"][:cut])
        np.testing.assert_array_equal(ma["energy_shares"][:, :cut], mb["energy_shares"][:, :cut])

    # Rolling Welch spectral entropy & SNR
    ea = dsp.rolling_welch_entropy(ret_a, window=64, nperseg=32)
    eb = dsp.rolling_welch_entropy(ret_b, window=64, nperseg=32)
    np.testing.assert_array_equal(ea["spectral_entropy"][:cut], eb["spectral_entropy"][:cut])
    np.testing.assert_array_equal(ea["snr_db"][:cut], eb["snr_db"][:cut])

    # Causal CUSUM
    ca = dsp.causal_cusum(ret_a, window=60, k=0.5, h=4.0)
    cb = dsp.causal_cusum(ret_b, window=60, k=0.5, h=4.0)
    for k in ("s_pos", "s_neg", "z", "alarms"):
        np.testing.assert_array_equal(ca[k][:cut], cb[k][:cut])


def test_regime_pulse_dsp_block_causal() -> None:
    days = pd.date_range("2025-01-01", periods=140, freq="1D", tz="UTC")
    rng = np.random.default_rng(55)
    px = 50_000.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.025, 140)))
    as_of = days[100]
    df_a = pd.DataFrame({"symbol": "BTCUSDT", "event_time": days, "knowledge_time": days, "close": px})
    df_b = df_a.copy()
    df_b.loc[101:, "close"] *= 5.0
    pa = regime.regime_pulse(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), df_a, as_of)
    pb = regime.regime_pulse(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), df_b, as_of)
    assert pa["dsp"] is not None
    assert pa["dsp"] == pb["dsp"]
    assert 0.0 <= pa["dsp"]["spectral_entropy"] <= 1.0
    assert pa["dsp"]["spectrum_regime"] in ("structured", "mixed", "noisy")


def _synthetic_eq_views(seed: int = 2026, n_days: int = 420, n_names: int = 12, shock_from: int | None = None):
    rng = np.random.default_rng(seed)
    sessions = pd.bdate_range("2020-01-02", periods=n_days, tz="UTC")
    syms = [f"SIM{i:03d}" for i in range(n_names)]
    rets = rng.normal(0.0004, 0.015, (n_days, n_names))
    vol = rng.lognormal(12.0, 0.3, (n_days, n_names))
    if shock_from is not None:
        shock_rng = np.random.default_rng(seed + 777)
        rets[shock_from:] += shock_rng.normal(0.15, 0.25, (n_days - shock_from, n_names))
        vol[shock_from:] *= 3.0
    close = 100.0 * np.exp(np.cumsum(rets, axis=0))
    rows = []
    for t_i, ts in enumerate(sessions):
        for j, sym in enumerate(syms):
            px = float(close[t_i, j])
            rows.append(
                {
                    "symbol": sym,
                    "event_time": ts,
                    "knowledge_time": ts,
                    "open": px,
                    "high": px * 1.01,
                    "low": px * 0.99,
                    "close": px,
                    "adj_close": px,
                    "volume": float(vol[t_i, j]),
                }
            )
    ohlcv_df = pd.DataFrame(rows)
    uni_df = pd.DataFrame(
        [
            {
                "symbol": sym,
                "event_time": sessions[0],
                "knowledge_time": sessions[0],
                "index_id": "SIM200",
                "member": True,
                "security": sym,
                "sector": "Information Technology",
                "article": sym,
            }
            for sym in syms
        ]
    )
    as_of = sessions[-1]
    return (
        PointInTimeView(ohlcv_df, as_of, ("symbol",)),
        PointInTimeView(uni_df, as_of, ("index_id", "symbol")),
        sessions,
    )


def test_strat_dsp_kalman_all_6_grid_configs_future_perturbation_bit_identical() -> None:
    ohlcv_a, uni_a, sessions = _synthetic_eq_views(shock_from=None)
    cut = 300
    ohlcv_b, uni_b, _ = _synthetic_eq_views(shock_from=cut)
    cut_ts = sessions[cut]

    mk_a = dsp_logic.load_market(ohlcv_a, uni_a)
    mk_b = dsp_logic.load_market(ohlcv_b, uni_b)
    sel_a = dsp_logic._select_liquid_universe(mk_a, top_n=8)
    sel_b = dsp_logic._select_liquid_universe(mk_b, top_n=8)

    configs = dsp_logic.grid({**dsp_logic.DEFAULTS, "top_n": 8, "cov_days": 63})
    assert len(configs) == 6
    for cfg in configs:
        wa, _ = dsp_logic._compute_path(mk_a, cfg, sel_per_day=sel_a)
        wb, _ = dsp_logic._compute_path(mk_b, cfg, sel_per_day=sel_b)
        pd.testing.assert_frame_equal(wa.loc[wa.index < cut_ts], wb.loc[wb.index < cut_ts], check_exact=True)


def test_strat_dsp_kalman_run_waterfall_and_math_spec() -> None:
    ohlcv, uni, _ = _synthetic_eq_views(n_days=380, n_names=10)
    res = dsp_logic.run(
        ohlcv,
        uni,
        params={**dsp_logic.DEFAULTS, "top_n": 8, "cov_days": 63},
        with_grid=True,
        with_waterfall=True,
    )
    assert len(res["trials"]) == 6
    wf = res["diagnostics"]["waterfall"]
    assert len(wf) == 5
    assert wf[0]["lookahead"] is True
    assert all(row["lookahead"] is False for row in wf[1:])
    assert "strat-dsp-kalman" in math_spec.MATH_SPEC_IDS
    spec = math_spec.build_math_spec("strat-dsp-kalman", {"diagnostics": res["diagnostics"], "provenance": {}})
    assert spec["calendar"] == 252
    assert len(spec["kpis"]) == 9
    assert all(math.isfinite(k["measured"]) for k in spec["kpis"] if k["measured"] is not None)


# --------------------------------------------------------------------------------------------------
# 3. Static zero-phase filtfilt / sosfiltfilt ban
# --------------------------------------------------------------------------------------------------


def test_static_ban_on_zero_phase_filtfilt_in_production_paths() -> None:
    targets = [
        *(ROOT / "libs" / "qsp_core" / "src" / "qsp_core").glob("*.py"),
        *(ROOT / "modules" / "strategies").rglob("*.py"),
        *(ROOT / "modules" / "meta").rglob("*.py"),
    ]
    assert targets
    for path in targets:
        rel = path.relative_to(ROOT).as_posix()
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn_name = ""
                if isinstance(node.func, ast.Name):
                    fn_name = node.func.id
                elif isinstance(node.func, ast.Attribute):
                    fn_name = node.func.attr
                if fn_name in ("filtfilt", "sosfiltfilt"):
                    assert rel == "libs/qsp_core/src/qsp_core/dsp.py", f"Forbidden {fn_name} call in {rel}"
                if fn_name == "zero_phase_iir_diagnostic":
                    assert rel == "modules/strategies/strat-dsp-kalman/src/dsp_kalman/logic.py", (
                        f"Forbidden zero_phase_iir_diagnostic call in {rel}"
                    )


# --------------------------------------------------------------------------------------------------
# 4. Marchenko-Pastur RMT covariance SPD & denoising
# --------------------------------------------------------------------------------------------------


def test_marchenko_pastur_cov_spd_and_rank_deficient() -> None:
    rng = np.random.default_rng(123)
    # Normal case with 1 planted strong factor + noise
    t, n = 200, 15
    f = rng.normal(0.0, 0.02, (t, 1))
    x = f * rng.uniform(0.5, 1.5, (1, n)) + rng.normal(0.0, 0.015, (t, n))
    cov, meta = marchenko_pastur_cov(x, min_eig=1e-8)
    assert cov.shape == (n, n)
    np.testing.assert_allclose(cov, cov.T, atol=1e-12)
    eigs = np.linalg.eigvalsh(cov)
    assert float(eigs.min()) >= 1e-8
    assert meta["n_signal_eigs"] >= 1
    assert meta["n_noise_eigs"] >= 1
    assert meta["lambda_plus"] == pytest.approx((1.0 + math.sqrt(n / t)) ** 2, abs=1e-12)

    # Rank-deficient case (T < N) must still be strictly SPD
    x_short = rng.normal(0.0, 0.02, (20, 40))
    cov_s, meta_s = marchenko_pastur_cov(x_short, min_eig=1e-7)
    assert np.min(np.linalg.eigvalsh(cov_s)) >= 1e-7
    assert meta_s["denoised_pct"] > 0.5

    # Unified selector defaults to ledoit_wolf
    c_lw, m_lw = estimate_cov(x)
    assert m_lw["method"] == "ledoit_wolf"
    assert c_lw.shape == (n, n)


# --------------------------------------------------------------------------------------------------
# 5. GET /v1/dsp/indices endpoint (400 without as_of, 401 without token, 403 ceiling, 200 causal)
# --------------------------------------------------------------------------------------------------


def _ingest_cap(client: TestClient, sid: str, cap: str, df: pd.DataFrame) -> None:
    body = table_to_ipc(frame_to_table(df, CAPABILITY_SCHEMAS[cap]), {"session_id": sid})
    r = client.post(f"/v1/ingest/{cap}", content=body, headers={"Content-Type": "application/vnd.apache.arrow.stream"})
    assert r.status_code == 200, r.text


def test_datahub_dsp_indices_endpoint_causality_and_auth(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from data_hub import main as dh
    from data_hub.store import Store

    monkeypatch.setenv("QSP_ADMIN_TOKEN", "adm-tok")
    monkeypatch.setenv("QSP_VIEWER_TOKEN", "view-tok")
    monkeypatch.setattr(dh, "ADMIN_TOKEN", "adm-tok")
    monkeypatch.setattr(dh, "VIEWER_TOKEN", "view-tok")
    monkeypatch.setattr(dh, "VERIFY_LEASES", False)
    test_store = Store(tmp_path)
    monkeypatch.setattr(dh, "store", test_store)
    monkeypatch.setattr(dh, "engine", dh.CompareEngine(test_store, lambda: None, dh.TrialLedger(tmp_path / "ledger")))

    # Seed minimal simulated capabilities in a committed snapshot
    sess = test_store.open_session("simulator", "simulated", 2026, "run-dsp-test", "replace")
    sid = sess["session_id"]
    m8 = sim.generate_global_portfolio(
        2026, start=pd.Timestamp("2025-01-01", tz="UTC"), end=pd.Timestamp("2026-06-30", tz="UTC")
    )
    c_df = sim.generate_market(2026, n_days=120, start=pd.Timestamp("2026-01-01", tz="UTC"))["crypto.spot.ohlcv"]
    eq_bundle = sim.generate_equities(
        2026,
        start=pd.Timestamp("2025-01-01", tz="UTC"),
        end=pd.Timestamp("2026-06-30", tz="UTC"),
        n_names=24,
        n_members=18,
    )
    with TestClient(dh.ingest_app) as ic:
        _ingest_cap(ic, sid, "equities.global.ohlcv", m8["equities.global.ohlcv"])
        _ingest_cap(ic, sid, "crypto.spot.ohlcv", c_df)
        _ingest_cap(ic, sid, "equities.us.ohlcv", eq_bundle["equities.us.ohlcv"])
        _ingest_cap(ic, sid, "equities.us.universe", eq_bundle["equities.us.universe"])
    test_store.close_session(sid)
    test_store.commit("simulated")

    with TestClient(dh.app) as client:
        # 401 without token
        r401 = client.get("/v1/dsp/indices", params={"as_of": "2026-06-30T00:00:00Z"})
        assert r401.status_code == 401

        hdr = {"Authorization": "Bearer view-tok"}
        # 400 without as_of
        r400 = client.get("/v1/dsp/indices", headers=hdr)
        assert r400.status_code == 400

        # 200 causal response with all 5 indices and Signal Lab panels
        r200 = client.get(
            "/v1/dsp/indices", params={"as_of": "2026-03-31T00:00:00Z", "focus": "msci_world"}, headers=hdr
        )
        assert r200.status_code == 200, r200.text
        doc = r200.json()
        assert {i["id"] for i in doc["indices"]} == {"sp500", "nasdaq100", "msci_world", "dax", "btc"}
        sl = doc["signal_lab"]
        assert sl["time_domain"]["lookahead_diagnostic_only"] is True
        assert len(sl["time_domain"]["t"]) >= 10
        assert len(sl["bode"]["freq_cpd"]) > 10
        assert len(sl["modwt"]["latest_energy_shares"]) == 4
        assert sl["graph"]["rmt"] is not None
        assert sl["graph"]["rmt"]["min_eig"] > 0.0

        # Every returned timestamp must be <= as_of (2026-03-31)
        cutoff_sec = int(pd.Timestamp("2026-03-31T23:59:59Z").timestamp())
        for idx in doc["indices"]:
            if idx["t"]:
                assert max(idx["t"]) <= cutoff_sec

        # Hold-out barrier: R&D lease with read_ceiling <= 2026-03-31 gets 403 holdout_protected
        async def _fake_resolve(tok: str) -> dict | None:
            if tok == "rnd-tok":
                return {"module_id": "rnd-alpha-lab", "kind": "rnd", "read_ceiling": "2026-03-31T00:00:00Z"}
            return None

        monkeypatch.setattr(dh, "_resolve_lease", _fake_resolve)
        dh._reader_cache.pop("rnd-tok", None)
        rnd_hdr = {"Authorization": "Bearer rnd-tok"}
        r403 = client.get("/v1/dsp/indices", params={"as_of": "2026-06-01T00:00:00Z"}, headers=rnd_hdr)
        assert r403.status_code == 403
        assert r403.json()["detail"]["error"] == "holdout_protected"
        r_ok_rnd = client.get("/v1/dsp/indices", params={"as_of": "2026-03-31T00:00:00Z"}, headers=rnd_hdr)
        assert r_ok_rnd.status_code == 200
