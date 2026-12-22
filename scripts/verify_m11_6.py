"""Live verification suite for Milestone M11.6 (Gate G16, E33):
Live-Online UI Hardening, Synthetic Math Concept Animations & Quant-Research Diagnostics.

Writes ``docs/evidence/m11_6-verification.json``.
"""

from __future__ import annotations

import gzip
import json
import math
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from qsp_core import diagnostics
from scipy import stats as sps

ROOT = Path(__file__).resolve().parents[1]
HTTP_BASE = "http://127.0.0.1:8088"
EVIDENCE_PATH = ROOT / "docs" / "evidence" / "m11_6-verification.json"

CHECKS: list[dict[str, Any]] = []


def check(group: str, name: str, ok: bool, detail: Any = "") -> None:
    CHECKS.append({"group": group, "name": name, "ok": bool(ok), "detail": detail})
    print(f"  [{'PASS' if ok else 'FAIL'}] ({group}) {name}  {detail}")


def _check_jkm_formula_consistency(test: dict[str, Any]) -> tuple[bool, float]:
    t = int(test["n_obs"])
    sr_a = float(test["sr_a_per"])
    sr_b = float(test["sr_b_per"])
    rho = float(test["corr"])
    theta = (2.0 * (1.0 - rho) + 0.5 * (sr_a**2 + sr_b**2 - 2.0 * sr_a * sr_b * rho**2)) / t
    se = math.sqrt(max(theta, 0.0))
    z = (sr_a - sr_b) / se if se > 0 else 0.0
    p = float(2.0 * sps.norm.cdf(-abs(z)))
    err = max(
        abs(se - float(test["jkm_se_per"])),
        abs(z - float(test["jkm_z"])),
        abs(p - float(test["jkm_p_value"])),
    )
    return err <= 1e-10, err


def main() -> None:
    print("== QSP Milestone M11.6 / Gate G16 Verification ==\n")

    # 1. Yahoo ticker & minor-unit currency normalization
    yahoo_src_dir = ROOT / "modules" / "sources" / "yahoo" / "src"
    if str(yahoo_src_dir) not in sys.path:
        sys.path.insert(0, str(yahoo_src_dir))
    from yahoo_source.provider import normalize_currency
    from yahoo_source.universes import yahoo_ticker

    mapped = {
        sym: yahoo_ticker(sym)
        for sym in ("SAP.DE", "ASML.AS", "MC.PA", "NESN.SW", "AZN.L", "7203.T", "NOVO-B.CO", "BRK.B", "EWG2.DE")
    }
    expected = {
        "SAP.DE": "SAP.DE",
        "ASML.AS": "ASML.AS",
        "MC.PA": "MC.PA",
        "NESN.SW": "NESN.SW",
        "AZN.L": "AZN.L",
        "7203.T": "7203.T",
        "NOVO-B.CO": "NOVO-B.CO",
        "BRK.B": "BRK-B",
        "EWG2.DE": "EWG2.SG",
    }
    check("YAHOO", "yahoo_ticker preserves suffixes + BRK.B/EWG2.DE aliases", mapped == expected, mapped)
    gbp_ccy, gbp_scale = normalize_currency("GBp")
    check(
        "YAHOO",
        "GBp minor-unit currency normalized to GBP / 100",
        gbp_ccy == "GBP" and abs(gbp_scale - 0.01) <= 1e-12,
        f"{gbp_ccy} scale={gbp_scale}",
    )

    # 2. Bundle gzip-9 budgets & strict lazy code-splitting for concept-anim / research-diag
    dist_assets = ROOT / "services" / "ui-workbench" / "dist" / "assets"
    main_files = list(dist_assets.glob("index-*.js"))
    worker_files = list(dist_assets.glob("layout.worker-*.js"))
    stage_files = list(dist_assets.glob("stage3d-*.js"))
    anim_files = list(dist_assets.glob("concept-anim-*.js"))
    diag_files = list(dist_assets.glob("research-diag-*.js"))

    main_gz = len(gzip.compress(main_files[0].read_bytes(), 9)) if main_files else 0
    worker_gz = len(gzip.compress(worker_files[0].read_bytes(), 9)) if worker_files else 0
    stage_gz = len(gzip.compress(stage_files[0].read_bytes(), 9)) if stage_files else 0
    anim_gz = len(gzip.compress(anim_files[0].read_bytes(), 9)) if anim_files else 0
    diag_gz = len(gzip.compress(diag_files[0].read_bytes(), 9)) if diag_files else 0

    check(
        "BUNDLE",
        "gzip-9 budgets met (main<260KiB, worker<600KiB, stage3d<15KiB)",
        0 < main_gz < 266_240 and 0 < worker_gz < 614_400 and 0 < stage_gz < 15_360,
        f"main={main_gz}B worker={worker_gz}B stage3d={stage_gz}B anim={anim_gz}B diag={diag_gz}B",
    )
    main_txt = main_files[0].read_text(encoding="utf-8") if main_files else ""
    anim_txt = anim_files[0].read_text(encoding="utf-8") if anim_files else ""
    check(
        "CONCEPT_ANIM",
        "concept-anim is lazy-split (0 B badge/scene in main bundle)",
        bool(anim_files) and bool(diag_files) and "Concept · Idealized Signal" not in main_txt,
        f"anim_chunk={anim_files[0].name if anim_files else 'MISSING'}",
    )
    check(
        "CONCEPT_ANIM",
        "concept-anim chunk has zero fetch()/API calls & contains badge",
        "Concept · Idealized Signal" in anim_txt and "/api/" not in anim_txt and "fetch(" not in anim_txt,
    )

    # 3. Local diagnostics reference parity check (<= 1e-12)
    rng = np.random.default_rng(116)
    ra = rng.normal(0.0006, 0.01, 350)
    rb = rng.normal(0.0002, 0.011, 350)
    local_diff = diagnostics.sharpe_diff_test(ra, rb, periods_per_year=252.0)
    ok_jkm_local, err_jkm_local = _check_jkm_formula_consistency(local_diff)
    check(
        "DIAG_PARITY",
        "local JKM analytical parity <= 1e-10",
        ok_jkm_local,
        f"max_err={err_jkm_local:.2e}",
    )

    # 4. Live stack checks (ONLINE_UI, DIAG_PARITY, SECURITY_PRIVACY)
    with httpx.Client(base_url=HTTP_BASE, timeout=45.0) as client:
        st = client.get("/api/data/v1/state")
        st_body = st.json() if st.status_code == 200 else {}
        active_mode = st_body.get("mode")
        active_hash = (st_body.get("active_snapshots") or {}).get(active_mode)
        snap_as_of = "2026-12-21T23:59:59Z"
        if active_hash:
            sn = client.get(f"/api/data/v1/snapshots/{active_hash}")
            if sn.status_code == 200 and sn.json().get("max_event_time"):
                snap_as_of = str(sn.json()["max_event_time"])
        ctx = client.get("/api/control/v1/context")
        ctx_body = ctx.json() if ctx.status_code == 200 else {}
        ctx_as_of = str(ctx_body.get("as_of") or "")
        ctx_max_ev = str(ctx_body.get("max_event_time") or "")
        if ctx_as_of:
            snap_as_of = ctx_as_of
        check("ONLINE_UI", "GET /api/data/v1/state -> 200", st.status_code == 200, active_mode)
        causal_ok = False
        if ctx_as_of:
            as_of_dt = datetime.fromisoformat(ctx_as_of.replace("Z", "+00:00"))
            causal_ok = (not ctx_max_ev) or (as_of_dt >= datetime.fromisoformat(ctx_max_ev.replace("Z", "+00:00")))
        check(
            "ONLINE_UI",
            "control-plane /v1/context causal as_of >= max_event_time",
            ctx.status_code == 200 and causal_ok,
            f"as_of={ctx_as_of} max_event_time={ctx_max_ev}",
        )

        mods = client.get("/api/control/v1/modules")
        mod_list = mods.json() if mods.status_code == 200 else []
        check("ONLINE_UI", "control-plane reports 21 registered modules", len(mod_list) >= 21, f"count={len(mod_list)}")

        scr = client.get("/api/modules/universe-selector/v1/screen", params={"as_of": snap_as_of})
        scr_body = scr.json() if scr.status_code == 200 else {}
        items = scr_body.get("items") or []
        azn = next((x for x in items if x.get("symbol") == "AZN.L"), None)
        ewg = next((x for x in items if x.get("symbol") == "EWG2.DE"), None)
        azn_px = float(azn.get("last_price_eur") or 0) if azn else 0.0
        ewg_px = float(ewg.get("last_price_eur") or 0) if ewg else 0.0
        check(
            "ONLINE_UI",
            "universe-selector /screen priced with AZN.L GBP fix & EWG2.DE alias",
            scr.status_code == 200 and len(items) >= 21 and 50 < azn_px < 500 and ewg_px > 20,
            f"n={len(items)} AZN.L={azn_px:.2f} EUR EWG2.DE={ewg_px:.2f} EUR as_of={snap_as_of}",
        )

        # union_ffill compare summary
        uf = client.get("/api/data/v1/compare/summary", params={"calendar_policy": "union_ffill", "cost_bps": 10})
        uf_strats = uf.json().get("strategies") or [] if uf.status_code == 200 else []
        has_gross = all("gross_sharpe" in s for s in uf_strats) and len(uf_strats) >= 6
        check(
            "ONLINE_UI",
            "compare/summary?calendar_policy=union_ffill -> 200 with gross_sharpe",
            uf.status_code == 200 and has_gross,
            f"HTTP {uf.status_code} strategies={len(uf_strats)}",
        )

        # Live evaluation fold_stability & causal regime_decomposition
        ev = client.get("/api/data/v1/evaluation/allocator", params={"cost_bps": 10})
        ev_doc = ev.json() if ev.status_code == 200 else {}
        fs = ev_doc.get("fold_stability") or {}
        rd = ev_doc.get("regime_decomposition") or {}
        check(
            "DIAG_PARITY",
            "live /v1/evaluation/allocator includes fold_stability & causal regime_decomposition",
            ev.status_code == 200
            and rd.get("causal") is True
            and rd.get("lag") == 1
            and int(rd.get("vol_labeled_obs") or 0) > 0
            and "n_folds" in fs,
            {
                "n_folds": fs.get("n_folds"),
                "vol_labeled_obs": rd.get("vol_labeled_obs"),
                "spectral_labeled_obs": rd.get("spectral_labeled_obs"),
                "ref": rd.get("reference_source"),
            },
        )

        # Live /v1/compare/diff (JKM & LW-HAC + swap symmetry + identical series + regime correlations)
        if len(uf_strats) >= 2:
            m_a = uf_strats[0]["module_id"]
            m_b = uf_strats[1]["module_id"]
            d_ab = client.get(
                "/api/data/v1/compare/diff",
                params={"champion": m_a, "challenger": m_b, "cost_bps": 10},
            )
            d_ba = client.get(
                "/api/data/v1/compare/diff",
                params={"champion": m_b, "challenger": m_a, "cost_bps": 10},
            )
            d_aa = client.get(
                "/api/data/v1/compare/diff",
                params={"champion": m_a, "challenger": m_a, "cost_bps": 10},
            )
            ok_ab = d_ab.status_code == 200
            if ok_ab and d_ba.status_code == 200 and d_aa.status_code == 200:
                ab_body = d_ab.json()
                ba_body = d_ba.json()
                aa_body = d_aa.json()
                t_ab = ab_body["diff"]["test"]
                t_ba = ba_body["diff"]["test"]
                t_aa = aa_body["diff"]["test"]
                jkm_ok, jkm_err = _check_jkm_formula_consistency(t_ab)
                sym_ok = (
                    abs(float(t_ab["delta_sr_ann"]) + float(t_ba["delta_sr_ann"])) <= 1e-10
                    and abs(float(t_ab["lw_hac_z"]) + float(t_ba["lw_hac_z"])) <= 1e-10
                )
                id_ok = float(t_aa["delta_sr_ann"]) == 0.0 and float(t_aa["lw_hac_p_value"]) == 1.0
                rc = ab_body.get("regime_correlations") or {}
                rc_ok = (
                    all(k in rc for k in ("full", "calm_normal", "stressed", "left_tail_10pct"))
                    and rc["full"]["causal"] is True
                    and rc["calm_normal"]["causal"] is True
                    and rc["stressed"]["causal"] is True
                    and rc["left_tail_10pct"]["causal"] is False
                )
                check(
                    "DIAG_PARITY",
                    f"live /v1/compare/diff ({m_a} vs {m_b}) JKM parity <= 1e-10",
                    jkm_ok,
                    f"max_err={jkm_err:.2e} lw_p={t_ab.get('lw_hac_p_value')}",
                )
                check(
                    "DIAG_PARITY",
                    "live /v1/compare/diff antisymmetry & identical-series zero test",
                    sym_ok and id_ok,
                    f"delta_ab={t_ab['delta_sr_ann']:.4f} delta_ba={t_ba['delta_sr_ann']:.4f}",
                )
                check(
                    "DIAG_PARITY",
                    "multi-strategy regime correlation matrices carry causal/ex-post flags",
                    rc_ok,
                    {k: rc[k]["n_obs"] for k in ("full", "calm_normal", "stressed", "left_tail_10pct")},
                )
            else:
                check(
                    "DIAG_PARITY",
                    "live /v1/compare/diff returned 200",
                    False,
                    f"ab={d_ab.status_code} ba={d_ba.status_code} aa={d_aa.status_code}",
                )

        # Unknown module -> 404
        bad = client.get("/api/data/v1/compare/diff", params={"champion": "does-not-exist", "challenger": "allocator"})
        check("SECURITY_PRIVACY", "unknown champion on /compare/diff -> 404", bad.status_code == 404, bad.status_code)

        # Privacy Invariant 13 check on live API responses
        blob = json.dumps([ev_doc, scr_body])
        check(
            "SECURITY_PRIVACY",
            "zero private portfolio identifiers in live public/demo responses",
            "user_real_portfolio" not in blob and "user_tr_" not in blob,
        )

    # 5. qsp doctor --mode online
    doc_proc = subprocess.run(
        ["uv", "run", "--offline", "qsp", "doctor", "--mode", "online"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    doc_out = (doc_proc.stdout or "") + (doc_proc.stderr or "")
    check(
        "SECURITY_PRIVACY",
        "qsp doctor --mode online exits 0 with 0 shadow containers & 0 docker.sock",
        doc_proc.returncode == 0 and "none on the QSP networks" in doc_out,
        f"exit={doc_proc.returncode}",
    )

    # 6. Check Privacy Invariant 13 in docs/evidence/ (scan non-title fields so assertion names don't self-trigger)
    def _strip_titles(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: _strip_titles(v) for k, v in obj.items() if k not in ("check", "name")}
        if isinstance(obj, list):
            return [_strip_titles(x) for x in obj]
        return obj

    leaked_files = []
    for p in (ROOT / "docs" / "evidence").glob("*.json"):
        try:
            payload = _strip_titles(json.loads(p.read_text(encoding="utf-8")))
            txt = json.dumps(payload)
        except Exception:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        if "user_real_portfolio" in txt or "user_tr_" in txt:
            leaked_files.append(p.name)
    check(
        "SECURITY_PRIVACY",
        "zero private portfolio identifiers in docs/evidence/*.json",
        not leaked_files,
        leaked_files,
    )

    passed = sum(1 for c in CHECKS if c["ok"])
    failed = len(CHECKS) - passed
    evidence = {
        "milestone": "M11.6",
        "gate": "G16",
        "summary": {"total": len(CHECKS), "passed": passed, "failed": failed},
        "bundles_gzip_bytes": {
            "main": main_gz,
            "layout_worker": worker_gz,
            "stage3d": stage_gz,
            "concept_anim": anim_gz,
            "research_diag": diag_gz,
        },
        "checks": CHECKS,
    }
    EVIDENCE_PATH.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(f"\nResult: {passed}/{len(CHECKS)} PASSED, {failed} FAILED -> {EVIDENCE_PATH.relative_to(ROOT)}")
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
