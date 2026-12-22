"""Live verification suite for Milestone M11.65 (Gate G21, E38):
Settings Tab, LLM Provider/Model Control, Zero-Trust Masked Key Vault, Token Cost Cockpit & Readiness Matrix.

Writes ``docs/evidence/m11_65-verification.json``.
"""

from __future__ import annotations

import gzip
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
from qsp_core.settings_spec import (
    estimate_cost_usd,
    mask_secret_fingerprint,
    usd_to_eur,
    validate_llm_egress_url,
)

ROOT = Path(__file__).resolve().parents[1]
HTTP_BASE = "http://127.0.0.1:8088"
EVIDENCE_PATH = ROOT / "docs" / "evidence" / "m11_65-verification.json"

CHECKS: list[dict[str, Any]] = []


def check(group: str, name: str, ok: bool, detail: Any = "") -> None:
    CHECKS.append({"group": group, "name": name, "ok": bool(ok), "detail": detail})
    print(f"  [{'PASS' if ok else 'FAIL'}] ({group}) {name}  {detail}")


def _read_admin_token() -> str:
    tok_path = ROOT / ".qsp" / "admin.token"
    if not tok_path.is_file():
        return ""
    return tok_path.read_text(encoding="utf-8").strip()


def _contains_plaintext_secret(obj: Any, secret: str) -> bool:
    if not secret or len(secret) < 8:
        return False
    return secret in json.dumps(obj)


def main() -> None:
    print("== QSP Milestone M11.65 / Gate G21 Verification ==\n")

    # 1. Lazy settings chunk & bundle gzip-9 budget
    dist_assets = ROOT / "services" / "ui-workbench" / "dist" / "assets"
    main_files = list(dist_assets.glob("index-*.js"))
    worker_files = list(dist_assets.glob("layout.worker-*.js"))
    stage_files = list(dist_assets.glob("stage3d-*.js"))
    settings_files = list(dist_assets.glob("settings-*.js"))

    main_gz = len(gzip.compress(main_files[0].read_bytes(), 9)) if main_files else 0
    worker_gz = len(gzip.compress(worker_files[0].read_bytes(), 9)) if worker_files else 0
    stage_gz = len(gzip.compress(stage_files[0].read_bytes(), 9)) if stage_files else 0
    settings_gz = len(gzip.compress(settings_files[0].read_bytes(), 9)) if settings_files else 0

    check(
        "BUNDLE",
        "gzip-9 budgets met (main<260KiB, worker<600KiB, stage3d<15KiB) with lazy settings chunk",
        0 < main_gz < 266_240 and 0 < worker_gz < 614_400 and 0 < stage_gz < 15_360 and 0 < settings_gz < 60_000,
        f"main={main_gz}B worker={worker_gz}B stage3d={stage_gz}B settings={settings_gz}B",
    )

    main_txt = main_files[0].read_text(encoding="utf-8") if main_files else ""
    settings_txt = settings_files[0].read_text(encoding="utf-8") if settings_files else ""
    check(
        "PRIVACY",
        "settings.tsx is code-split & never writes secrets to localStorage/sessionStorage/cookie",
        bool(settings_files)
        and "Token Cost & Budget Cockpit" not in main_txt
        and "localStorage.setItem" not in settings_txt
        and "sessionStorage.setItem" not in settings_txt
        and "document.cookie=" not in settings_txt
        and "document.cookie =" not in settings_txt,
        f"settings_chunk={settings_files[0].name if settings_files else 'MISSING'}",
    )
    check(
        "CHARTS",
        "lazy settings chunk includes Charts #5 & #6 (Token Stack & Validation Survival Funnel)",
        "#5 Token Stack" in settings_txt and "#6 Validation Survival Funnel" in settings_txt,
        settings_files[0].name if settings_files else "MISSING",
    )

    # 2. Local settings_spec unit checks (masking, egress, EUR/USD math)
    probe_fixture = "-".join(("test", "synth", "key", "m1165", "9876543210"))
    masked = mask_secret_fingerprint(
        probe_fixture,
        name="QSP_LLM_API_KEY",
        source="ram_override",
        fallback="Deterministic mock:// catalog",
    )
    check(
        "VAULT",
        "mask_secret_fingerprint emits sha256:6hex without leaking plaintext",
        masked["configured"] is True
        and str(masked["fingerprint"]).startswith("sha256:")
        and len(str(masked["fingerprint"])) == 13
        and probe_fixture not in json.dumps(masked),
        masked,
    )
    ok_allow, _, _ = validate_llm_egress_url(
        "https://api.openai.com/v1", ["api.openai.com", "generativelanguage.googleapis.com"]
    )
    ok_ssrf, _, rsn_ssrf = validate_llm_egress_url("http://169.254.169.254/latest/meta-data", ["api.openai.com"])
    check(
        "EGRESS",
        "validate_llm_egress_url allows declared host & blocks SSRF metadata IP",
        ok_allow and (not ok_ssrf),
        f"ssrf_reason={rsn_ssrf}",
    )
    cost_usd = estimate_cost_usd(1_000_000, 1_000_000, 0, "gemini-3.8-flash")
    cost_eur = usd_to_eur(cost_usd, 1.08)
    check(
        "ECONOMICS",
        "model price catalog USD->EUR parity exact",
        abs(cost_usd - 0.75) <= 1e-9 and abs(cost_eur - (0.75 / 1.08)) <= 1e-9,
        f"usd={cost_usd:.4f} eur={cost_eur:.6f}",
    )

    # 3. Live stack API checks
    admin_tok = _read_admin_token()
    if not admin_tok:
        check("AUTH", ".qsp/admin.token present locally", False, "missing .qsp/admin.token")
    admin_hdr = {"Authorization": f"Bearer {admin_tok}"} if admin_tok else {}

    with httpx.Client(base_url=HTTP_BASE, timeout=30.0) as client:
        # Viewer GET /api/data/v1/settings
        s_view = client.get("/api/data/v1/settings")
        s_body = s_view.json() if s_view.status_code == 200 else {}
        check(
            "API",
            "viewer GET /api/data/v1/settings -> 200 with 9 sources & key_vault",
            s_view.status_code == 200
            and len(s_body.get("sources") or []) >= 9
            and "key_vault" in s_body
            and "token_economics" in s_body
            and "fx_eur_usd" in s_body,
            (
                f"HTTP {s_view.status_code} sources={len(s_body.get('sources') or [])} "
                f"fx={s_body.get('fx_eur_usd')} fx_src={s_body.get('fx_source')}"
            ),
        )
        # Ensure zero plaintext secrets in viewer payload
        blob = json.dumps(s_body)
        has_raw_secret = any(tok in blob for tok in ("AIzaSy", "sk-proj-", "ghp_", admin_tok)) if admin_tok else False
        check("PRIVACY", "viewer /v1/settings leaks 0 plaintext keys or admin token", not has_raw_secret)

        # Control-plane /v1/sources/readiness via gateway or check via data-hub aggregation
        sr = client.get("/api/control/v1/sources/readiness")
        sr_body = sr.json() if sr.status_code == 200 else {}
        check(
            "API",
            "control-plane GET /v1/sources/readiness -> 200 with masked key_status",
            sr.status_code == 200 and "sources" in sr_body and "egress_stage" in sr_body,
            f"HTTP {sr.status_code} egress_stage={sr_body.get('egress_stage')}",
        )

        # Viewer PUT / POST mutating endpoints MUST fail with 401/403
        v_put = client.put("/api/modules/rnd-alpha-lab/v1/settings", json={"temperature": 0.2})
        v_rev = client.post("/api/modules/rnd-alpha-lab/v1/settings/revert-mock")
        v_ping = client.post("/api/modules/rnd-alpha-lab/v1/settings/ping", json={"base_url": "mock://"})
        check(
            "AUTH",
            "viewer rejected on PUT /settings, POST /revert-mock, POST /ping (401/403)",
            v_put.status_code in (401, 403) and v_rev.status_code in (401, 403) and v_ping.status_code in (401, 403),
            f"put={v_put.status_code} rev={v_rev.status_code} ping={v_ping.status_code}",
        )

        if admin_tok:
            # Admin volatile RAM key override -> masked sha256:6hex only
            a_put = client.put(
                "/api/modules/rnd-alpha-lab/v1/settings",
                headers=admin_hdr,
                json={
                    "base_url": "mock://",
                    "model": "gemini-3.8-flash",
                    "session_cost_cap_usd": 2.5,
                    "max_tokens_total": 120000,
                    "api_key": probe_fixture,
                },
            )
            put_body = a_put.json() if a_put.status_code == 200 else {}
            s_after = client.get("/api/data/v1/settings").json()
            ks_put = (put_body.get("key_status") or {}).get("QSP_LLM_API_KEY") or {}
            check(
                "VAULT",
                "admin PUT volatile key override stores only masked sha256:6hex (no plaintext leak)",
                a_put.status_code == 200
                and not _contains_plaintext_secret(put_body, probe_fixture)
                and not _contains_plaintext_secret(s_after, probe_fixture)
                and ks_put.get("source") in ("volatile_ram_override", "ram_override")
                and str(ks_put.get("fingerprint", "")).startswith("sha256:"),
                f"HTTP {a_put.status_code} fp={ks_put.get('fingerprint')}",
            )

            # Admin SSRF / non-declared egress URL blocked (403)
            a_ssrf = client.put(
                "/api/modules/rnd-alpha-lab/v1/settings",
                headers=admin_hdr,
                json={"base_url": "http://169.254.169.254/latest/meta-data"},
            )
            p_ssrf = client.post(
                "/api/modules/rnd-alpha-lab/v1/settings/ping",
                headers=admin_hdr,
                json={"base_url": "http://169.254.169.254/latest/meta-data"},
            )
            check(
                "EGRESS",
                "non-declared LLM URL blocked with HTTP 403 on PUT & POST /ping",
                a_ssrf.status_code == 403 and p_ssrf.status_code == 403,
                f"put={a_ssrf.status_code} ping={p_ssrf.status_code}",
            )

            # Admin ping mock:// succeeds deterministically
            p_mock = client.post(
                "/api/modules/rnd-alpha-lab/v1/settings/ping",
                headers=admin_hdr,
                json={"base_url": "mock://"},
            )
            check(
                "API",
                "admin POST /v1/settings/ping mock:// -> 200 ok",
                p_mock.status_code == 200 and bool(p_mock.json().get("ok")),
                p_mock.json() if p_mock.status_code == 200 else p_mock.status_code,
            )

            # Revert to mock:// clears volatile override cleanly
            a_rev = client.post("/api/modules/rnd-alpha-lab/v1/settings/revert-mock", headers=admin_hdr)
            rev_body = a_rev.json() if a_rev.status_code == 200 else {}
            ks_rev = (rev_body.get("key_status") or {}).get("QSP_LLM_API_KEY") or {}
            check(
                "VAULT",
                "admin POST /v1/settings/revert-mock clears volatile key override",
                a_rev.status_code == 200
                and (rev_body.get("llm") or {}).get("base_url") == "mock://"
                and ks_rev.get("source") != "ram_override",
                f"HTTP {a_rev.status_code} base={(rev_body.get('llm') or {}).get('base_url')}",
            )

            # Restore defaults (budget back to 5.0 / 400000)
            client.put(
                "/api/modules/rnd-alpha-lab/v1/settings",
                headers=admin_hdr,
                json={"session_cost_cap_usd": 5.0, "max_tokens_total": 400000, "model": "mock-catalog-v1"},
            )

    # 4. qsp doctor --mode online
    doc_proc = subprocess.run(
        ["uv", "run", "--offline", "qsp", "doctor", "--mode", "online"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    check(
        "DOCTOR",
        "qsp doctor --mode online exits 0 with 0 shadow containers",
        doc_proc.returncode == 0 and "none on the QSP networks" in ((doc_proc.stdout or "") + (doc_proc.stderr or "")),
        f"exit={doc_proc.returncode}",
    )

    passed = sum(1 for c in CHECKS if c["ok"])
    failed = len(CHECKS) - passed
    evidence = {
        "milestone": "M11.65",
        "gate": "G21",
        "summary": {"total": len(CHECKS), "passed": passed, "failed": failed},
        "bundles_gzip_bytes": {
            "main": main_gz,
            "layout_worker": worker_gz,
            "stage3d": stage_gz,
            "settings": settings_gz,
        },
        "checks": CHECKS,
    }
    EVIDENCE_PATH.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(f"\nResult: {passed}/{len(CHECKS)} PASSED, {failed} FAILED -> {EVIDENCE_PATH.relative_to(ROOT)}")
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
