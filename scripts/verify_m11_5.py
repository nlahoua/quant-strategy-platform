"""Live verification suite for Milestone M11.5 (Gate G15) & End-to-End Read/UI Latency Acceleration.

Checks:
1. Static Zero-Trust hardening & ``docker compose config`` on ``deploy/overlays/docker-compose.{https,direct}.yml``.
2. Masked ``qsp doctor --mode online`` output (zero raw ``.env`` contact/secret values leaked) and zero ``.env``
   secrets inside ``qsp_compute`` containers.
3. Live Caddy HTTPS TLS overlay on ``qsp_edge`` only (``https://127.0.0.1:8443``): REST 200, SSE stream without
   buffering, parallel ``http://127.0.0.1:8088`` unchanged (zero Secure-only cookies), ``qsp doctor`` reports
   0 shadow containers and recognizes ``qsp-tls-proxy`` as an edge overlay.
4. Warm/cold read-path latency benchmarks across ``/v1/compare/summary``, ``/v1/compare/validation``,
   ``/v1/overview/regime``, ``/v1/dsp/indices``, and 4-view ``/v1/market/*`` terminal round-trip.
5. Restores clean core state (HTTPS overlay stopped cleanly after test unless ``--keep-https`` is passed).

Writes ``docs/evidence/m11_5-verification.json``.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import yaml

ROOT = Path(__file__).resolve().parents[1]
HTTP_BASE = "http://127.0.0.1:8088"
HTTPS_BASE = "https://127.0.0.1:8443"
EVIDENCE_PATH = ROOT / "docs" / "evidence" / "m11_5-verification.json"

CHECKS: list[dict[str, Any]] = []


def check(group: str, name: str, ok: bool, detail: Any = "") -> None:
    CHECKS.append({"group": group, "name": name, "ok": bool(ok), "detail": detail})
    print(f"  [{'PASS' if ok else 'FAIL'}] ({group}) {name}  {detail}")


def _pct(samples: list[float]) -> dict[str, float]:
    s = sorted(samples)
    if not s:
        return {"p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0}
    return {
        "p50_ms": round(statistics.median(s), 2),
        "p95_ms": round(s[min(len(s) - 1, int(0.95 * (len(s) - 1) + 0.5))], 2),
        "p99_ms": round(s[min(len(s) - 1, int(0.99 * (len(s) - 1) + 0.5))], 2),
    }


def _read_dotenv_values() -> dict[str, str]:
    p = ROOT / ".env"
    out: dict[str, str] = {}
    if not p.is_file():
        return out
    for ln in p.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if s and not s.startswith("#") and "=" in s:
            k, v = s.split("=", 1)
            val = v.strip().strip('"').strip("'")
            if val:
                out[k.strip()] = val
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify M11.5 (Gate G15) and latency improvements")
    parser.add_argument("--keep-https", action="store_true", help="Leave Caddy TLS overlay running after check")
    args = parser.parse_args()

    print("== QSP Milestone M11.5 / Gate G15 Verification ==\n")

    # 1. Static overlay hardening & compose config validation
    for fname in ("docker-compose.https.yml", "docker-compose.direct.yml"):
        ov = ROOT / "deploy" / "overlays" / fname
        spec = yaml.safe_load(ov.read_text(encoding="utf-8")) if ov.is_file() else {}
        ok_hard = (
            ov.is_file()
            and "docker.sock" not in json.dumps(spec)
            and list((spec.get("networks") or {}).keys()) == ["qsp_edge"]
            and all(
                svc.get("read_only") is True
                and "ALL" in (svc.get("cap_drop") or [])
                and "no-new-privileges:true" in (svc.get("security_opt") or [])
                and str(svc.get("user", "")).startswith("10001")
                and svc.get("networks") == ["qsp_edge"]
                and (svc.get("labels") or {}).get("io.qsp.role") == "overlay"
                for svc in (spec.get("services") or {}).values()
            )
        )
        check("OVERLAY", f"{fname} passes Zero-Trust hardening invariants", ok_hard)
        cfg_proc = subprocess.run(
            ["docker", "compose", "-f", str(ov), "config", "-q"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        check(
            "OVERLAY",
            f"{fname} docker compose config valid",
            cfg_proc.returncode == 0,
            cfg_proc.stderr.strip()[:120],
        )

    # 2. Bundle gzip budgets after UI overhaul
    dist_assets = ROOT / "services" / "ui-workbench" / "dist" / "assets"
    main_gz = next((len(gzip.compress(p.read_bytes(), 9)) for p in dist_assets.glob("index-*.js")), 0)
    worker_gz = next((len(gzip.compress(p.read_bytes(), 9)) for p in dist_assets.glob("layout.worker-*.js")), 0)
    stage_gz = next((len(gzip.compress(p.read_bytes(), 9)) for p in dist_assets.glob("stage3d-*.js")), 0)
    check(
        "BUNDLE",
        "gzip-9 budgets met after UI overhaul (main<260KiB, worker<600KiB, stage3d<15KiB)",
        0 < main_gz < 266_240 and 0 < worker_gz < 614_400 and 0 < stage_gz < 15_360,
        f"main={main_gz}B worker={worker_gz}B stage3d={stage_gz}B",
    )

    # 3. Masked .env check & zero leaks into qsp_compute containers
    dotenv_vals = _read_dotenv_values()
    sensitive = [dotenv_vals[k] for k in ("QSP_HTTP_CONTACT", "FRED_API_KEY", "QSP_LLM_API_KEY") if k in dotenv_vals]
    doc_proc = subprocess.run(
        ["uv", "run", "--offline", "qsp", "doctor", "--mode", "online"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    doc_out = (doc_proc.stdout or "") + (doc_proc.stderr or "")
    leaked_in_doctor = [
        k
        for k in ("QSP_HTTP_CONTACT", "FRED_API_KEY", "QSP_LLM_API_KEY")
        if dotenv_vals.get(k) and dotenv_vals[k] in doc_out
    ]
    check(
        "ENV",
        "qsp doctor --mode online prints zero raw .env contact/secret values",
        not leaked_in_doctor,
        f"checked={len(sensitive)} exit={doc_proc.returncode}",
    )
    check(
        "ENV",
        "qsp doctor --mode online shows news-flow & rnd-alpha-lab readiness",
        "news-flow" in doc_out and "rnd-alpha-lab" in doc_out,
    )

    compute_leaks: list[str] = []
    for cname in ("qsp-data-hub", "qsp-control-plane", "qsp-ui-workbench", "qsp-allocator", "qsp-strat-dsp-kalman"):
        ins = subprocess.run(
            ["docker", "inspect", cname, "--format", "{{range .Config.Env}}{{.}}\n{{end}}"],
            capture_output=True,
            text=True,
            check=False,
        )
        if ins.returncode == 0:
            for k in ("QSP_HTTP_CONTACT=", "FRED_API_KEY=", "QSP_LLM_API_KEY="):
                if k in ins.stdout:
                    compute_leaks.append(f"{cname}:{k[:-1]}")
    check("SEC", "zero .env online secrets injected into qsp_compute containers", not compute_leaks, compute_leaks)

    # 3b. Online source readiness: zero-key Ollama fallback, cached S&P-500+Wikipedia backfill, live fred & news-flow
    from qsp_cli.config import Config
    from qsp_cli.runtime import adapter_for
    from qsp_core.rnd import LlmClient

    ollama_fb = LlmClient(base_url="http://127.0.0.1:1/v1", model="qwen2.5-coder:7b", api_key=None).propose(
        1, "M11.5 zero-key fallback smoke check"
    )
    check(
        "ONLINE",
        "LlmClient zero-key local Ollama endpoint falls back cleanly to mock://",
        bool(ollama_fb.fallback_used) and bool(ollama_fb.code),
        {"provider": ollama_fb.model, "fallback_used": ollama_fb.fallback_used},
    )

    cfg = Config(ROOT)
    admin_tok = cfg.admin_token()
    admin_hdr = {"Authorization": f"Bearer {admin_tok}"} if admin_tok else {}
    with httpx.Client(base_url=HTTP_BASE, timeout=30.0, headers=admin_hdr) as client:
        snaps = client.get("/api/data/v1/snapshots").json()
        sp500_snap = None
        for sm in sorted(snaps, key=lambda x: x.get("created_at", ""), reverse=True):
            caps = sm.get("capabilities") or {}
            eq = caps.get("equities.us.ohlcv") or {}
            uni = caps.get("equities.us.universe") or {}
            pv = caps.get("alt.attention.pageviews") or {}
            if (
                eq.get("source") == "yahoo"
                and int(eq.get("rows") or 0) >= 500_000
                and uni.get("source") == "wikipedia"
                and pv.get("source") == "wikipedia"
            ):
                sp500_snap = sm
                break
        if sp500_snap is not None:
            scaps = sp500_snap["capabilities"]
            check(
                "ONLINE",
                "cached S&P-500 + Wikipedia backfill snapshot present in data-hub",
                True,
                {
                    "snapshot": sp500_snap["snapshot_hash"][:12],
                    "yahoo_rows": scaps["equities.us.ohlcv"].get("rows"),
                    "wiki_uni_rows": scaps["equities.us.universe"].get("rows"),
                    "wiki_pv_rows": scaps["alt.attention.pageviews"].get("rows"),
                },
            )
        else:
            check(
                "ONLINE",
                "cached S&P-500 + Wikipedia backfill snapshot present in data-hub",
                False,
                "run `qsp backfill --symbols sp500 --include-wikipedia` first",
            )

        git_proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        raw_dumps = [
            ln
            for ln in (git_proc.stdout or "").splitlines()
            if ln.lower().endswith((".parquet", ".feather", ".arrow", ".csv"))
            and "fixtures" not in ln.lower()
            and "docs/evidence" not in ln.lower()
        ]
        check("ONLINE", "zero raw third-party market dumps written to Git workspace", not raw_dumps, raw_dumps)

        # Temporarily start fred & news-flow, run a source-only hybrid refresh, then restore state & remove.
        prev_state = client.get("/api/data/v1/state").json()
        prev_mode = str(prev_state["mode"])
        prev_routing = dict(prev_state.get("routing") or {})
        prev_replay = prev_state.get("replay_snapshot")
        enabled_set = set(cfg.enabled())
        adapter = adapter_for(cfg)
        temp_mods = ["fred", "news-flow"]
        try:
            for mid in temp_mods:
                mod = cfg.module(mid)
                adapter.module_up(mod, build=False, wait=False)
                deadline_reg = time.monotonic() + 45.0
                while time.monotonic() < deadline_reg:
                    mods_live = {m["module_id"] for m in client.get("/api/control/v1/modules").json()}
                    if mid in mods_live:
                        break
                    time.sleep(1.0)
                else:
                    raise RuntimeError(f"{mid} did not register within 45s")

            client.put(
                "/api/data/v1/state/mode",
                json={
                    "mode": "hybrid",
                    "rng_seed": cfg.seed,
                    "routing": {"macro.us.rates": "fred", "market.news.events": "news-flow"},
                },
            ).raise_for_status()
            pr = client.post(
                "/api/control/v1/pipeline/run",
                json={"modules": ["__backfill_only__"], "refresh": True},
                timeout=60.0,
            )
            pr.raise_for_status()
            pid = pr.json()["pipeline_id"]
            pipe: dict[str, Any] = {}
            deadline_pipe = time.monotonic() + 180.0
            while time.monotonic() < deadline_pipe:
                time.sleep(1.5)
                pipe = client.get(f"/api/control/v1/pipeline/{pid}").json()
                if pipe.get("status") != "running":
                    break
            steps_by_mod = {
                s.get("module_id"): s
                for s in (pipe.get("steps") or [])
                if s.get("step") in ("refresh", "refresh_failed")
            }
            fred_step = steps_by_mod.get("fred") or {}
            fred_res = fred_step.get("result") or {}
            check(
                "ONLINE",
                "fred live refresh succeeds (DTB3 key or TBILL13W zero-key fallback)",
                fred_step.get("step") == "refresh",
                {"step": fred_step.get("step"), "pushed": fred_res.get("pushed"), "series": fred_res.get("series")},
            )
            nf_step = steps_by_mod.get("news-flow") or {}
            nf_res = nf_step.get("result") or {}
            sources_ok = nf_res.get("sources_ok") or []
            contact_val = dotenv_vals.get("QSP_HTTP_CONTACT", "")
            has_email_contact = "@" in contact_val
            # Wikimedia accepts a repo URL in QSP_HTTP_CONTACT; SEC EDGAR strictly requires an email address (@).
            nf_ok = nf_step.get("step") == "refresh" and len(sources_ok) >= 1
            if has_email_contact:
                nf_ok = nf_ok and "sec-edgar" in sources_ok
            nf_label = (
                "news-flow live refresh succeeds (RSS + SEC EDGAR w/ email contact)"
                if has_email_contact
                else "news-flow live refresh succeeds (RSS ok; SEC EDGAR requires email contact)"
            )
            check(
                "ONLINE",
                nf_label,
                nf_ok,
                {
                    "sources_ok": sources_ok,
                    "skipped": nf_res.get("sources_skipped"),
                    "errors": nf_res.get("errors"),
                },
            )
            # Privacy Invariant 13 check on qsp-news-flow logs
            nf_logs = subprocess.run(["docker", "logs", "qsp-news-flow"], capture_output=True, text=True, check=False)
            nf_blob = (nf_logs.stdout or "") + (nf_logs.stderr or "")
            check(
                "SEC",
                "qsp-news-flow logs contain zero private portfolio identifiers",
                "user_real_portfolio" not in nf_blob and "user_tr_" not in nf_blob,
            )
        finally:
            restore_payload: dict[str, Any] = {"mode": prev_mode, "routing": prev_routing}
            if prev_mode == "replay":
                restore_payload["snapshot_hash"] = prev_replay
            else:
                restore_payload["rng_seed"] = cfg.seed
            client.put("/api/data/v1/state/mode", json=restore_payload)
            for mid in temp_mods:
                if mid not in enabled_set:
                    adapter.module_down(cfg.module(mid))

    # 4. Live Caddy HTTPS TLS overlay test on qsp_edge only
    https_env = {**os.environ, "HTTPS_PORT": "8443"}
    up_proc = subprocess.run(
        [
            "docker",
            "compose",
            "-p",
            "qsp-overlay-https",
            "-f",
            "deploy/overlays/docker-compose.https.yml",
            "up",
            "-d",
            "--build",
            "--wait",
        ],
        cwd=ROOT,
        env=https_env,
        capture_output=True,
        text=True,
        check=False,
    )
    check(
        "HTTPS",
        "Caddy TLS overlay started & healthy on qsp_edge",
        up_proc.returncode == 0,
        up_proc.stderr.strip()[-140:] if up_proc.returncode != 0 else "healthy",
    )

    try:
        if up_proc.returncode == 0:
            # Verify Caddy attached ONLY to qsp_edge and mounts zero docker.sock
            c_insp = subprocess.run(
                [
                    "docker",
                    "inspect",
                    "qsp-tls-proxy",
                    "--format",
                    "{{range $k,$v := .NetworkSettings.Networks}}{{$k}} {{end}}|{{range .Mounts}}{{.Source}} {{end}}",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            net_part, _, mnt_part = c_insp.stdout.strip().partition("|")
            check(
                "HTTPS",
                "qsp-tls-proxy attached to qsp_edge only with zero docker.sock",
                net_part.strip() == "qsp_edge" and "docker.sock" not in mnt_part,
                f"nets={net_part.strip()}",
            )

            with httpx.Client(base_url=HTTPS_BASE, verify=False, timeout=15.0) as tls:
                rh = tls.get("/healthz")
                check(
                    "HTTPS",
                    "GET https://127.0.0.1:8443/healthz -> 200",
                    rh.status_code == 200,
                    f"HTTP {rh.status_code}",
                )
                rs = tls.get("/api/data/v1/compare/summary")
                check(
                    "HTTPS",
                    "GET https://127.0.0.1:8443/api/data/v1/compare/summary -> 200",
                    rs.status_code == 200,
                    f"HTTP {rs.status_code}",
                )
                sse_ok = False
                sse_ct = ""
                with tls.stream("GET", "/api/control/v1/events", timeout=6.0) as stream_r:
                    sse_ct = stream_r.headers.get("content-type", "")
                    sse_ok = stream_r.status_code == 200 and "text/event-stream" in sse_ct
                check("HTTPS", "SSE /api/control/v1/events streams over HTTPS", sse_ok, sse_ct)

            # Verify HTTP :8088 still works seamlessly in parallel (no Secure-cookie regression)
            with httpx.Client(base_url=HTTP_BASE, timeout=10.0) as plain:
                rp = plain.get("/api/data/v1/state")
                has_sec_cookie = "secure" in (rp.headers.get("set-cookie", "").lower())
                check(
                    "HTTPS",
                    "HTTP :8088 works in parallel with zero Secure-only cookies",
                    rp.status_code == 200 and not has_sec_cookie,
                    f"HTTP {rp.status_code}",
                )

            # Verify qsp doctor classifies qsp-tls-proxy as overlay (0 shadow containers)
            d_ov = subprocess.run(
                ["uv", "run", "--offline", "qsp", "doctor"],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            ov_out = (d_ov.stdout or "") + (d_ov.stderr or "")
            check(
                "HTTPS",
                "qsp doctor reports 0 shadow containers & recognizes Edge overlay",
                "Edge overlays" in ov_out and "none on the QSP networks" in ov_out,
                f"exit={d_ov.returncode}",
            )
    finally:
        if not args.keep_https:
            subprocess.run(
                [
                    "docker",
                    "compose",
                    "-p",
                    "qsp-overlay-https",
                    "-f",
                    "deploy/overlays/docker-compose.https.yml",
                    "down",
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )

    # 5. Live read-path latency benchmarks (warm memoized caches + single-flight M10 terminal)
    time.sleep(1.5)  # let Docker teardown settle before measuring steady-state warm latencies
    latency_report: dict[str, Any] = {}
    with httpx.Client(base_url=HTTP_BASE, timeout=45.0) as client:
        # Warm-up & measure compare/summary
        for _ in range(3):
            client.get("/api/data/v1/compare/summary", params={"cost_bps": 10}).raise_for_status()
        s_times: list[float] = []
        for _ in range(25):
            t0 = time.perf_counter()
            client.get("/api/data/v1/compare/summary", params={"cost_bps": 10}).raise_for_status()
            s_times.append((time.perf_counter() - t0) * 1000.0)
        latency_report["compare_summary_warm"] = _pct(s_times)
        check(
            "PERF",
            "warm /v1/compare/summary p50 < 50 ms & p95 < 100 ms",
            latency_report["compare_summary_warm"]["p50_ms"] < 50.0
            and latency_report["compare_summary_warm"]["p95_ms"] < 100.0,
            latency_report["compare_summary_warm"],
        )

        # Warm-up & measure compare/validation (12,870-split PBO memoized!)
        for _ in range(3):
            client.get("/api/data/v1/compare/validation", params={"cost_bps": 10}).raise_for_status()
        v_times: list[float] = []
        for _ in range(15):
            t0 = time.perf_counter()
            client.get("/api/data/v1/compare/validation", params={"cost_bps": 10}).raise_for_status()
            v_times.append((time.perf_counter() - t0) * 1000.0)
        latency_report["compare_validation_warm"] = _pct(v_times)
        check(
            "PERF",
            "warm /v1/compare/validation p50 < 50 ms & p95 < 100 ms",
            latency_report["compare_validation_warm"]["p50_ms"] < 50.0
            and latency_report["compare_validation_warm"]["p95_ms"] < 100.0,
            latency_report["compare_validation_warm"],
        )

        # Warm-up & measure overview/regime & dsp/indices
        as_of = "2026-11-30T21:00:00Z"
        for _ in range(3):
            client.get("/api/data/v1/overview/regime", params={"as_of": as_of}).raise_for_status()
        rg_times: list[float] = []
        for _ in range(15):
            t0 = time.perf_counter()
            client.get("/api/data/v1/overview/regime", params={"as_of": as_of}).raise_for_status()
            rg_times.append((time.perf_counter() - t0) * 1000.0)
        latency_report["overview_regime_warm"] = _pct(rg_times)
        check(
            "PERF",
            "warm /v1/overview/regime p50 < 50 ms & p95 < 100 ms",
            latency_report["overview_regime_warm"]["p50_ms"] < 50.0
            and latency_report["overview_regime_warm"]["p95_ms"] < 100.0,
            latency_report["overview_regime_warm"],
        )

        for _ in range(3):
            client.get("/api/data/v1/dsp/indices", params={"as_of": as_of, "focus": "sp500"}).raise_for_status()
        dsp_times: list[float] = []
        for _ in range(15):
            t0 = time.perf_counter()
            client.get("/api/data/v1/dsp/indices", params={"as_of": as_of, "focus": "sp500"}).raise_for_status()
            dsp_times.append((time.perf_counter() - t0) * 1000.0)
        latency_report["dsp_indices_warm"] = _pct(dsp_times)
        check(
            "PERF",
            "warm /v1/dsp/indices p50 < 50 ms & p95 < 100 ms",
            latency_report["dsp_indices_warm"]["p50_ms"] < 50.0
            and latency_report["dsp_indices_warm"]["p95_ms"] < 100.0,
            latency_report["dsp_indices_warm"],
        )

        # Single-flight M10 terminal 4-view cold-ish first burst & warm scrubber
        t_first = time.perf_counter()
        for url, prm in (
            ("/api/data/v1/market/flow", {"as_of": as_of}),
            ("/api/data/v1/market/candles", {"symbol": "MSFT", "as_of": as_of, "interval": "5m"}),
            ("/api/data/v1/market/news", {"as_of": as_of}),
            ("/api/data/v1/market/treemap", {"as_of": as_of}),
        ):
            client.get(url, params=prm).raise_for_status()
        latency_report["terminal_4view_first_ms"] = round((time.perf_counter() - t_first) * 1000.0, 2)

        t_times: list[float] = []
        for _ in range(20):
            t0 = time.perf_counter()
            client.get("/api/data/v1/market/flow", params={"as_of": as_of}).raise_for_status()
            client.get(
                "/api/data/v1/market/candles", params={"symbol": "MSFT", "as_of": as_of, "interval": "5m"}
            ).raise_for_status()
            client.get("/api/data/v1/market/news", params={"as_of": as_of}).raise_for_status()
            client.get("/api/data/v1/market/treemap", params={"as_of": as_of}).raise_for_status()
            t_times.append((time.perf_counter() - t0) * 1000.0)
        latency_report["terminal_4view_warm"] = _pct(t_times)
        check(
            "PERF",
            "warm 4-view terminal scrubber p50 < 120 ms & p95 < 250 ms (G10 SLA: 300 ms)",
            latency_report["terminal_4view_warm"]["p50_ms"] < 120.0
            and latency_report["terminal_4view_warm"]["p95_ms"] < 250.0,
            latency_report["terminal_4view_warm"],
        )

    passed = sum(1 for c in CHECKS if c["ok"])
    failed = len(CHECKS) - passed
    evidence = {
        "milestone": "M11.5",
        "gate": "G15",
        "summary": {"total": len(CHECKS), "passed": passed, "failed": failed},
        "bundles_live_gzip_bytes": {"main": main_gz, "layout_worker": worker_gz, "stage3d": stage_gz},
        "latency_ms": latency_report,
        "checks": CHECKS,
    }
    EVIDENCE_PATH.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(f"\nResult: {passed}/{len(CHECKS)} PASSED, {failed} FAILED -> {EVIDENCE_PATH.relative_to(ROOT)}")
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
