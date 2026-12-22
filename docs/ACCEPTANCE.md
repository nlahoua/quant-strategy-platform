# Pre-Release Acceptance Checklist (M12 Gate)

Use this checklist before approving public repository creation, `git push`, or profile-README linking (`M12`). **Nothing is published without explicit user approval.**

## 1. Static Analysis, Types, Tests & Bundle Budgets
- [x] `uv run ruff check . --extend-exclude modules/strategies/_staged` exits `0`.
- [x] `uv run ruff format --check . --extend-exclude modules/strategies/_staged` exits `0`.
- [x] `uv run mypy tools/qsp_cli/src/qsp_cli libs/qsp_core/src/qsp_core libs/qsp_sdk/src/qsp_sdk services/control-plane/control_plane services/data-hub/data_hub` exits `0`.
- [x] `uv run pytest --cov=qsp_core --cov=qsp_sdk --cov=control_plane --cov=data_hub` passes (`qsp_core >= 90%`, `services >= 75%`).
- [x] Inside `services/ui-workbench`: `npm test && npm run build` passes; `index-*.js` gzip `< 266,240 B`, `layout.worker-*.js` gzip `< 614,400 B`, `stage3d-*.js` gzip `< 15,360 B`.

## 2. Live Stack, Zero-Trust & All Gates
- [x] `uv run qsp doctor` exits `0` (zero shadow containers, zero `docker.sock`, all declared = observed zones, all probes green).
- [x] `scripts/verify_m0_demo.py` (G1–G5), `verify_m1.py` (H, G7, G8), `verify_m2.py`, `verify_m2_5.py` (G11), `verify_m3.py`, `verify_m4.py`, `verify_m5.py`, `verify_m5_5.py` (G12), `verify_m6.py`, `verify_m7.py`, `verify_m8.py` (G9), `verify_m8_5.py` (G13), `verify_m8_6.py` (G14), `verify_m9.py` (G6), `verify_m10.py` (G10), `verify_m11.py`, and `verify_m11_5.py` (G15) pass cleanly.
- [x] Overlays & online readiness (`M11.5`, G15): `deploy/overlays/docker-compose.https.yml` and `deploy/overlays/docker-compose.direct.yml` pass hardened compose/overlay validation (`0` `docker.sock`, `qsp_edge`-only Caddy TLS termination, SSE-safe streaming), and `qsp doctor --mode online` reports `.env` readiness cleanly without printing secret or contact values.
- [x] Reproducibility: freezing a snapshot, entering `qsp mode replay`, and re-running produces identical returns hash (`2ccb999a69d81315` for M0 crypto baseline).
- [x] Zero-key mode: running with empty `.env` (`FRED_API_KEY`, `QSP_HTTP_CONTACT`, `QSP_LLM_API_KEY`) completes cleanly via deterministic fallbacks (`TBILL13W`, `mock://`).

## 3. Manual Operator Walkthrough (`http://localhost:8088`)
- [x] **Overview (`#/`):** 4 Bento zones live, 3D stage drag & 2D toggle, Guided Proof presets work.
- [x] **Research (`#/research`) & DSP Lab (`#/dsp`):** Cost/AUM/as_of sliders interactive, KaTeX Strategy Deep-Dive Drawer renders with `0` `.katex-error`, `Tutorial vs. Hardened` displays same-window `Realism Δ`.
- [x] **Portfolio (`#/portfolio`):** Viewer sees `demo_main` (`10,000.00 EUR`, `87%` ETF overlap, 3 quarantined positions); unlocking with `.qsp/admin.token` allows local-only switching to private `user_*` portfolios (wiped immediately on lock).
- [x] **Market Intelligence (`#/terminal`):** Pre/Post backdated MSFT filing toggle works (`12:00Z` hidden → `17:00Z` visible), `My Portfolio EUR` treemap populated, TradingView Apache-2.0 link visible.
- [x] **Data Health & R&D (`#/data`):** Quarantine count, intact hash-chained TrialLedgers, `rnd-alpha-lab` funnel & hold-out ceiling visible.
- [x] **Network Map & Benchmarks (`#/map` & `#/benchmarks`):** `Physical | Logical`, `2D | Iso 3D`, SVG/PNG exports, and all 5 benchmark tiers visible.

## 4. Security, Privacy & Evidence Audit (Release Gate)
- [x] **Privacy Invariant 13:** Zero occurrences of `config/portfolios/user_*.toml`, private `user_*` portfolio IDs, or private holdings in Git index, Docker images, logs, Prometheus metrics, `docs/evidence/`, screenshots, or `docs/media/qsp-walkthrough.gif`.
- [x] **Secrets scan:** `tests/unit/test_secrets_policy.py` passes; zero API keys or bearer tokens in tracked files, image histories, or container logs.
- [x] **Evidence parity:** Every metric in `README.md`, `docs/evaluation.md`, and `MEMO.md` matches `docs/evidence/*.json` verbatim with explicit epistemic tags (`[MEAS]`, `[CALC]`, `[SIM]`, `[LIVE]`).
- [x] **Third-party licenses:** `LICENSE` (MIT), `elkjs` (EPL-2.0), TradingView Lightweight Charts (Apache-2.0), `quantstats` (Apache-2.0), and `scikit-learn` (BSD-3-Clause) attributed in `README.md`.
- [x] **Explicit User Approval:** Confirm public repo creation, `git push`, GitHub Actions CI run, and optional profile-README link before executing any remote operation.
