# rnd-alpha-lab — Autonomous R&D Alpha Lab (M9, Gate G6)

Two-container hardened module implementing causal, sandboxed alpha research with strict hold-out protection and full trial accounting.

## Architecture & Zero-Trust Boundaries
- **`qsp-rnd-alpha-lab` (`role: main`):** Attached only to `qsp_compute` and `qsp_egress` (never `qsp_ingest`). Orchestrates LLM proposals (`mock://` deterministic catalog when unconfigured or missing `QSP_LLM_API_KEY`), runs the static AST whitelist gate, dispatches Arrow jobs over the shared `qsp_rnd_spool` volume, performs trusted scoring via `qsp_core.engine` and `qsp_core.stats`, stages passing strategies to `modules/strategies/_staged/`, and publishes all attempts to `data-hub` (`rnd.trials`). **Never executes candidate code in-process.**
- **`qsp-rnd-sandbox` (`role: sandbox`):** `network_mode: none` (`networks: []`). Shares only `qsp_rnd_spool`. Executes untrusted `weights(view, params)` inside a subprocess constrained by `timeout`, `RLIMIT_CPU`, `RLIMIT_AS`, and `RLIMIT_FSIZE`, returning only weight Arrow frames for both baseline and future-perturbed inputs.

## Hold-Out Protection & Trial Accounting
- `control-plane` attaches `read_ceiling = QSP_RND_TRAIN_CUTOFF_AS_OF` (`2026-03-31T00:00:00Z`) to `rnd-alpha-lab`'s lease token.
- `data-hub` enforces `403 holdout_protected` on every read with `as_of > read_ceiling` or unbounded listings; `/v1/audit/reads` provides proof of `max_as_of <= train_cutoff_as_of`.
- **Every** attempt (including `rejected_ast`, `rejected_sandbox`, `timeout`, `lookahead`, and `below_bar`) is recorded in `rnd.trials` and the append-only SHA-256 `TrialLedger`. Only causal evaluated attempts (`below_bar`, `staged`) contribute to per-period `var_sr`, while all `N` attempts count toward DSR.

## Promotion
Winning candidates are written to gitignored `modules/strategies/_staged/<module_id>/` with `trials = N`, `lineage`, `tests/test_logic.py`, and `MEMO.md`. Promotion requires explicit operator action:

```powershell
uv run qsp module promote <module_id>
```

which runs conformance validation and the local causality `pytest` test before moving the package into `modules/strategies/` and triggering full-period evaluation (consuming hold-out budget).
