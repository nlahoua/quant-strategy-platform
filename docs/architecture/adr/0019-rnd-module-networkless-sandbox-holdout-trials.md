# ADR 0019 — R&D Alpha Lab: Networkless Execution Sandbox, Server-Enforced Hold-Out Barrier, and Full Trial Accounting

- **Status:** Accepted (Milestone M9, Gate G6)
- **Date:** 2026-12-20
- **Context:** `PLAN.md` Rev. 8 §3.10–3.12, `E10`, `E13`, `E26`

## Decision

The autonomous strategy research module (`rnd-alpha-lab`, `kind: rnd`, Contract `1.3`) runs as **two separate hardened containers** under three mandatory invariants:

1. **Networkless Execution Sandbox (`qsp-rnd-sandbox`, `network_mode: none`):**
   - `qsp-rnd-alpha-lab` joins only `qsp_compute` and `qsp_egress` (never `qsp_ingest`), declares `egress.allow`, and **never** executes untrusted candidate Python code in-process.
   - Candidates must first pass a strict static AST whitelist (`math`, `numpy`, `pandas`, `qsp_core.bitemporal`; no dunder attributes, dangerous builtins, bare `except:`, or oversized ASTs).
   - Approved code is dispatched via Arrow spool files on the shared `qsp_rnd_spool` volume to `qsp-rnd-sandbox`, which executes `weights(view, params)` in a child subprocess constrained by wall-clock `timeout`, `RLIMIT_CPU`, `RLIMIT_AS`, and `RLIMIT_FSIZE` and returns **only weight frames** (for both baseline and future-perturbed views).
   - Any candidate whose past weights (`t <= split_ts`) shift by `> 1e-12` under future perturbation is rejected as `lookahead`.

2. **Server-Enforced Hold-Out Barrier (`403 holdout_protected`):**
   - `control-plane` binds `read_ceiling = QSP_RND_TRAIN_CUTOFF_AS_OF` (`2026-03-31T00:00:00Z`) to every `kind: rnd` lease token.
   - `data-hub` rejects any read with `as_of > read_ceiling` or any unbounded endpoint with `403 holdout_protected`.
   - `GET /v1/audit/reads` provides machine-readable evidence that `rnd-alpha-lab` never read beyond `train_cutoff_as_of`.

3. **Full Trial Accounting & Explicit Promotion (`rnd.trials` + `qsp module promote`):**
   - **Every** LLM attempt (including `rejected_ast`, `rejected_sandbox`, `timeout`, `lookahead`, and `below_bar`) is published via `POST /v1/results?kind=rnd_trials` and appended to the SHA-256 hash-chained `TrialLedger`.
   - Only causal evaluated attempts (`below_bar`, `staged`) contribute a per-period excess Sharpe to cross-sectional `var_sr`, while **all `N` attempts** count toward Deflated Sharpe Ratio (`DSR`).
   - Passing candidates are written to gitignored `modules/strategies/_staged/<module_id>/` with `trials = N`, `lineage`, `tests/test_logic.py`, and `MEMO.md`. Promotion to `modules/strategies/` and full-period evaluation (which consumes hold-out budget) requires explicit operator invocation via `qsp module promote <module_id>`.
   - Zero-key fallback (`mock://` deterministic catalog including Red-Team cases and a causal winner) guarantees CI and offline demos never require external API credentials.

## Consequences

- Candidate escapes, resource exhaustion, and look-ahead leaks are contained at multiple independent layers (AST, `network_mode: none`, OS limits, perturbation test, trusted scoring).
- Multiple-testing bias from autonomous iteration is transparently penalized in `DSR(N, Var(SR))`.
- The hold-out slice remains untouched until an operator intentionally promotes a staged candidate.
