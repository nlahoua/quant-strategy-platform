# Contributing to QSP

Thank you for contributing to `quant-strategy-platform` (QSP). Please keep all code, comments, tests, documentation, ADRs, and commit messages in **English**.

## Engineering Workflow

1. **Foundation first:** Implement shared math, schemas, or contracts in `libs/qsp_core` before changing services or modules.
2. **Causality by construction:** Every `data-hub` read requires `as_of` (`HTTP 400` if omitted), strategies read solely through `PointInTimeView` (`knowledge_time <= t`) with `lag >= 1`, and every grid configuration must pass the future-perturbation causality test bit-identically. Zero-phase `filtfilt`/`sosfiltfilt` is forbidden in production paths.
3. **Security & Zero-Trust invariants:**
   - Never mount `/var/run/docker.sock`.
   - Maintain strict separation across `qsp_edge`, `qsp_compute`, `qsp_ingest`, and `qsp_egress` (`enable_icc=false`).
   - Declare `egress.allow` on every module touching `qsp_egress`.
   - Keep `read_only: true`, `cap_drop: [ALL]`, `no-new-privileges: true`, non-root `10001:10001`, explicit CPU/RAM/PID limits, and `OMP/OPENBLAS/MKL_NUM_THREADS=1`.
4. **Privacy Invariant 13:** Never commit, copy into Docker images, log, emit in metrics, or include in screenshots any `config/portfolios/user_*.toml` file. Use `config/portfolios/demo_portfolio.toml` for all tests, CI, demos, and documentation.
5. **Dual-layer math parity:** Any change to a strategy (`strat-*`), `allocator`, or `portfolio-optimizer` must keep LaTeX in `MEMO.md` and `docs/strategies-math-and-kpis.md` 1:1 consistent with `libs/qsp_core/src/qsp_core/math_spec.py`.

## Verification Commands

```bash
uv run ruff check . --extend-exclude modules/strategies/_staged
uv run ruff format --check . --extend-exclude modules/strategies/_staged
uv run mypy tools/qsp_cli/src/qsp_cli libs/qsp_core/src/qsp_core libs/qsp_sdk/src/qsp_sdk services/control-plane/control_plane services/data-hub/data_hub
uv run pytest --cov=qsp_core --cov=qsp_sdk --cov=control_plane --cov=data_hub
```

Inside `services/ui-workbench`:

```bash
npm test
npm run build
```

Verify gzip bundle budgets remain below `main < 260 KiB` (`266,240 B`) and `layout.worker < 600 KiB` (`614,400 B`).

## Adding a Module

Follow [`docs/extending.md`](docs/extending.md) to scaffold a new strategy or data source with `qsp module init` and validate it against `tests/conformance/test_module_conformance.py`.
