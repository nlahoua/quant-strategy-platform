# A new strategy in 15 minutes

This guide also shows that the platform is extensible. You add a strategy **without touching the core**:
no compose edit, no gateway reload, no registry config, no UI change. The steps below are the same ones
that gate G2 of `scripts/verify_m0_demo.py` runs automatically.

## 1. Scaffold (≈ 10 s)

```bash
qsp module init strat-my-idea --label "My Idea"
```

This creates `modules/strategies/strat-my-idea/`:

| File | What it is |
|---|---|
| `module.manifest.json` | the contract: id, version, **required capabilities**, `trials`, resources, UI label and colour |
| `src/strat_my_idea/logic.py` | **the only file you have to change**: pure strategy logic, no I/O |
| `src/strat_my_idea/main.py` | wiring to the runtime (lease, heartbeat, `/v1/run`, provenance); usually left as is |
| `tests/test_logic.py` | a run-and-causality test that already passes |
| `Dockerfile`, `docker-compose.yml` | its own compose project, attached **only** to `qsp_compute` |
| `MEMO.md` | the investment memo you fill in at the end |

The scaffold is runnable as it is (daily time-series momentum), so you can do step 3 first if you like.

### The topology block (contract 1.1, egress allowlist since 1.2)

The manifest also declares where the module lives. `qsp module add` refuses a module whose declaration,
compose file or hardening does not match (`qsp_cli.conformance`), and CI runs the same check on every module:

```json
"topology": {
  "compose_project": "qsp-mod-strat-my-idea",
  "networks": ["qsp_compute"],
  "containers": [{ "name": "qsp-strat-my-idea", "role": "main", "networks": ["qsp_compute"] }]
}
```

- `compose_project` must be `qsp-mod-<module_id>`.
- `networks` must contain the kind's home zone and nothing the kind may not join: strategies, allocators and
  observability `qsp_compute` only; sources `qsp_ingest` (+ `qsp_egress` for online APIs); R&D `qsp_compute`
  (+ `qsp_egress` for the LLM).
- Extra containers are `sidecar`, `storage` or `sandbox`; a `sandbox` has **no** network at all.
- A module on `qsp_egress` also names the internet hosts it may contact (contract 1.2):
  `"egress": { "allow": ["api.example.org", "*.cdn.example.org"] }`. The SDK's HTTP client refuses every other
  host, redirects included. The conformance suite requires the block and checks that your offline fixtures use
  only listed hosts. It is an SDK control, not a network control ([ADR 0004](architecture/adr/0004-zero-trust-networks.md)).
- The compose service must match: same networks, read-only rootfs, `cap_drop: ALL`, `no-new-privileges`,
  a non-root `user`, CPU, memory and PID limits, a healthcheck, no published ports, no Docker socket.

At runtime the platform checks the declaration against reality: the registration source IP must be in the
declared zone, and the isolation probes the platform hands out must come back green
([ADR 0016](architecture/adr/0016-topology-without-the-socket.md)). Both show up on the workbench's
*Architecture & Network Map*.

## 2. Write the logic (the 14 minutes)

```python
def run(view: PointInTimeView, params: dict | None = None, cancelled=lambda: False) -> dict:
    close = view.panel("close", vintage="first_release")  # what a live system saw
    pnl = view.panel("close", vintage="latest")  # what actually happened
    weights = ...  # decided at the close of t
    book = run_backtest(weights, pnl.pct_change().fillna(0.0))  # executed at t+1, costs on turnover
    return {"book": book, "signals": weight_changes(weights), "diagnostics": {}}
```

The platform enforces these rules. They are not conventions:

- **Reads need your lease token.** `StrategyContext` attaches it for you; a read without it is refused
  (`401`) and every read is attributed to your module in the data-hub's audit.
- **You cannot see the future.** The `PointInTimeView` holds only rows with `knowledge_time ≤ as_of`.
  Asking for anything beyond that raises `LookAheadError`. The data-hub filters the same way server-side.
- **First release vs. latest.** Use the first-release vintage for signals and the latest vintage for
  P&L. Data revisions then cost you what they would have cost live.
- **Declare your trials, and publish your grid.** If you tried 8 parameter sets, set `"trials": 8` in the
  manifest, and pass every configuration to `ctx.publish(..., trials=[{"params": {...}, "book": frame}, ...])`
  (see `strat-garch-breakout`). The data-hub records each configuration in a hash-chained trial ledger; the
  Deflated Sharpe uses the number of distinct configurations ever evaluated and the measured dispersion of their
  Sharpe ratios, and walk-forward and PBO run on the grid. Without a grid the DSR falls back to the declared
  number and a null dispersion, and PBO and OOS/IS stay grey.
- **Publish impact inputs if you can.** A book column `impact_unit` (see `qsp_core.costs.SquareRootImpact`)
  lets the scorecard price any capital without a re-run; `benchmark_return` adds the relative KPIs.
- **Weights are fractions of capital per symbol.** Gross exposure above 1 is leverage, and turnover is
  charged at the configured costs.
- **Publish what explains your model.** Everything in `diagnostics` is stored with the run and rendered in the
  tearsheet: scalars as a table, lists of records (for example a tutorial → hardened waterfall) as tables. See
  `strat-cluster-momentum`.
- **Declare where you can run.** If one of your capabilities has no usable online source yet, set `data_modes` (for
  example `["simulated", "hybrid", "replay"]`). The scheduler then neither plans that capability nor runs your
  module in other modes, so an online pipeline does not fail because of you.
- **Any calendar works.** Crypto books (every day) and equity books (sessions) can be compared: the scorecard
  compounds bars between common rows and annualises by calendar density
  ([ADR 0025](architecture/adr/0025-mixed-calendars-and-factor-attribution.md)). Label bars at their close.

## 3. Test (≈ 20 s)

```bash
uv run pytest modules/strategies/strat-my-idea/tests
```

The template test perturbs all prices after a cut-off and asserts that no weight before the cut-off
changes. This mechanically catches look-ahead bugs: `shift(-1)`, centred windows, full-sample
normalisation.

## 4. Hot-plug (≈ 3 s after the image is built)

```bash
qsp module add strat-my-idea          # or: qsp module add modules/strategies/strat-my-idea/
```

These things now happen without any further action:

1. The container starts in its own compose project `qsp-mod-strat-my-idea`, on `qsp_compute` only.
2. It registers itself with the control-plane (TTL lease, heartbeat every 5 s). No Docker socket is
   involved anywhere.
3. The gateway routes `/api/modules/strat-my-idea/` through `auth_request` and Docker DNS. If the
   observability module runs, Prometheus picks it up through HTTP service discovery.
4. The control-plane checks its contract endpoints and its zone; the module runs the isolation probes and
   reports them with the next heartbeat. It appears on the network map within seconds.
5. The scheduler sees the `module_added` event and **backtests the new module on the active snapshot**.
6. The workbench refreshes over SSE. The new strategy appears in the equity chart, the scorecard and
   the correlation matrix.

## 5. Judge it

```bash
qsp compare --cost-bps 10              # scorecard with PSR, DSR and the traffic-light verdict
qsp compare --cost-bps 25              # does it survive realistic costs?
qsp compare --min-dsr 0.95             # CI gate: exit code 2 if any strategy fails
qsp compare --validate --aum 1e7       # PBO, OOS/IS and the committee decision, impact at $10 m
qsp tearsheet strat-my-idea            # one-page tearsheet in .qsp/reports/
```

The thresholds and definitions are in [`methodology.md`](methodology.md).

Then fill in `MEMO.md`: hypothesis, data, method, trials, results and verdict. The memos of
`strat-garch-breakout` and `strat-trend-carry` show the expected tone. A positive Sharpe that fails the
DSR is called "not significant", not "promising".

## Removing it

```bash
qsp module remove strat-my-idea        # SIGTERM → drain → unregister; results stay in the store
```

A module that crashes (`SIGKILL`) disappears after its lease expires (≤ 20 s). Nothing else restarts.
Gate G2 checks this blast radius.

---

# A new data source

Sources are modules too. `qsp module init --kind source` scaffolds one from `templates/source/`; the five online
sources of M2 (`binance`, `yahoo`, `kenneth-french`, `fred`, `wikipedia`) were built from it.

```bash
qsp module init my-source --kind source   # modules/sources/my-source: provider, main, test, fixtures, manifest
```

## What you write

- **`provider.py`**: fetch and parse, nothing else. Return a frame with exactly the columns of your
  capability's schema in Data Contract v1 (`qsp_core.contract.CAPABILITY_SPECS`; `qsp doctor` prints the
  fingerprints). The checklist in the template's docstring covers the rules that matter:
  - `event_time` is what the row describes; `knowledge_time` is when it became public. For a backfill use
    `stamp_knowledge(event_time, publication_lag, fetched_at)`; never earlier than `event_time`.
  - Units as the contract says (decimals, not percent). Drop the running bar or day.
  - Corrections need no special code: push what the provider says. The data-hub drops unchanged rows and stamps
    changed values as revisions.
- **`main.py`**: the refresh. Ask the data-hub what it already has (`ctx.coverage(capability)`), fetch the rest,
  push it in an append session (`ctx.open(write="append")`, `ctx.push_frame`, `ctx.close()`).
- **`module.manifest.json`**: `provides` your capabilities, `data_modes: ["online"]`, networks
  `qsp_ingest` + `qsp_egress`, and `egress.allow` with the provider's host names. The conformance suite rejects
  anything else for an online source. On the map the source then sits on the egress/ingest line.

## What you get for free

`qsp_core.ingest.HttpFetcher` gives every source the same manners: a rate limit per host, retries with backoff
on transport errors, `429` and `5xx`, `Retry-After` honoured, a request counter exported as
`qsp_source_http_requests_total{host,status}`, and a generic User-Agent
(`quant-strategy-platform/<version> (research software)`, plus `QSP_HTTP_CONTACT` if you set one in `.env`).
With `QSP_SOURCE_FIXTURES` set it serves responses from `tests/fixtures/index.json` instead of the network,
which is how the module's own tests run offline. Fixtures are synthetic: no third-party data in the repository.

## Plug it in

```bash
uv run pytest modules/sources/my-source        # offline, against the fixtures
qsp module add my-source                       # registers from qsp_ingest within seconds, probes green
qsp mode online && qsp run                     # refresh, validate, snapshot, backtest
qsp quarantine                                 # rows the data-hub refused, with reasons
```

If another source already provides the capability in the same mode, the scheduler refuses to guess: pick one in
`[data.routing]` of `qsp.toml`. To try live data under strategies calibrated on the simulator, route only that
capability and switch with `qsp mode hybrid`. Freeze the result with `qsp snapshot freeze`: for live data this also
writes a verified bundle under `.qsp/snapshots/`, so `replay` reproduces the run bit for bit on a fresh machine.
