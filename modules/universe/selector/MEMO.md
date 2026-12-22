# universe-selector — Causal Asset/ETF Screener & Portfolio Risk Diagnostics (M8)

Attached strictly to `qsp_compute` (`kind: "universe"`, Contract `1.3`).
Provides:
- `GET /v1/screen?as_of=...`: EUR-normalized causal screening across equities, ETFs, and crypto with rolling correlation vs. portfolio.
- `GET /v1/analyze?as_of=...`: holdings, direct vs. look-through sector/currency breakdown, ETF overlap (`sum min(w_A, w_B)` + shared count + effective date), and hierarchical correlation cluster warnings.
- `GET /v1/basket?as_of=...` and admin-only `POST /v1/basket`: bitemporal revisions of `universe.active_basket`.
