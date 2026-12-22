# Risk Gatekeeper (`risk-gatekeeper`) — Module Memo

## Role & Zero-Trust Boundary
Independent pre-trade and portfolio risk instance (`kind = "risk_gatekeeper"`, `contract = "1.3"`) deployed in its own Compose project (`qsp-mod-risk-gatekeeper`) strictly on `qsp_compute` (`read_only: true`, `cap_drop: [ALL]`, `no-new-privileges: true`, non-root `10001:10001`, `mem_limit: 256m`, `0 docker.sock`).

## Hard Bounds (Causal at `as_of`)
1. **99% Historical Daily CVaR Cap:** throttles proportionally when $\widehat{\text{CVaR}}_{99} > c_{\max}$, vetoes above $1.5\,c_{\max}$.
2. **Max-Drawdown Circuit Breaker:** vetoes risk-changing orders when trailing drawdown exceeds `max_drawdown_cap`.
3. **Liquidity Participation (`% ADV`):** caps order deltas to `max_adv_pct * ADV_20d` and suppresses sub-50 EUR remainders.
4. **Tail Correlation Limit:** throttles gross adjustment by `0.5x` when lower-quartile stressed pairwise correlation exceeds `max_tail_corr`.
5. **Sector Concentration & ETF Overlap:** flags/throttles post-trade sector concentration and ETF overlap breaches.

## Output & Disclaimer
Writes causally stamped approval/throttle/veto checklists to `portfolio.approved_orders` and `/v1/vetoes?as_of=...`. Zero broker connectivity — model calculation, not investment advice.
