"""Dual-Layer Mathematical & Archetype KPI Registry for QSP strategies.

Provides structured KaTeX-ready mathematical derivations (matching the exact Python
implementations 1:1) and archetype-specific quality KPI definitions populated
dynamically from evaluation documents.

Contract (see ``.agents/skills/math-kpi-spec/SKILL.md``):
* ``module_id``, ``title``, ``archetype``, ``calendar`` (252 or 365), ``data_mode``
* ``sections``: ordered list of 5 chapters (``filtration``, ``estimators``,
  ``optimization``, ``execution_costs``, ``bias_decomposition``), each with
  ``{id, title, latex_blocks, prose, source_ref}``.
* ``kpis``: ordered list of
  ``{key, label, formula_latex, target_range, red_flag, value_sim, value_live, measured, unit, status}``.
* ``waterfall``: bias-decomposition rows from ``eval_doc["diagnostics"]["waterfall"]`` when present.
"""

from __future__ import annotations

import math
from typing import Any

MATH_SPEC_IDS: tuple[str, ...] = (
    "strat-cluster-momentum",
    "strat-sentiment",
    "strat-garch-breakout",
    "strat-garch-intraday",
    "strat-trend-carry",
    "strat-dsp-kalman",
    "strat-stat-arb",
    "strat-macro-etf-rotator",
    "strat-residual-momentum",
    "strat-dsp-supersmoother",
    "allocator",
    "portfolio-optimizer",
)

_COST_LATEX = (
    r"r^{\mathrm{net}}_t = s \left(r^{\mathrm{gross}}_t - \frac{c}{10^4}\,\tau_t\right)"
    r" - s^{3/2}\sqrt{A}\cdot\mathrm{impact\_unit}_t"
)
_IMPACT_LATEX = (
    r"\mathrm{impact\_unit}_t = \sum_{i} Y\,\hat{\sigma}_{i,t-1}\,"
    r"\frac{|\Delta w_{i,t}|^{3/2}}{\sqrt{\mathrm{ADV}_{i,t-1}}}"
)


def _num(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _get_path(doc: dict[str, Any] | None, path: str) -> Any:
    cur: Any = doc
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _is_live_mode(data_mode: str | None, data_origin: str | None = None) -> bool:
    for val in (data_origin, data_mode):
        if not val:
            continue
        low = str(val).lower()
        if "online" in low or "hybrid" in low:
            return True
    return False


def _status_for(value: float | None, spec: dict[str, Any]) -> str:
    if value is None or not math.isfinite(value):
        return "grey"
    green_lo = spec.get("green_lo")
    green_hi = spec.get("green_hi")
    yellow_lo = spec.get("yellow_lo")
    yellow_hi = spec.get("yellow_hi")
    if green_lo is not None or green_hi is not None:
        in_green = (green_lo is None or value >= green_lo) and (green_hi is None or value <= green_hi)
        if in_green:
            return "green"
        in_yellow = (yellow_lo is None or value >= yellow_lo) and (yellow_hi is None or value <= yellow_hi)
        if in_yellow:
            return "yellow"
        return "red"
    return "grey"


def _sec(
    sec_id: str,
    title: str,
    latex_blocks: list[str],
    prose: str,
    source_ref: str,
) -> dict[str, Any]:
    return {
        "id": sec_id,
        "title": title,
        "latex_blocks": latex_blocks,
        "prose": prose,
        "source_ref": source_ref,
    }


def _kpi_def(
    key: str,
    label: str,
    formula_latex: str,
    target_range: str,
    red_flag: str,
    unit: str,
    source_path: str,
    *,
    fallback_paths: tuple[str, ...] = (),
    green_lo: float | None = None,
    green_hi: float | None = None,
    yellow_lo: float | None = None,
    yellow_hi: float | None = None,
) -> dict[str, Any]:
    return {
        "key": key,
        "label": label,
        "formula_latex": formula_latex,
        "target_range": target_range,
        "red_flag": red_flag,
        "unit": unit,
        "source_path": source_path,
        "fallback_paths": fallback_paths,
        "green_lo": green_lo,
        "green_hi": green_hi,
        "yellow_lo": yellow_lo,
        "yellow_hi": yellow_hi,
    }


_SPECS: dict[str, dict[str, Any]] = {
    "strat-cluster-momentum": {
        "module_id": "strat-cluster-momentum",
        "title": "Cluster Momentum (S1)",
        "archetype": "Clustering / Factor Equity",
        "calendar": 252,
        "sections": [
            _sec(
                "filtration",
                "Information Filtration & Causal State Space",
                [
                    (
                        r"\mathcal{F}_t = \left\{ X_{i,\tau} : \tau \le t \;\land\;"
                        r" \mathrm{knowledge\_time}(X_{i,\tau}) \le t \right\}"
                    ),
                    (
                        r"M_t = \left\{ i : \mathrm{member}_{i,\tau^*} = 1,\;"
                        r" \tau^* = \max\{\tau \le t : \mathrm{knowledge\_time} \le t\} \right\}"
                    ),
                    (
                        r"\mathrm{FF}_m \text{ enters iff } \max_{d \in m}"
                        r" \mathrm{knowledge\_time}(d) \le t \quad (\approx 60\text{-day lag})"
                    ),
                ],
                "Month-end decisions read only first-release OHLCV, point-in-time index membership "
                "(resolved via `resolve_index_id`), and Fama-French 5 factors already published at decision "
                "time t. Target weights decided at close t execute at t + 1 (lag >= 1) and are marked on "
                "latest-vintage adjusted closes.",
                "modules/strategies/strat-cluster-momentum/src/cluster_momentum/logic.py",
            ),
            _sec(
                "estimators",
                "Signal & Estimator Equations",
                [
                    (
                        r"\mathrm{GK}_{i,t} = \tfrac{1}{2}\left(\ln\frac{H_{i,t}}{L_{i,t}}\right)^2"
                        r" - (2\ln 2 - 1)\left(\ln\frac{C_{i,t}}{O_{i,t}}\right)^2"
                    ),
                    (
                        r"\mathrm{RSI}_{i,t}(20) = 100 - \frac{100}"
                        r"{1 + \mathrm{RMA}_{20}(\Delta C^+_{i,t}) / \mathrm{RMA}_{20}(\Delta C^-_{i,t})},"
                        r" \quad \alpha = \frac{1}{20}"
                    ),
                    (
                        r"r^{(h)}_{i,m} = \left(1 + \mathrm{clip}_{[q_{0.005}, q_{0.995}]}"
                        r"(R^{(h)}_{i,m})\right)^{1/h} - 1, \quad h \in \{1,2,3,6,9,12\}"
                    ),
                    (
                        r"\mathrm{bb\_pos}_{i,t} = \frac{\ln(1+C_{i,t}) - (\mu_{20} - 2\sigma_{20})}"
                        r"{4\sigma_{20}}, \quad \sigma_{20} \text{ with } \mathrm{ddof}=0"
                    ),
                    (
                        r"\mathrm{TARGET\_RSI}_k = \begin{cases} [35,50,65] & k=3 \\"
                        r" [30,45,55,70] & k=4 \\ [30,40,50,60,70] & k=5 \end{cases}"
                    ),
                    (
                        r"z_{i,j} = \mathrm{clip}\!\left(\frac{x_{i,j} - \mu_j}{\sigma_j},\,-3,\,3\right),"
                        r" \quad c^* = \arg\max_c \bar{z}_{c,\mathrm{RSI}}"
                    ),
                ],
                "Liquidity filters keep the top `top_n` = 150 members by trailing 60-month average dollar "
                "volume. Hardened features replace full-sample ATR/MACD z-scores with scale-free ratios "
                "(`atr/close`, `macd/close`), Bollinger Bands use `log1p(adj_close)` with population std "
                "(`ddof=0`), returns are clipped cross-sectionally at [0.5%, 99.5%], rolling FF5 betas use "
                "`beta_months` = 24 published factor months, and Lloyd K-Means is seeded at `TARGET_RSI[k]` "
                "on standardized features.",
                "libs/qsp_core/src/qsp_core/features.py, cluster.py; cluster_momentum/logic.py",
            ),
            _sec(
                "optimization",
                "Portfolio Construction & Optimization",
                [
                    (
                        r"\hat{\mu}_i = \left(\prod_{d=1}^{T}(1 + r_{i,d})\right)^{252/T} - 1,"
                        r" \quad \hat{\Sigma} = 252 \cdot \left((1-\delta)\hat{S} + \delta\,\bar{v}\,I\right)"
                    ),
                    (
                        r"\hat{S} = \frac{1}{T} X_c^\top X_c, \quad \bar{v} = \frac{\mathrm{tr}(\hat{S})}{N},"
                        r" \quad \delta = \frac{\min(\hat{\beta}, \hat{d})}{\hat{d}}"
                    ),
                    (
                        r"\max_{w} \frac{w^\top \hat{\mu} - r_f}{\sqrt{w^\top \hat{\Sigma} w}}"
                        r" \quad \text{s.t.} \quad \mathbf{1}^\top w = 1,"
                        r"\; \frac{1}{2N} \le w_i \le w_{\max} = 0.10"
                    ),
                ],
                "Within the highest-RSI cluster, weights maximize the annualized Sharpe ratio over a trailing "
                "`cov_months` = 12 window (252 trading sessions/year) using Ledoit-Wolf shrinkage covariance "
                "(`* 252`). Lower bound is rounded to `round(1 / (2 * len(names)), 3)`. If bounds are "
                "infeasible, no asset exceeds `r_f`, or SLSQP fails to converge, the optimizer falls back to "
                "equal weight 1/N and increments the fallback counter.",
                "libs/qsp_core/src/qsp_core/portfolio.py; cluster_momentum/logic.py",
            ),
            _sec(
                "execution_costs",
                "Execution, Carry & Market Impact Model",
                [
                    (
                        r"w^{\mathrm{held}}_t = w_{t-\mathrm{lag}}, \quad \mathrm{lag} \ge 1,"
                        r" \quad \tau_t = \sum_i |w^{\mathrm{held}}_{i,t} - w^{\mathrm{held}}_{i,t-1}|"
                    ),
                    _COST_LATEX,
                    _IMPACT_LATEX,
                ],
                "Decisions made at month-end close t execute at t + 1 (daily sessions, 252/year). No funding "
                "carry applies to spot equities. Trailing volatility (`window_days=20`, shifted by 1) and ADV "
                "(`window_days=20`, shifted by 1) feed the Almgren-Thum-Hauptmann-Li square-root impact model "
                "scaled by `s^1.5 * sqrt(A)`.",
                "libs/qsp_core/src/qsp_core/engine.py, costs.py",
            ),
            _sec(
                "bias_decomposition",
                "Tutorial → Hardened Bias Decomposition",
                [
                    (
                        r"\Delta \mathrm{SR}_j = \mathrm{SR}_{\mathrm{step}\;j}"
                        r" - \mathrm{SR}_{\mathrm{step}\;j-1} \quad (2017\text{-}10 \text{ to } 2023\text{-}08)"
                    ),
                ],
                "Five cumulative switches isolate course shortcuts: (1) tutorial baseline (survivorship, "
                "full-sample scaling, fixed cluster `k-1`, sample covariance), (2) + point-in-time universe, "
                "(3) + causal features and factor publication lag, (4) + standardized features and max-RSI "
                "centroid selection, (5) + Ledoit-Wolf shrinkage covariance. Model selection uses only the "
                "research window (<= 2021-12-31); post-publication window starts 2023-11-01.",
                "modules/strategies/strat-cluster-momentum/src/cluster_momentum/logic.py#WATERFALL",
            ),
        ],
        "kpis": [
            _kpi_def(
                "silhouette",
                "Mean Silhouette Score",
                r"\bar{s} = \frac{1}{N}\sum_{i=1}^{N}\frac{b(i) - a(i)}{\max\{a(i), b(i)\}}",
                "[0.10, 0.50]",
                "< 0.05 (weak separation)",
                "score",
                "diagnostics.silhouette",
                green_lo=0.10,
                yellow_lo=0.05,
            ),
            _kpi_def(
                "cluster_stability_ari",
                "Month-to-Month ARI",
                (
                    r"\mathrm{ARI} = \frac{\sum_{ij}\binom{n_{ij}}{2} - \mathbb{E}[\mathrm{RI}]}"
                    r"{\tfrac{1}{2}(\sum_i\binom{a_i}{2}+\sum_j\binom{b_j}{2}) - \mathbb{E}[\mathrm{RI}]}"
                ),
                "[0.30, 0.90]",
                "< 0.20 (unstable regime)",
                "index",
                "diagnostics.cluster_stability_ari",
                green_lo=0.30,
                yellow_lo=0.20,
            ),
            _kpi_def(
                "optimizer_fallback_rate",
                "Optimizer Fallback Rate",
                r"\mathrm{fallback} = \frac{\#\{\mathrm{SLSQP\ failed\ or\ infeasible}\}}{M}",
                "<= 10%",
                "> 30% (frequent 1/N fallback)",
                "pct",
                "diagnostics.optimizer_fallback_rate",
                green_hi=0.10,
                yellow_hi=0.30,
            ),
            _kpi_def(
                "effective_n",
                "Effective N (1/HHI)",
                r"N_{\mathrm{eff}} = \frac{\left(\sum_i |w_i|\right)^2}{\sum_i w_i^2}",
                ">= 10",
                "< 5 (concentrated)",
                "names",
                "diagnostics.effective_n",
                green_lo=10.0,
                yellow_lo=5.0,
            ),
            _kpi_def(
                "ff5_r2",
                "FF5+MOM Factor R^2",
                r"R^2 = 1 - \frac{\sum_t \hat{\varepsilon}_t^2}{\sum_t (r_t - \bar{r})^2}",
                "[0.50, 0.90]",
                "> 0.95 (pure factor beta)",
                "ratio",
                "factor_attribution.r2",
            ),
            _kpi_def(
                "ff5_alpha_t",
                "FF5+MOM Alpha t (NW)",
                (
                    r"t_{\mathrm{NW}}(\hat{\alpha}) ="
                    r" \frac{\hat{\alpha}}{\widehat{\mathrm{SE}}_{\mathrm{NW}}(\hat{\alpha})}"
                ),
                ">= 2.0",
                "< 0.0 (negative alpha)",
                "t",
                "factor_attribution.alpha_t",
                green_lo=2.0,
                yellow_lo=0.0,
            ),
            _kpi_def(
                "holdout_sharpe",
                "Hold-Out Sharpe (2022+)",
                r"\mathrm{SR}_{\mathrm{HO}} = \frac{\bar{r}_{\mathrm{HO}}}{s_{\mathrm{HO}}}\sqrt{252}",
                ">= 0.50",
                "< 0.0",
                "ratio",
                "diagnostics.holdout_sharpe",
                green_lo=0.50,
                yellow_lo=0.0,
            ),
            _kpi_def(
                "post_publication_sharpe",
                "Post-Pub Sharpe (2023-11+)",
                (
                    r"\mathrm{SR}_{\mathrm{PP}} = "
                    r"\frac{\overline{r^{\mathrm{net}}_{\mathrm{PP}} - r_f}}"
                    r"{s(r^{\mathrm{net}}_{\mathrm{PP}} - r_f)}\sqrt{252}"
                ),
                ">= 0.30",
                "< 0.0",
                "ratio",
                "post_publication.sharpe",
                green_lo=0.30,
                yellow_lo=0.0,
            ),
        ],
    },
    "strat-sentiment": {
        "module_id": "strat-sentiment",
        "title": "Wikipedia Attention / Sentiment (S2)",
        "archetype": "Cross-Sectional Alt-Data / Attention",
        "calendar": 252,
        "sections": [
            _sec(
                "filtration",
                "Information Filtration & Causal State Space",
                [
                    (
                        r"\mathcal{F}_t = \left\{ (C_{i,\tau}, V_{i,\tau}, M_{i,\tau}) : \tau \le t"
                        r" \;\land\; \mathrm{knowledge\_time} \le t \right\}"
                    ),
                    (
                        r"\mathrm{knowledge\_time}(V_{i,d}) = d + 36\mathrm{h}"
                        r" \quad (\text{decision day views excluded})"
                    ),
                ],
                "Month-end cross-sections mask out any Wikipedia pageview day whose `knowledge_time > t` "
                "(36 h publication lag). Index membership is strictly point-in-time (resolved via "
                "`resolve_index_id`). Decisions at close t execute at t + 1.",
                "modules/strategies/strat-sentiment/src/sentiment/logic.py",
            ),
            _sec(
                "estimators",
                "Signal & Estimator Equations",
                [
                    (
                        r"v_{i,d} = \ln(1 + \mathrm{views}_{i,d}), \quad L_{i,t} = \frac{1}{|W_t|}"
                        r"\sum_{d \in W_t} v_{i,d}, \quad |W_t| = w \in \{14,28\}"
                    ),
                    (
                        r"\bar{v}_{i,b} = \frac{1}{w}\sum_{d \in B_b} v_{i,d}, \quad b = 1,\dots,n_b,"
                        r" \quad n_b = \left\lfloor \frac{364}{w} \right\rfloor"
                    ),
                    (
                        r"z_{i,t} = \frac{L_{i,t} - \mu_{i,t}}{\sigma_{i,t}}, \quad"
                        r" \sigma_{i,t} = \mathrm{std}_{b}(\bar{v}_{i,b},\;\mathrm{ddof}=1)"
                    ),
                    (
                        r"\mathrm{eligible}_{i,t} \iff M_{i,t} = 1 \;\land\; \exp(L_{i,t}) - 1 \ge 50"
                        r" \;\land\; \text{valid blocks} \ge \lfloor 0.7\,n_b \rfloor"
                    ),
                ],
                "Daily views are transformed with `log1p(views)`. Each stock's current window mean `L_{i,t}` "
                "is standardized against its own trailing `n_b = baseline_days // window_days` non-overlapping "
                "blocks (13 blocks for 364/28) using sample std (`ddof=1`). Windows require at least `w // 2` "
                "finite days; at least 10 eligible names are required.",
                "modules/strategies/strat-sentiment/src/sentiment/logic.py#attention_at",
            ),
            _sec(
                "optimization",
                "Portfolio Construction & Variants",
                [
                    (
                        r"w^{\mathrm{top}N}_{i,t} = \begin{cases} 1/N & i \in \mathrm{top}_N(z_{\cdot,t})"
                        r" \\ 0 & \text{otherwise} \end{cases}, \quad N \in \{5, 10\}"
                    ),
                    (
                        r"w^{\mathrm{LS}}_{i,t} = \begin{cases} +1/q & i \in Q_5 \\ -1/q & i \in Q_1"
                        r" \\ 0 & \text{otherwise} \end{cases}, \quad q = \max(1, \lfloor M / 5 \rfloor)"
                    ),
                ],
                "Three equal-weighted variants are evaluated across `window_days` in {14, 28}: `top5`, "
                "`top10`, and market-neutral `long_short` (top vs bottom quintile). Selection picks the "
                "highest gross Sharpe over the research window (2016-01-01 to 2021-12-31) only; hold-out "
                "(2022+) and post-publication (2023-11+) are reported separately.",
                "modules/strategies/strat-sentiment/src/sentiment/logic.py#portfolio",
            ),
            _sec(
                "execution_costs",
                "Execution, Carry & Market Impact Model",
                [
                    (
                        r"w^{\mathrm{held}}_t = w_{t-\mathrm{lag}}, \quad \mathrm{lag} \ge 1,"
                        r" \quad \tau_t = \sum_i |w^{\mathrm{held}}_{i,t} - w^{\mathrm{held}}_{i,t-1}|"
                    ),
                    _COST_LATEX,
                    _IMPACT_LATEX,
                ],
                "Targets update at month-end close t and execute at t + 1 on the 252-session equity "
                "calendar. Square-root impact uses lagged 20-day volatility and ADV from first-release close "
                "and volume.",
                "libs/qsp_core/src/qsp_core/engine.py, costs.py",
            ),
            _sec(
                "bias_decomposition",
                "Tutorial → Hardened Bias Decomposition",
                [
                    (
                        r"\mathrm{SE}_{\mathrm{Lo}}(\widehat{\mathrm{SR}}_m) = \sqrt{"
                        r"\frac{1 - \hat{\gamma}_3 \widehat{\mathrm{SR}}_m + \frac{\hat{\gamma}_4 - 1}{4}"
                        r"\widehat{\mathrm{SR}}_m^2}{n - 1}}"
                    ),
                    (
                        r"\Delta \mathrm{IC}_j = \overline{\mathrm{IC}}_{\mathrm{step}\;j}"
                        r" - \overline{\mathrm{IC}}_{\mathrm{step}\;j-1}"
                    ),
                ],
                "Four cumulative switches remove course shortcuts: (1) tutorial baseline (today's list, "
                "engagement level, full-month data), (2) + point-in-time membership, (3) + abnormal attention "
                "z-score instead of level (removes size bias), (4) + 36 h publication lag. The course's "
                "10-month window is audited with Lo/Mertens 95% confidence intervals.",
                "modules/strategies/strat-sentiment/src/sentiment/logic.py#WATERFALL",
            ),
        ],
        "kpis": [
            _kpi_def(
                "ic_mean",
                "Spearman Rank IC (1m)",
                r"\overline{\mathrm{IC}} = \frac{1}{M}\sum_{m=1}^{M} \rho_s(z_m, r_{m+1})",
                ">= 0.02",
                "<= 0.00 (no predictive power)",
                "ic",
                "diagnostics.ic_mean",
                green_lo=0.02,
                yellow_lo=0.0,
            ),
            _kpi_def(
                "ic_t",
                "IC t-statistic",
                r"t_{\mathrm{IC}} = \frac{\overline{\mathrm{IC}}}{s_{\mathrm{IC}}}\sqrt{M}, \quad \mathrm{ddof}=1",
                ">= 2.0",
                "< 1.0 (noise)",
                "t",
                "diagnostics.ic_t",
                green_lo=2.0,
                yellow_lo=1.0,
            ),
            _kpi_def(
                "ic_ir",
                "IC Information Ratio",
                r"\mathrm{IC\text{-}IR} = \frac{\overline{\mathrm{IC}}}{s_{\mathrm{IC}}}",
                ">= 0.25",
                "<= 0.0",
                "ratio",
                "diagnostics.ic_ir",
                green_lo=0.25,
                yellow_lo=0.0,
            ),
            _kpi_def(
                "quintile_spread_annual",
                "Q5-Q1 Spread (Annual)",
                r"S_{Q5-Q1} = 12 \cdot \overline{(r_{Q5,m} - r_{Q1,m})}",
                ">= 5%",
                "<= 0%",
                "pct",
                "diagnostics.quintile_spread_annual",
                green_lo=0.05,
                yellow_lo=0.0,
            ),
            _kpi_def(
                "quintile_spread_t",
                "Q5-Q1 Spread t-stat",
                r"t_{Q5-Q1} = \frac{\bar{d}}{s_d}\sqrt{M}",
                ">= 2.0",
                "< 1.0",
                "t",
                "diagnostics.quintile_spread_t",
                green_lo=2.0,
                yellow_lo=1.0,
            ),
            _kpi_def(
                "coverage_ratio",
                "Universe Coverage Ratio",
                r"\mathrm{cov} = \frac{1}{M}\sum_{m=1}^{M}\frac{|\mathrm{eligible}_m|}{|\mathrm{members}_m|}",
                ">= 70%",
                "< 50% (missing alt-data)",
                "pct",
                "diagnostics.coverage_ratio",
                green_lo=0.70,
                yellow_lo=0.50,
            ),
            _kpi_def(
                "max_sector_share",
                "Max Sector Share",
                r"\mathrm{sector\_max} = \max_s \frac{|\{i \in \mathrm{held} : \mathrm{sec}(i)=s\}|}{|\mathrm{held}|}",
                "<= 40%",
                "> 70% (sector bet)",
                "pct",
                "diagnostics.max_sector_share",
                green_hi=0.40,
                yellow_hi=0.70,
            ),
            _kpi_def(
                "top5_stock_months_pnl_share",
                "Top-5 Stock-Months PnL Share",
                r"\mathrm{top5} = \frac{\sum_{j=1}^{5} \mathrm{PnL}_{(j)}^+}{\sum \mathrm{PnL}}",
                "<= 50%",
                "> 80% (lottery driven)",
                "pct",
                "diagnostics.top5_stock_months_pnl_share",
                green_hi=0.50,
                yellow_hi=0.80,
            ),
            _kpi_def(
                "post_publication_ic_mean",
                "Post-Pub IC Mean (2023-11+)",
                r"\overline{\mathrm{IC}}_{\mathrm{PP}} = \mathrm{mean}_{m \ge \text{2023-11}}(\rho_s)",
                ">= 0.01",
                "< 0.0",
                "ic",
                "diagnostics.post_publication_ic_mean",
                green_lo=0.01,
                yellow_lo=0.0,
            ),
        ],
    },
    "strat-garch-breakout": {
        "module_id": "strat-garch-breakout",
        "title": "GARCH(1,1) Volatility Breakout (S3)",
        "archetype": "Volatility / GARCH Breakout",
        "calendar": 365,
        "sections": [
            _sec(
                "filtration",
                "Information Filtration & Causal State Space",
                [
                    (
                        r"\mathcal{F}_t = \left\{ P_{i,\tau}^{\mathrm{first}} : \tau \le t"
                        r" \;\land\; \mathrm{knowledge\_time} \le t \right\}"
                    ),
                    (
                        r"r_{i,t} = \ln\frac{C_{i,t}^{\mathrm{first}}}{C_{i,t-1}^{\mathrm{first}}},"
                        r" \quad h_{i,t} = \mathbb{E}[r_{i,t}^2 \mid \mathcal{F}_{t-1}]"
                    ),
                ],
                "5-minute closes are resampled to closed hourly bars (`label='right', closed='right'`, "
                "truncated at latest bar). Every weekly refit (`refit_days=7`) reads the exact vintage "
                "known at `t_fit` via `PointInTimeView.panel_as_of` on a trailing `window_days=60` horizon. "
                "Signals use first-release prices; P&L is marked on latest revised prices.",
                "modules/strategies/strat-garch-breakout/src/garch_breakout/logic.py",
            ),
            _sec(
                "estimators",
                "Signal & Estimator Equations",
                [
                    (
                        r"\mathrm{arch\_model}(100\,r,\; \text{mean}=\text{Zero},\;"
                        r" \text{vol}=\text{GARCH},\; p=1, q=1,\; \text{dist}=\text{t},"
                        r"\; \text{rescale}=\text{False})"
                    ),
                    (
                        r"\omega = \frac{\hat{\omega}_{\%}}{10^4}, \quad"
                        r" h_{i,t} = \omega + \alpha\,r_{i,t-1}^2 + \beta\,h_{i,t-1},"
                        r" \quad \hat{\sigma}_{i,t} = \sqrt{h_{i,t}}"
                    ),
                    (
                        r"z_{i,t} = \frac{r_{i,t}}{\hat{\sigma}_{i,t}}, \quad"
                        r" h^{\mathrm{EWMA}}_{i,t} = 0.94\,h^{\mathrm{EWMA}}_{i,t-1} + 0.06\,r_{i,t-1}^2"
                    ),
                ],
                "Zero-mean Student-t GARCH(1,1) is fitted on percentage log returns (`returns * 100.0`, "
                "`rescale=False`), converting `omega` back to variance units via `/ 1e4`. Between refits, "
                "conditional variance filters forward strictly causally. Forecast accuracy is benchmarked "
                "against causal RiskMetrics EWMA (lambda = 0.94) via QLIKE, MSE, Mincer-Zarnowitz R^2, and "
                "Diebold-Mariano Newey-West HAC t-statistic.",
                "modules/strategies/strat-garch-breakout/src/garch_breakout/logic.py#_fit_garch",
            ),
            _sec(
                "optimization",
                "Position Sizing & Entry/Hold Rule",
                [
                    (
                        r"p_{i,t} = \begin{cases} \mathrm{sign}(z_{i,t}) & |z_{i,t}| > \theta"
                        r" \text{ (reset hold timer } H\text{)} \\ p_{i,t-1} & \text{remaining} > 0"
                        r" \\ 0 & \text{otherwise} \end{cases}"
                    ),
                    (
                        r"w_{i,t} = \frac{p_{i,t}}{N_{\mathrm{sym}}}, \quad"
                        r" \theta \in \{1.5, 2.0, 2.5, 3.0\},\; H \in \{3, 6, 12\}\text{ h}"
                    ),
                ],
                "An hourly shock exceeding `threshold` forecast sigmas opens or flips a position in the "
                "shock direction for `hold_hours` bars. Equal capital slice `1 / len(symbols)` is assigned "
                "per asset. The 12-configuration grid is evaluated from the same single GARCH forecast pass.",
                "modules/strategies/strat-garch-breakout/src/garch_breakout/logic.py#positions",
            ),
            _sec(
                "execution_costs",
                "Execution, Carry & Market Impact Model",
                [
                    (
                        r"w^{\mathrm{held}}_t = w_{t-\mathrm{lag}}, \quad \mathrm{lag} \ge 1,"
                        r" \quad \mathrm{bars/year} = 365 \times 24 = 8760"
                    ),
                    _COST_LATEX,
                    _IMPACT_LATEX,
                ],
                "Spot crypto operates 24/7 (`365` days/year, hourly bars). Decisions at hour-close t execute "
                "at t + 1. Square-root impact uses lagged 20-day volatility and ADV computed from hourly "
                "first-release closes and volumes (`bars_per_day=24`). High turnover makes break-even cost "
                "per trade the critical feasibility gate.",
                "libs/qsp_core/src/qsp_core/engine.py, costs.py",
            ),
            _sec(
                "bias_decomposition",
                "Forecast Quality & Multiple-Testing Controls",
                [
                    (
                        r"\mathrm{QLIKE}_t = \ln h_t + \frac{r_t^2}{h_t}, \quad"
                        r" d_t = \mathrm{QLIKE}^{\mathrm{GARCH}}_t - \mathrm{QLIKE}^{\mathrm{EWMA}}_t"
                    ),
                    (
                        r"\mathrm{DM} = \frac{\bar{d}}{\widehat{\mathrm{SE}}_{\mathrm{NW}}(\bar{d})},"
                        r" \quad L = \lfloor 4(T/100)^{2/9} \rfloor"
                    ),
                ],
                "All 12 threshold × hold-hour configurations are recorded in the hash-chained trial ledger "
                "for DSR accounting. A negative Diebold-Mariano t-stat indicates GARCH achieves lower QLIKE "
                "loss than causal EWMA(0.94). Vintage refits eliminate revision leakage from earlier "
                "parameter estimation windows.",
                "modules/strategies/strat-garch-breakout/src/garch_breakout/logic.py",
            ),
        ],
        "kpis": [
            _kpi_def(
                "qlike",
                "QLIKE Variance Loss",
                r"\overline{\mathrm{QLIKE}} = \frac{1}{T}\sum_t \left(\ln h_t + \frac{r_t^2}{h_t}\right)",
                "Lower is better",
                "Worse than EWMA",
                "loss",
                "diagnostics.qlike",
            ),
            _kpi_def(
                "mse",
                "Variance Forecast MSE",
                r"\mathrm{MSE} = \frac{1}{T}\sum_t (r_t^2 - h_t)^2",
                "Lower is better",
                "Spike / divergence",
                "mse",
                "diagnostics.mse",
            ),
            _kpi_def(
                "mz_r2",
                "Mincer-Zarnowitz R^2",
                r"r_t^2 = a + b\,h_t + \varepsilon_t",
                ">= 0.05",
                "< 0.01 (uninformative)",
                "ratio",
                "diagnostics.mz_r2",
                green_lo=0.05,
                yellow_lo=0.01,
            ),
            _kpi_def(
                "dm_t_vs_ewma",
                "Diebold-Mariano t vs EWMA",
                (
                    r"\mathrm{DM} = \frac{\overline{\mathrm{QLIKE}_G - \mathrm{QLIKE}_E}}"
                    r"{\widehat{\mathrm{SE}}_{\mathrm{NW}}}"
                ),
                "<= -1.96",
                "> +1.96 (worse than EWMA)",
                "t",
                "diagnostics.dm_t_vs_ewma",
                green_hi=-1.96,
                yellow_hi=0.0,
            ),
            _kpi_def(
                "convergence_rate",
                "GARCH Convergence Rate",
                r"\mathrm{conv} = \frac{\#\{\omega>0,\alpha\ge 0,\beta\ge 0,\alpha+\beta<1\}}{\#\mathrm{fits}}",
                ">= 95%",
                "< 80% (non-stationary fits)",
                "pct",
                "diagnostics.convergence_rate",
                green_lo=0.95,
                yellow_lo=0.80,
            ),
            _kpi_def(
                "mean_persistence",
                "Mean Persistence (alpha+beta)",
                r"\overline{\alpha + \beta}",
                "[0.85, 0.99]",
                ">= 1.00 (IGARCH/explosive)",
                "ratio",
                "diagnostics.mean_persistence",
                green_lo=0.85,
                green_hi=0.99,
                yellow_lo=0.70,
                yellow_hi=0.999,
            ),
            _kpi_def(
                "trades_per_day",
                "Trades per Day",
                r"\mathrm{trades/day} = \frac{\#\{\tau_t > 0\}}{T / 24}",
                "[0.5, 4.0]",
                "> 8.0 (over-trading)",
                "trades",
                "diagnostics.trades_per_day",
                green_lo=0.2,
                green_hi=4.0,
                yellow_lo=0.1,
                yellow_hi=8.0,
            ),
            _kpi_def(
                "mean_trade_gross_bps",
                "Break-Even Gross bps / Trade",
                r"\mathrm{BE} = \frac{\sum_t r^{\mathrm{gross}}_t}{\sum_t \tau_t} \times 10^4",
                ">= 15 bps",
                "< 5 bps (eaten by fees)",
                "bps",
                "diagnostics.mean_trade_gross_bps",
                green_lo=15.0,
                yellow_lo=5.0,
            ),
            _kpi_def(
                "long_pnl_share",
                "Long Gross PnL Share",
                r"\mathrm{share}_L = \frac{\mathrm{PnL}_L}{|\mathrm{PnL}_L| + |\mathrm{PnL}_S|}",
                "[-0.2, +0.9]",
                "Single-side extreme",
                "pct",
                "diagnostics.long_pnl_share",
            ),
            _kpi_def(
                "short_pnl_share",
                "Short Gross PnL Share",
                r"\mathrm{share}_S = \frac{\mathrm{PnL}_S}{|\mathrm{PnL}_L| + |\mathrm{PnL}_S|}",
                "[-0.2, +0.9]",
                "Persistent short bleed",
                "pct",
                "diagnostics.short_pnl_share",
            ),
        ],
    },
    "strat-trend-carry": {
        "module_id": "strat-trend-carry",
        "title": "Vol-Targeted Trend & Funding Carry",
        "archetype": "Vol-Targeted Trend & Funding Carry",
        "calendar": 365,
        "sections": [
            _sec(
                "filtration",
                "Information Filtration & Causal State Space",
                [
                    (
                        r"\mathcal{F}_t = \left\{ (C_{i,\tau}^{\mathrm{first}}, F_{i,\tau}^{\mathrm{first}},"
                        r" V_{i,\tau}^{\mathrm{first}}) : \tau \le t \;\land\; \mathrm{knowledge\_time} \le t \right\}"
                    ),
                    (
                        r"f_{i,d} = \sum_{s \in d} \mathrm{funding\_rate}_{i,s}"
                        r" \quad (\text{3× 8h settlements / 24h bar})"
                    ),
                ],
                "Perpetual prices, volumes, and 8-hour funding settlements are aggregated into fixed 24-hour "
                "UTC bins (`resample('24h', label='right', closed='right')`, truncated at latest observation). "
                "Signals read first-release data; P&L marks price returns on latest-vintage closes and funding "
                "cash flows causally.",
                "modules/strategies/strat-trend-carry/src/trend_carry/logic.py",
            ),
            _sec(
                "estimators",
                "Signal & Estimator Equations",
                [
                    (
                        r"\mathrm{trend}_{i,t} = \mathrm{EMA}_{\mathrm{fast}}(\ln C_{i,t})"
                        r" - \mathrm{EMA}_{\mathrm{slow}}(\ln C_{i,t})"
                    ),
                    (
                        r"\hat{\sigma}_{i,t} = \mathrm{EWMA}_{30}(r_{i,t})\sqrt{365}, \quad"
                        r" s^{\mathrm{trend}}_{i,t} = \tanh\!\left(\frac{\mathrm{trend}_{i,t}}"
                        r"{(\hat{\sigma}_{i,t}/\sqrt{365})\sqrt{L_{\mathrm{slow}}}}\right)"
                    ),
                    (
                        r"z^{\mathrm{carry}}_{i,t} = \frac{1}{2}\,\mathrm{clip}\!\left("
                        r"\frac{f_{i,t} - \bar{f}_{i,90}}{s_{f,i,90}},\,-2,\,2\right), \quad \mathrm{ddof}=1"
                    ),
                    (
                        r"\mathrm{raw}_{i,t} = (1 - \lambda_c)\,s^{\mathrm{trend}}_{i,t}"
                        r" - \lambda_c\,z^{\mathrm{carry}}_{i,t}, \quad \lambda_c = 0.35"
                    ),
                ],
                "Slow/fast log-price EMA crossovers are normalized by daily volatility times `sqrt(slow_days)` "
                "and squashed via `tanh`. Funding carry tilts *against* crowded funding "
                "(`-carry_weight * carry_z`), using a 90-day rolling z-score (`min_periods=30`) clipped to "
                "[-2, 2] and scaled by 0.5.",
                "modules/strategies/strat-trend-carry/src/trend_carry/logic.py#_raw_target",
            ),
            _sec(
                "optimization",
                "Vol-Targeting & No-Trade Band",
                [
                    (
                        r"\tilde{w}_{i,t} = \frac{1}{N_{\mathrm{sym}}}\,\mathrm{clip}\!\left("
                        r"\mathrm{raw}_{i,t}\cdot\frac{\sigma^*}{\hat{\sigma}_{i,t}},\,-L_{\max},\,L_{\max}\right),"
                        r" \quad \sigma^* = 0.40,\; L_{\max} = 2.0"
                    ),
                    (
                        r"w_{i,t} = \begin{cases} \tilde{w}_{i,t} & |\tilde{w}_{i,t} - w_{i,t-1}|"
                        r" > \frac{b}{N_{\mathrm{sym}}} \\ w_{i,t-1} & \text{otherwise} \end{cases}, \quad b = 0.10"
                    ),
                ],
                "Each perpetual targets annualized volatility `target_vol = 0.40` per asset capped at "
                "`max_leverage = 2.0` and divided equally across `len(symbols)`. A no-trade band suppresses "
                "tiny drifts below `band / len(symbols)`, saving turnover relative to the unbanded "
                "`raw_target` path.",
                "modules/strategies/strat-trend-carry/src/trend_carry/logic.py#target_weights",
            ),
            _sec(
                "execution_costs",
                "Execution, Carry & Market Impact Model",
                [
                    r"\mathrm{carry}_{i,t} = -f_{i,t} \quad (\text{longs pay positive funding, shorts receive it})",
                    (
                        r"r^{\mathrm{gross}}_t = \sum_i w^{\mathrm{held}}_{i,t}"
                        r"\left(r_{i,t} + \mathrm{carry}_{i,t}\right),"
                        r" \quad w^{\mathrm{held}}_t = w_{t-\mathrm{lag}},\; \mathrm{lag} \ge 1"
                    ),
                    _COST_LATEX,
                    _IMPACT_LATEX,
                ],
                "Perpetuals trade 365 days/year. Funding carry enters `gross_return` with sign "
                "`-funding_rate` per unit of long position. Square-root impact uses lagged 30-day daily "
                "volatility and 20-day daily ADV (`bars_per_day=1`).",
                "libs/qsp_core/src/qsp_core/costs.py#funding_carry",
            ),
            _sec(
                "bias_decomposition",
                "Grid Controls & Regime Decomposition",
                [
                    (
                        r"\mathrm{saved} = 1 - \frac{\sum_t \sum_i |\Delta w_{i,t}|}"
                        r"{\sum_t \sum_i |\Delta \tilde{w}_{i,t}|}"
                    ),
                    (
                        r"\mathrm{share}_{\mathrm{carry}} = \frac{\mathrm{PnL}_{\mathrm{carry}}}"
                        r"{|\mathrm{PnL}_{\mathrm{trend}}| + |\mathrm{PnL}_{\mathrm{carry}}|}"
                    ),
                ],
                "The 6-configuration grid (`fast_days` in {10, 20} × `slow_days` in {60, 80, 120}) shares "
                "one common warm-up (`max(slow_days) = 120` days) and is recorded in the hash-chained trial "
                "ledger. Gross PnL is decomposed into price trend vs funding carry, and daily Sharpe is split "
                "across high- vs low-crowding funding regimes.",
                "modules/strategies/strat-trend-carry/src/trend_carry/logic.py",
            ),
        ],
        "kpis": [
            _kpi_def(
                "price_trend_pnl",
                "Price Trend PnL",
                r"\mathrm{PnL}_{\mathrm{trend}} = \sum_{t,i} w_{i,t-1}\,r_{i,t}",
                "> 0",
                "< 0 (whipsaw loss)",
                "ret",
                "diagnostics.price_trend_pnl",
                green_lo=0.0,
                yellow_lo=-0.05,
            ),
            _kpi_def(
                "funding_pnl",
                "Funding Carry PnL",
                r"\mathrm{PnL}_{\mathrm{carry}} = \sum_{t,i} w_{i,t-1}(-f_{i,t})",
                "> 0",
                "< 0 (paying funding)",
                "ret",
                "diagnostics.funding_pnl",
                green_lo=0.0,
                yellow_lo=-0.02,
            ),
            _kpi_def(
                "carry_pnl_share",
                "Carry PnL Share",
                (
                    r"\mathrm{share}_c = \frac{\mathrm{PnL}_{\mathrm{carry}}}"
                    r"{|\mathrm{PnL}_{\mathrm{trend}}| + |\mathrm{PnL}_{\mathrm{carry}}|}"
                ),
                "[0.05, 0.70]",
                "< -0.20 (funding drag)",
                "pct",
                "diagnostics.carry_pnl_share",
                green_lo=0.05,
                yellow_lo=-0.10,
            ),
            _kpi_def(
                "realized_ann_vol",
                "Realized Ann. Volatility",
                r"\hat{\sigma}_{\mathrm{ann}} = \mathrm{std}(r^{\mathrm{gross}},\,\mathrm{ddof}=1)\sqrt{365}",
                "[20%, 50%]",
                "> 60% (uncontrolled risk)",
                "pct",
                "diagnostics.realized_ann_vol",
                green_lo=0.15,
                green_hi=0.50,
                yellow_lo=0.05,
                yellow_hi=0.65,
            ),
            _kpi_def(
                "vol_target_ratio",
                "Realized / Target Vol Ratio",
                r"\frac{\hat{\sigma}_{\mathrm{ann}}}{\sigma^*}",
                "[0.50, 1.20]",
                "> 1.50 (vol overshoot)",
                "ratio",
                "diagnostics.vol_target_ratio",
                green_lo=0.50,
                green_hi=1.20,
                yellow_lo=0.25,
                yellow_hi=1.50,
            ),
            _kpi_def(
                "funding_basis_capture_bps_yr",
                "Funding Capture (bps/yr)",
                r"\frac{\mathrm{PnL}_{\mathrm{carry}}}{T / 365}\times 10^4",
                ">= 50 bps/yr",
                "< 0 bps/yr",
                "bps/yr",
                "diagnostics.funding_basis_capture_bps_yr",
                green_lo=50.0,
                yellow_lo=0.0,
            ),
            _kpi_def(
                "band_turnover_saved_pct",
                "No-Trade Band Turnover Saved",
                r"1 - \frac{\sum|\Delta w|}{\sum|\Delta \tilde{w}|}",
                ">= 10%",
                "< 0% (ineffective band)",
                "pct",
                "diagnostics.band_turnover_saved_pct",
                green_lo=0.10,
                yellow_lo=0.0,
            ),
            _kpi_def(
                "avg_holding_days",
                "Average Holding Period",
                r"H = \frac{2\,\overline{\mathrm{GE}}}{\overline{\tau}}",
                "[5, 90] d",
                "< 2 d (excessive churn)",
                "days",
                "diagnostics.avg_holding_days",
                green_lo=5.0,
                green_hi=90.0,
                yellow_lo=2.0,
                yellow_hi=180.0,
            ),
            _kpi_def(
                "high_funding_sharpe",
                "High-Funding Regime Sharpe",
                r"\mathrm{SR}_{\mathrm{hi}} = \mathrm{SR}(r^{\mathrm{gross}}_t \mid |\bar{f}_t| \ge \mathrm{med})",
                ">= 0.30",
                "< -0.50",
                "ratio",
                "diagnostics.high_funding_sharpe",
                green_lo=0.30,
                yellow_lo=-0.20,
            ),
            _kpi_def(
                "low_funding_sharpe",
                "Low-Funding Regime Sharpe",
                r"\mathrm{SR}_{\mathrm{lo}} = \mathrm{SR}(r^{\mathrm{gross}}_t \mid |\bar{f}_t| < \mathrm{med})",
                ">= 0.30",
                "< -0.50",
                "ratio",
                "diagnostics.low_funding_sharpe",
                green_lo=0.30,
                yellow_lo=-0.20,
            ),
        ],
    },
    "strat-garch-intraday": {
        "module_id": "strat-garch-intraday",
        "title": "GARCH(1,1) Volatility Regime + Intraday Technicals (S3)",
        "archetype": "Volatility Regime & Intraday Mean-Reversion",
        "calendar": 365,
        "sections": [
            _sec(
                "filtration",
                "Information Filtration & Causal State Space",
                [
                    (
                        r"\mathcal{F}_t = \left\{ P_{i,\tau}^{\mathrm{first}} : \tau \le t"
                        r" \;\land\; \mathrm{knowledge\_time} \le t \right\},"
                        r" \quad d(t) = \lfloor t - 1\,\mu\mathrm{s}\rfloor_{\mathrm{1D}}"
                    ),
                    (
                        r"r^{\mathrm{daily}}_{i,d} = \ln\frac{C_{i,d}^{\mathrm{first}}}{C_{i,d-1}^{\mathrm{first}}},"
                        r" \quad RV_{i,d} = \sum_{t \in \mathcal{B}_d} r_{i,t}^2, \quad |\mathcal{B}_d| = 288"
                    ),
                ],
                "5-minute spot bars are close-labelled (`00:05`, ..., `23:55`, `00:00` UTC) and assigned to "
                "UTC session day `d(t)` using the `1 us` left shift matching the data-hub bucket convention. "
                "Closed daily bars are built via `resample('24h', label='right', closed='right').last()` truncated "
                "at `panel.index.max()`. Signals use `first_release` prices; P&L uses `latest` revised prices.",
                "modules/strategies/strat-garch-intraday/src/garch_intraday/logic.py",
            ),
            _sec(
                "estimators",
                "Signal & Estimator Equations",
                [
                    (
                        r"\mathrm{arch\_model}(100\,r^{\mathrm{daily}},\; \text{mean}=\text{zero},\;"
                        r" \text{vol}=\text{garch},\; p=1, q=1,\; \text{dist}=\text{t},"
                        r"\; \text{rescale}=\text{False})"
                    ),
                    (
                        r"\hat{\omega} = \frac{\hat{\omega}_{\%}}{10^4}, \quad"
                        r" \hat{h}_{i,d+1\mid d} = \hat{\omega} + \hat{\alpha}(r^{\mathrm{daily}}_{i,d})^2"
                        r" + \hat{\beta}\hat{h}_{i,d\mid d-1}"
                    ),
                    (
                        r"\pi_{i,d} = \frac{\hat{h}_{i,d+1\mid d} - s^2_{i,d}}{s^2_{i,d}}, \quad"
                        r" z^{\mathrm{prem}}_{i,d} = \frac{\pi_{i,d} - \bar{\pi}_{i,d}}"
                        r"{\mathrm{sd}_{W_{\pi}}(\pi_{i,d})}"
                        r" \quad (\mathrm{ddof}=1,\; W_{\pi}=90)"
                    ),
                    (
                        r"S^{\mathrm{day}}_{i,d+1} = \begin{cases}"
                        r" -1 & z^{\mathrm{prem}}_{i,d} > \theta_{\mathrm{prem}} \\"
                        r" +1 & z^{\mathrm{prem}}_{i,d} < -\theta_{\mathrm{prem}} \\ 0 & \text{otherwise} \end{cases},"
                        r" \quad \mathrm{BB}_{i,t} = \mu_{20} \pm 2.0\,\sigma_{20}\; (\mathrm{ddof}=0)"
                    ),
                ],
                "Every `refit_days=7` days, Student-t GARCH(1,1) refits on the trailing `window_days=180` daily "
                "vintage from `PointInTimeView.panel_as_of('close', t_fit)`, burning the recursion causally "
                "through `win[:-1]` so the state entering `t_fit` equals the exact filtered `h_{d|d-1}`. "
                "Non-converged fits (`convergence_flag != 0`) or non-stationary parameters (`alpha + beta >= 1`) "
                "fall back cleanly to stationary variance weights while recording `converged_ok = False`. "
                "The prediction premium contrasts one-day-ahead GARCH variance against trailing rolling sample "
                "variance (`ddof=1`). Intraday confirmation uses Wilder RSI (`n=20`) and Bollinger Bands "
                "(`n=20, k=2.0, ddof=0`) on 5-minute closes (`S_intra = +1` when `RSI < rsi_band` and "
                "`close < BB_low`; `-1` when `RSI > 100 - rsi_band` and `close > BB_high`).",
                "modules/strategies/strat-garch-intraday/src/garch_intraday/logic.py#_fit_garch",
            ),
            _sec(
                "optimization",
                "Intraday State Machine, Vol-Targeting & Session Flattening",
                [
                    (
                        r"p_{i,t} = \begin{cases} S^{\mathrm{day}}_{i,d(t)} &"
                        r" S^{\mathrm{day}}_{i,d(t)} = S^{\mathrm{intra}}_{i,t} \neq 0 \\"
                        r" p_{i,t-1} & \text{same UTC day and not session end} \\"
                        r" 0 & \text{otherwise (flat overnight)} \end{cases}"
                    ),
                    (
                        r"w^{\mathrm{raw}}_{i,t} = \frac{p_{i,t}}{N_{\mathrm{sym}}}"
                        r" \min\!\left(\frac{\sigma_{\mathrm{target}}}"
                        r"{\hat{\sigma}_{i,d(t)}\sqrt{365}},\, L_{\max}\right),"
                        r" \quad w_{i,t} = \mathrm{flatten\_at}(w^{\mathrm{raw}}_{i,t},"
                        r"\; \text{end}_{23{:}55} \lor \text{end}_{00{:}00})"
                    ),
                ],
                "Positions open only when the daily GARCH regime signal and 5-minute RSI/Bollinger confirmation "
                "agree, and are held until UTC session end. Hardened mode scales by "
                "`sigma_hat_{i,d(t)} = sqrt(h_hat_{i,d(t)|d(t)-1})` (`target_vol=0.25`, `max_leverage=1.0`) and "
                "forces target weights to zero at both `23:55` and `00:00` UTC via `flatten_at`, guaranteeing zero "
                "overnight inventory (`gross_exposure == 0` across day boundaries). The 9-configuration grid spans "
                "`prem_z in {0.75, 1.0, 1.5}` and `rsi_band in {25, 30, 35}`.",
                "modules/strategies/strat-garch-intraday/src/garch_intraday/logic.py#run",
            ),
            _sec(
                "execution_costs",
                "Execution, Carry & Market Impact Model",
                [
                    (
                        r"w^{\mathrm{held}}_t = w_{t-\mathrm{lag}}, \quad \mathrm{lag} \ge 1,"
                        r" \quad \mathrm{bars/year} = 365 \times 288 = 105\,120"
                    ),
                    _COST_LATEX,
                    _IMPACT_LATEX,
                ],
                "Spot crypto trades 24/7 (`365` calendar days/year, `288` 5-minute bars/day). Decisions at the close "
                "of bar `t` execute at `t + 1` (`lag=1`; delay test checks `lag=2`). Square-root impact uses lagged "
                "20-day volatility and dollar volume with `bars_per_day=288`. Because intraday entries and exits pay "
                "round-trip costs every active day, break-even cost per unit turnover is the primary feasibility gate.",
                "libs/qsp_core/src/qsp_core/engine.py, costs.py",
            ),
            _sec(
                "bias_decomposition",
                "Forecast Evaluation vs. Realized Variance & Waterfall",
                [
                    (
                        r"\mathrm{QLIKE}_{i,d} = \ln\hat{h}_{i,d} + \frac{RV_{i,d}}{\hat{h}_{i,d}}, \quad"
                        r" \mathrm{MSE}_{i,d} = (RV_{i,d} - \hat{h}_{i,d})^2"
                    ),
                    (
                        r"\mathrm{DM}_b = \frac{\bar{d}_b}{\widehat{\mathrm{SE}}_{\mathrm{NW}}(\bar{d}_b)},"
                        r" \quad d_{b,d} = \mathrm{QLIKE}^{\mathrm{GARCH}}_d - \mathrm{QLIKE}^{b}_d,"
                        r" \quad b \in \{\mathrm{EWMA}(0.94),\; \mathrm{Rolling}\}"
                    ),
                ],
                "Daily variance forecasts are evaluated strictly out-of-sample against 5-minute Realized Variance "
                "`RV_{i,d}`. Negative Diebold-Mariano HAC t-statistics indicate lower QLIKE loss than causal "
                "EWMA(0.94) or causal rolling variance baselines. The 5-step Tutorial -> Hardened waterfall isolates "
                "the effect of causal GARCH refits, causal z-scoring, session-end flattening, and volatility "
                "targeting. All 9 grid configurations are logged in the hash-chained trial ledger for DSR.",
                "modules/strategies/strat-garch-intraday/src/garch_intraday/logic.py#_vol_forecast_diagnostics",
            ),
        ],
        "kpis": [
            _kpi_def(
                "qlike",
                "QLIKE Variance Loss (vs RV)",
                r"\overline{\mathrm{QLIKE}} = \frac{1}{D}\sum_d \left(\ln\hat{h}_d + \frac{RV_d}{\hat{h}_d}\right)",
                "Lower is better",
                "Worse than EWMA/Rolling",
                "loss",
                "diagnostics.qlike",
            ),
            _kpi_def(
                "mse",
                "Variance Forecast MSE (vs RV)",
                r"\mathrm{MSE} = \frac{1}{D}\sum_d (RV_d - \hat{h}_d)^2",
                "Lower is better",
                "Spike / divergence",
                "mse",
                "diagnostics.mse",
            ),
            _kpi_def(
                "mz_r2",
                "Mincer-Zarnowitz R^2 (vs RV)",
                r"RV_d = a + b\,\hat{h}_d + \varepsilon_d",
                ">= 0.10",
                "< 0.02 (uninformative)",
                "ratio",
                "diagnostics.mz_r2",
                green_lo=0.10,
                yellow_lo=0.02,
            ),
            _kpi_def(
                "dm_t_vs_ewma",
                "DM t-stat vs EWMA(0.94)",
                r"\mathrm{DM} = \bar{d}/\widehat{\mathrm{SE}}_{\mathrm{NW}}(\bar{d})",
                "<= -1.96",
                "> 1.96 (EWMA beats GARCH)",
                "tstat",
                "diagnostics.dm_t_vs_ewma",
                green_hi=-1.96,
                yellow_hi=1.96,
            ),
            _kpi_def(
                "dm_t_vs_rolling",
                "DM t-stat vs Rolling Var",
                r"\mathrm{DM}_{\mathrm{roll}} = \bar{d}_{\mathrm{roll}}/\widehat{\mathrm{SE}}_{\mathrm{NW}}",
                "<= -1.96",
                "> 1.96 (Rolling beats GARCH)",
                "tstat",
                "diagnostics.dm_t_vs_rolling",
                green_hi=-1.96,
                yellow_hi=1.96,
            ),
            _kpi_def(
                "convergence_rate",
                "GARCH Convergence Rate",
                r"\frac{1}{M}\sum_{m=1}^{M} \mathbf{1}[\mathrm{flag}_m=0 \land \hat{\alpha}_m+\hat{\beta}_m<1]",
                ">= 95%",
                "< 85%",
                "pct",
                "diagnostics.convergence_rate",
                green_lo=0.95,
                yellow_lo=0.85,
            ),
            _kpi_def(
                "trades_per_day",
                "Trades per Day",
                r"N_{\mathrm{trades}} / D",
                "[0.1, 4.0] / d",
                "> 10 / d (churn)",
                "ratio",
                "diagnostics.trades_per_day",
                green_lo=0.1,
                green_hi=4.0,
                yellow_lo=0.02,
                yellow_hi=10.0,
            ),
            _kpi_def(
                "mean_trade_gross_bps",
                "Mean Gross Return / Round-Trip",
                r"\frac{\sum r^{\mathrm{gross}}_t}{\sum \tau_t / 2} \times 10^4",
                ">= 20 bps",
                "< 10 bps (below fees)",
                "bps",
                "diagnostics.mean_trade_gross_bps",
                green_lo=20.0,
                yellow_lo=10.0,
            ),
            _kpi_def(
                "breakeven_cost_bps",
                "Break-even Cost / Turnover",
                r"c^* = \frac{\sum r^{\mathrm{gross}}_t}{\sum \tau_t} \times 10^4",
                ">= 20 bps",
                "< 10 bps",
                "bps",
                "kpis.implementability.breakeven_cost_bps",
                fallback_paths=("diagnostics.breakeven_cost_bps",),
                green_lo=20.0,
                yellow_lo=10.0,
            ),
            _kpi_def(
                "long_pnl_share",
                "Long Gross PnL Share",
                r"\frac{\mathrm{PnL}_+}{|\mathrm{PnL}_+| + |\mathrm{PnL}_-|}",
                "[0.20, 0.80]",
                "Single-sided",
                "pct",
                "diagnostics.long_pnl_share",
            ),
            _kpi_def(
                "short_pnl_share",
                "Short Gross PnL Share",
                r"\frac{\mathrm{PnL}_-}{|\mathrm{PnL}_+| + |\mathrm{PnL}_-|}",
                "[0.20, 0.80]",
                "Single-sided",
                "pct",
                "diagnostics.short_pnl_share",
            ),
            _kpi_def(
                "post_publication_sharpe",
                "Post-Pub Sharpe (2023-11+)",
                r"\mathrm{SR}_{\mathrm{PP}} = \mathrm{SR}(r^{\mathrm{net}}_t - r_{f,t} \mid t \ge \text{2023-11})",
                ">= 0.30",
                "< 0.0",
                "ratio",
                "post_publication.sharpe",
                green_lo=0.30,
                yellow_lo=0.0,
            ),
        ],
    },
    "allocator": {
        "module_id": "allocator",
        "title": "Multi-Strategy Risk-Parity & HRP Allocator (S4)",
        "archetype": "Meta-Portfolio Risk Budgeting (Inv-Vol / ERC / HRP)",
        "calendar": 365,
        "sections": [
            _sec(
                "filtration",
                "Information Filtration & Constituent Alignment",
                [
                    (
                        r"\mathcal{F}_t = \left\{ (r^{\mathrm{gross}}_{k,\tau}, \tau_{k,\tau}, u_{k,\tau},"
                        r" r_{f,\tau}) : \tau \le t \;\land\; \mathrm{knowledge\_time} \le t \right\}"
                    ),
                    (
                        r"r^{\mathrm{net,base}}_{k,t} = r^{\mathrm{gross}}_{k,t}"
                        r" - \frac{c_0}{10^4}\,\tau_{k,t} - r_{f,t}, \quad c_0 = 10\,\mathrm{bps}"
                    ),
                ],
                "Daily-bucketed strategy returns are pulled strictly causally from "
                "`GET /v1/datasets/strategy.returns?as_of=...` (only `kind == 'strategy'`, never self) and "
                "combined with `macro.us.rates` (`DTB3` / `TBILL13W` divided by `365`). "
                "The `union_ffill` calendar policy fills non-trading equity days with zero return/turnover, "
                "harmonizing 252-day equity and 365-day crypto streams onto a single 365-day UTC index.",
                "modules/meta/allocator/src/allocator_mod/logic.py",
            ),
            _sec(
                "estimators",
                "Shrunk Covariance & Trailing Viability Gate",
                [
                    (
                        r"\widehat{\Sigma}_t = (1 - \delta_t)\,S_t + \delta_t\,\mu_t I_K,"
                        r" \quad S_t = \frac{1}{L} \tilde{X}_t^\top \tilde{X}_t,"
                        r" \quad \tilde{X}_t = X_t - \mathbf{1}\bar{x}_t^\top"
                    ),
                    (
                        r"\widehat{\mathrm{SR}}_{k,t} = \frac{\overline{r^{\mathrm{net,base}}_{k,t-L+1:t}}}"
                        r"{\mathrm{sd}(r^{\mathrm{net,base}}_{k,t-L+1:t},\,\mathrm{ddof}=1)}\sqrt{365},"
                        r" \quad \widehat{\mathrm{TO}}_{k,t} = 365\,\overline{\tau_{k,t-L+1:t}},"
                        r" \quad \mathcal{A}_t = \{ k : \widehat{\mathrm{SR}}_{k,t} > \theta_{\mathrm{SR}}"
                        r" \;\land\; \widehat{\mathrm{TO}}_{k,t} \le \tau_{\max} \}"
                    ),
                ],
                "At each daily rebalance after `min_obs=60` observations in the trailing `cov_days=126` window, "
                "Ledoit-Wolf (2004) shrinkage blends the demeaned sample covariance `S_t` toward a scaled identity "
                "target `mu_t * I_K` with analytical intensity `delta_t in [0, 1]`. Signals read causal "
                "`first_release` inputs masked to `knowledge_time <= decision_ts`; realized P&L marks `latest` "
                "returns. When `viability_gate=True`, only constituents whose trailing net excess Sharpe exceeds "
                "`min_trailing_sharpe` (`0.0`) AND whose trailing annualized turnover stays at or below "
                "`max_constituent_turnover_ann` (`120.0x/yr`) enter `A_t`; if fewer than 2 pass, the allocator "
                "stays flat (`W_t = 0`).",
                "libs/qsp_core/src/qsp_core/portfolio.py#ledoit_wolf",
            ),
            _sec(
                "optimization",
                "Inverse-Vol, ERC (Spinu 2013) & HRP (López de Prado 2016)",
                [
                    (
                        r"\text{Inv-Vol:}\quad w_k \propto \frac{1}{\hat{\sigma}_k}, \qquad"
                        r" \text{ERC:}\quad \min_{x > 0}\;\frac{1}{2} x^\top \widehat{\Sigma}_t x"
                        r" - \sum_{k \in \mathcal{A}_t} \frac{1}{|\mathcal{A}_t|} \ln x_k,"
                        r" \quad w = \frac{x}{\mathbf{1}^\top x}"
                    ),
                    (
                        r"\text{RC}_k = \frac{w_k (\widehat{\Sigma}_t w)_k}{w^\top \widehat{\Sigma}_t w},"
                        r" \quad d_{ij} = \sqrt{\frac{1}{2}(1 - \rho_{ij})},"
                        r" \quad \alpha = 1 - \frac{v_L}{v_L + v_R}"
                    ),
                ],
                "Three risk-based allocators are evaluated across the 6-configuration grid (`method in "
                "{inv_vol, erc, hrp}` × `cov_days in {63, 126}`): Inverse-Volatility, Equal Risk Contribution "
                "(solved via Spinu's convex log-barrier with L-BFGS-B and bounded SLSQP fallback when "
                "`max_weight=0.65` binds), and Hierarchical Risk Parity (single-linkage clustering on correlation "
                "distance, quasi-diagonalization, recursive inverse-variance bisection). Non-negative weights are "
                "projected onto `{w >= 0, sum(w) = 1, w_k <= max_weight}` via water-filling `clip_simplex`.",
                "libs/qsp_core/src/qsp_core/portfolio.py#equal_risk_contribution",
            ),
            _sec(
                "execution_costs",
                "Look-Through Execution & Cost Accounting",
                [
                    (
                        r"W^{\mathrm{held}}_{k,t} = W_{k,t-\mathrm{lag}}, \quad \mathrm{lag} \ge 1, \qquad"
                        r" r^{\mathrm{gross}}_t = \sum_{k} W^{\mathrm{held}}_{k,t}\,r^{\mathrm{gross}}_{k,t}"
                    ),
                    (
                        r"\tau_t = \sum_k W^{\mathrm{held}}_{k,t}\,\tau_{k,t}"
                        r" + \sum_k \left|W^{\mathrm{held}}_{k,t} - W^{\mathrm{held}}_{k,t-1}\right|, \qquad"
                        r"\mathrm{impact\_unit}_t = \sum_k \left|W^{\mathrm{held}}_{k,t}\right|^{3/2} u_{k,t}"
                    ),
                    _COST_LATEX,
                ],
                "Target meta-weights computed at the close of day `t` take effect on day `t + 1` (`lag=1`). "
                "Look-through turnover sums constituent internal turnover weighted by held allocation plus "
                "allocator rebalancing turnover `sum |dW_held|`. Square-root market impact scales constituent "
                "`impact_unit` by `|W_held|^{3/2}` so the compare-engine prices any AUM without re-running.",
                "modules/meta/allocator/src/allocator_mod/logic.py#run",
            ),
            _sec(
                "bias_decomposition",
                "Apples-to-Apples Benchmarks & 5-Step Waterfall",
                [
                    (
                        r"\Delta\mathrm{SR}_{1/N} = \mathrm{SR}^{\mathrm{net}}_{\mathrm{alloc}}"
                        r" - \mathrm{SR}^{\mathrm{net}}_{1/N}, \qquad"
                        r"\Delta\mathrm{SR}_{\mathrm{best}} = \mathrm{SR}^{\mathrm{net}}_{\mathrm{alloc}}"
                        r" - \max_k \mathrm{SR}^{\mathrm{net}}_{k}"
                    ),
                    (
                        r"\mathrm{DR}(w) = \frac{w^\top \hat{\sigma}}{\sqrt{w^\top \widehat{\Sigma} w}}, \qquad"
                        r"\sigma_{\mathrm{RC}} = \mathrm{sd}(\mathrm{RC}_k,\,\mathrm{ddof}=0)"
                    ),
                ],
                "Equal-weight `1/N` and best-constituent Sharpe deltas are computed strictly on the identical "
                "common window net of `base_cost_bps=10` and in excess of the causal risk-free rate. "
                "The 5-step Tutorial → Hardened waterfall isolates (1) static hindsight equal-weight, "
                "(2) causal unshrunk inv-vol, (3) Ledoit-Wolf shrinkage, (4) ERC risk budgeting with cap, "
                "and (5) full hardened viability-gated ERC. All 6 grid configs are hashed into the trial ledger.",
                "modules/meta/allocator/src/allocator_mod/logic.py#_waterfall",
            ),
        ],
        "kpis": [
            _kpi_def(
                "n_constituents",
                "Active Constituents",
                r"K = |\mathcal{S}|",
                ">= 3 strategies",
                "< 2 (allocator flat)",
                "count",
                "diagnostics.n_constituents",
                green_lo=3.0,
                yellow_lo=2.0,
            ),
            _kpi_def(
                "effective_n",
                "Effective N of Strategy Weights",
                r"N_{\mathrm{eff}} = \frac{(\sum_k |w_k|)^2}{\sum_k w_k^2}",
                ">= 2.5",
                "< 1.5 (concentrated)",
                "count",
                "diagnostics.effective_n",
                green_lo=2.5,
                yellow_lo=1.5,
            ),
            _kpi_def(
                "avg_pairwise_corr",
                "Avg. Pairwise Strategy Corr",
                r"\bar{\rho} = \frac{2}{K(K-1)}\sum_{i<j} \rho_{ij}",
                "<= 0.30",
                "> 0.60 (redundant)",
                "ratio",
                "diagnostics.avg_pairwise_corr",
                green_hi=0.30,
                yellow_hi=0.60,
            ),
            _kpi_def(
                "diversification_ratio",
                "Diversification Ratio",
                r"\mathrm{DR} = \frac{w^\top \hat{\sigma}}{\sqrt{w^\top \widehat{\Sigma} w}}",
                ">= 1.30",
                "< 1.05 (no benefit)",
                "ratio",
                "diagnostics.diversification_ratio",
                green_lo=1.30,
                yellow_lo=1.05,
            ),
            _kpi_def(
                "rc_dispersion",
                "Risk-Contribution Dispersion",
                r"\sigma_{\mathrm{RC}} = \mathrm{sd}(\mathrm{RC}_k,\,\mathrm{ddof}=0)",
                "<= 0.05",
                "> 0.15 (unbalanced)",
                "ratio",
                "diagnostics.rc_dispersion",
                green_hi=0.05,
                yellow_hi=0.15,
            ),
            _kpi_def(
                "allocator_turnover_ann",
                "Annualized Allocator Turnover",
                r"\tau^{\mathrm{alloc}}_{\mathrm{ann}} = 365\,\overline{\sum_k |\Delta W^{\mathrm{held}}_{k,t}|}",
                "<= 6.0x / yr",
                "> 15.0x / yr (churn)",
                "ratio",
                "diagnostics.allocator_turnover_ann",
                green_hi=6.0,
                yellow_hi=15.0,
            ),
            _kpi_def(
                "viability_gate_active_share",
                "Viability Gate Active Share",
                r"\frac{1}{T}\sum_t \mathbf{1}[|\mathcal{A}_t| \ge 2]",
                "[0.30, 1.00]",
                "< 0.10 (always cash)",
                "pct",
                "diagnostics.viability_gate_active_share",
                green_lo=0.30,
                yellow_lo=0.10,
            ),
            _kpi_def(
                "optimizer_fallback_rate",
                "Optimizer Fallback Rate",
                r"\frac{N_{\mathrm{fallback}}}{N_{\mathrm{rebal}}}",
                "<= 2%",
                "> 10% (solver instability)",
                "pct",
                "diagnostics.optimizer_fallback_rate",
                green_hi=0.02,
                yellow_hi=0.10,
            ),
            _kpi_def(
                "sharpe_delta_vs_1n",
                "Delta Sharpe vs. 1/N",
                r"\mathrm{SR}^{\mathrm{net}}_{\mathrm{alloc}} - \mathrm{SR}^{\mathrm{net}}_{1/N}",
                ">= 0.10",
                "< -0.10",
                "ratio",
                "diagnostics.sharpe_delta_vs_1n",
                green_lo=0.10,
                yellow_lo=-0.10,
            ),
            _kpi_def(
                "sharpe_delta_vs_best",
                "Delta Sharpe vs. Best Constituent",
                r"\mathrm{SR}^{\mathrm{net}}_{\mathrm{alloc}} - \max_k \mathrm{SR}^{\mathrm{net}}_k",
                ">= -0.25",
                "< -0.75",
                "ratio",
                "diagnostics.sharpe_delta_vs_best",
                green_lo=-0.25,
                yellow_lo=-0.75,
            ),
            _kpi_def(
                "post_publication_sharpe",
                "Post-Pub Sharpe (2023-11+)",
                r"\mathrm{SR}_{\mathrm{PP}} = \mathrm{SR}(r^{\mathrm{net}}_t - r_{f,t} \mid t \ge \text{2023-11})",
                ">= 0.30",
                "< 0.0",
                "ratio",
                "post_publication.sharpe",
                green_lo=0.30,
                yellow_lo=0.0,
            ),
        ],
    },
    "portfolio-optimizer": {
        "module_id": "portfolio-optimizer",
        "title": "Security Portfolio Optimizer (5 Methods, M8)",
        "archetype": "Security Portfolio Optimization",
        "calendar": 252,
        "sections": [
            _sec(
                "filtration",
                "EUR-Normalized Causal Filtration",
                [
                    (
                        r"P^{\mathrm{EUR}}_{i,t} = \begin{cases}"
                        r" P_{i,t} & \text{if } c_i = \mathrm{EUR}, \\"
                        r" P_{i,t} / \mathrm{FX}_{c_i/\mathrm{EUR},t}^{\mathrm{first}} & \text{otherwise}"
                        r" \end{cases}"
                    ),
                    (
                        r"r_{i,t} = \frac{P^{\mathrm{EUR}}_{i,t}}{P^{\mathrm{EUR}}_{i,t-1}} - 1,"
                        r" \quad r_{f,t} = \frac{\text{€STR}_{t}^{\mathrm{first}}}{252}"
                    ),
                ],
                "All global equity, ETF, and crypto prices are converted into EUR using the latest ECB "
                "reference rate (`fx.eur.reference`, units per 1 EUR) known at `knowledge_time <= t`. "
                "The euro risk-free rate (€STR) carries a 1-day publication lag (`macro.eu.rates`). "
                "Covariance matrices are estimated causally over trailing windows using Ledoit-Wolf shrinkage.",
                "libs/qsp_core/src/qsp_core/portfolio.py",
            ),
            _sec(
                "estimators",
                "Shrinkage Covariance & Black-Litterman Prior",
                [
                    (
                        r"\hat{\Sigma}_{\mathrm{LW}} = (1 - \delta)\,\hat{S} + \delta\,\bar{v}\,I_N,"
                        r" \quad \tilde{\mu} = (1-\alpha)\,\hat{\mu} + \alpha\,\bar{\mu}\,\mathbf{1}"
                    ),
                    (
                        r"\Pi = \lambda\,\hat{\Sigma}\,w_{\mathrm{mkt}},"
                        r" \quad \mu_{\mathrm{BL}} = \left[(\tau\hat{\Sigma})^{-1} + P^\top \Omega^{-1} P\right]^{-1}"
                        r" \left[(\tau\hat{\Sigma})^{-1}\Pi + P^\top \Omega^{-1} Q\right]"
                    ),
                ],
                "Rolling sample covariance matrices suffer estimation error; Ledoit-Wolf (2004) shrinks "
                "toward a scaled identity matrix (parity <= 1e-10 vs scikit-learn). Expected returns for "
                "Markowitz and Max-Sharpe are linearly shrunk toward their cross-sectional mean. "
                "Black-Litterman derives equilibrium excess returns `Pi` from the broadest world ETF's "
                "constituent weights (`etf.holdings`) and combines them with optional investor views `(P, Q, Omega)`.",
                "libs/qsp_core/src/qsp_core/portfolio.py",
            ),
            _sec(
                "optimization",
                "Five Allocation Objectives",
                [
                    (
                        r"w^{\mathrm{MV}} = \arg\max_w \;\tilde{\mu}^\top w - \frac{\lambda}{2}\,w^\top \hat{\Sigma} w,"
                        r" \quad w^{\mathrm{MinV}} = \arg\min_w \;w^\top \hat{\Sigma} w"
                    ),
                    (
                        r"w^{\mathrm{MSR}} = \arg\max_w \;"
                        r"\frac{\tilde{\mu}^\top w - r_f}{\sqrt{w^\top \hat{\Sigma} w}},"
                        r" \quad w^{\mathrm{ERC}}: \min_{x>0}\;\frac{1}{2}x^\top \hat{\Sigma} x"
                        r" - \frac{1}{N}\sum_{i=1}^N \ln x_i"
                    ),
                ],
                "All five methods (`markowitz`, `min_variance`, `max_sharpe`, `erc`, `black_litterman`) "
                "are solved long-only with per-asset and asset-class caps alongside `hold_current` and `1/N` "
                "baselines (DeMiguel, Garlappi & Uppal 2009). Without views and unconstrained, Black-Litterman "
                "recovers `w_mkt` exactly.",
                "modules/meta/portfolio-optimizer/src/portfolio_optimizer/logic.py",
            ),
            _sec(
                "execution_costs",
                "Status Constraints & Two-Stage Discrete EUR Filter",
                [
                    (
                        r"\Delta_i = 0 \;\; (\text{non\_tradable}), \quad \Delta_i \ge 0 \;\; (\text{core\_hold}),"
                        r" \quad |\Delta_i| \in \{0\} \cup [\Delta_{\min}, \infty)"
                    ),
                    (
                        r"\sum_{i=1}^N V^{\mathrm{target}}_i + N_{\mathrm{trades}}\cdot f + C_{\mathrm{res}}"
                        r" = \sum_{i=1}^N V^{\mathrm{cur}}_i + C_{\mathrm{in}}"
                    ),
                ],
                "Stage 1 solves the continuous problem over investable positions (`non_tradable` locked at "
                "zero delta; `core_hold` never sold). Stage 2 iteratively suppresses the smallest trade with "
                "`0 < |Delta_i| < 50 EUR`, deducts `fixed_fee_eur = 1.00 EUR` per remaining active trade, "
                "and re-solves until the active trade set converges — preventing dust churn on positions under 20 EUR.",
                "libs/qsp_core/src/qsp_core/portfolio.py",
            ),
            _sec(
                "bias_decomposition",
                "Overlap, Realized Gains & Hindsight Caveat",
                [
                    (
                        r"\mathrm{Overlap}(A,B) = \sum_k \min(w_{A,k}, w_{B,k}),"
                        r" \quad G^{\mathrm{real}}_i = \max(-\Delta_i, 0)\cdot\frac{r_i}{1+r_i}"
                    ),
                    (
                        r"\mathrm{DR}(w) = \frac{w^\top \sigma}{\sqrt{w^\top \hat{\Sigma} w}},"
                        r" \quad N_{\mathrm{eff}}(w) = \frac{1}{\sum_i w_i^2}"
                    ),
                ],
                "ETF overlap is measured strictly from point-in-time constituent weights. Realized capital gains "
                "on proposed sells are display-only estimates (no tax advice). Because backtest universes reflect "
                "today's curated holdings, walk-forward backtests carry the explicit `hindsight_universe = true` "
                "flag: risk structure and fee drag are informative, historical returns are not proof of alpha.",
                "modules/meta/portfolio-optimizer/src/portfolio_optimizer/logic.py",
            ),
        ],
        "kpis": [
            _kpi_def(
                "sharpe",
                "Net Sharpe Ratio (252d)",
                r"\mathrm{SR} = \sqrt{252}\,\frac{\overline{r^{\mathrm{net}} - r_f}}{s}",
                ">= 0.60",
                "< 0.0 (underperforms cash)",
                "ratio",
                "kpis.performance.sharpe",
                green_lo=0.60,
                yellow_lo=0.0,
            ),
            _kpi_def(
                "dsr",
                "Deflated Sharpe Ratio",
                (
                    r"\mathrm{DSR} = \Phi\!\left("
                    r"\frac{(\widehat{\mathrm{SR}} - \mathrm{SR}^*)\sqrt{T-1}}"
                    r"{\sqrt{1 - \hat{\gamma}_3 \widehat{\mathrm{SR}}"
                    r" + \frac{\hat{\gamma}_4 - 1}{4}\widehat{\mathrm{SR}}^2}}\right)"
                ),
                ">= 0.95",
                "< 0.50 (selection bias)",
                "prob",
                "kpis.robustness.dsr",
                green_lo=0.95,
                yellow_lo=0.50,
            ),
            _kpi_def(
                "cagr",
                "Annualized Return (CAGR)",
                r"\mathrm{CAGR} = \left(\prod_{t=1}^T (1 + r^{\mathrm{net}}_t)\right)^{252/T} - 1",
                ">= 5%",
                "< 0%",
                "pct",
                "kpis.performance.cagr",
                green_lo=0.05,
                yellow_lo=0.0,
            ),
            _kpi_def(
                "max_drawdown",
                "Maximum Drawdown",
                r"\mathrm{MDD} = \min_t \left(\frac{E_t}{\max_{\tau \le t} E_\tau} - 1\right)",
                ">= -25%",
                "< -40%",
                "pct",
                "kpis.performance.max_drawdown",
                green_lo=-0.25,
                yellow_lo=-0.40,
            ),
            _kpi_def(
                "diversification_ratio",
                "Diversification Ratio",
                r"\mathrm{DR} = \frac{w^\top \sigma}{\sqrt{w^\top \Sigma w}}",
                ">= 1.30",
                "< 1.10 (concentrated)",
                "ratio",
                "diagnostics.diversification_ratio",
                green_lo=1.30,
                yellow_lo=1.10,
            ),
            _kpi_def(
                "effective_n",
                "Effective N (1/HHI)",
                r"N_{\mathrm{eff}} = \frac{1}{\sum_i w_i^2}",
                ">= 6.0",
                "< 3.0 (top-heavy)",
                "ratio",
                "diagnostics.effective_n",
                green_lo=6.0,
                yellow_lo=3.0,
            ),
            _kpi_def(
                "rc_dispersion",
                "Risk Contribution Dispersion",
                r"\sigma_{\mathrm{RC}} = \mathrm{std}\!\left(\frac{w_i(\Sigma w)_i}{w^\top \Sigma w}\right)",
                "<= 0.06",
                "> 0.15 (skewed risk)",
                "ratio",
                "diagnostics.rc_dispersion",
                green_hi=0.06,
                yellow_hi=0.15,
            ),
            _kpi_def(
                "etf_overlap_pct",
                "Core ETF Overlap",
                r"\mathrm{Overlap} = \sum_k \min(w_{A,k}, w_{B,k})",
                "<= 30%",
                "> 60% (redundant ETFs)",
                "pct",
                "diagnostics.etf_overlap_pct",
                green_hi=0.30,
                yellow_hi=0.60,
            ),
            _kpi_def(
                "max_sector_weight",
                "Max Look-Through Sector Weight",
                r"\max_s w_s^{\mathrm{LT}}",
                "<= 25%",
                "> 40% (sector cluster)",
                "pct",
                "diagnostics.max_sector_weight",
                green_hi=0.25,
                yellow_hi=0.40,
            ),
            _kpi_def(
                "trades_suppressed",
                "Dust Trades Suppressed (<50 EUR)",
                r"N_{\mathrm{sup}} = \sum_{k} \mathbf{1}[0 < |\Delta_i| < 50\,\text{€}]",
                ">= 0",
                "high churn if filter off",
                "count",
                "diagnostics.trades_suppressed",
            ),
            _kpi_def(
                "delta_sharpe_vs_ew",
                "Delta Sharpe vs. 1/N",
                r"\mathrm{SR}^{\mathrm{net}}_{\mathrm{opt}} - \mathrm{SR}^{\mathrm{net}}_{1/N}",
                ">= 0.05",
                "< -0.15 (loses to 1/N)",
                "ratio",
                "diagnostics.delta_sharpe_vs_ew",
                green_lo=0.05,
                yellow_lo=-0.15,
            ),
        ],
    },
    "strat-dsp-kalman": {
        "module_id": "strat-dsp-kalman",
        "title": "Causal Kalman Trend, Spectral Entropy & Graph-Laplacian (M8.6)",
        "archetype": "Causal State-Space DSP, Spectral Entropy & Graph-Laplacian Trend",
        "calendar": 252,
        "sections": [
            _sec(
                "filtration",
                "Information Filtration & Causal State Space",
                [
                    (
                        r"\mathcal{F}_t = \left\{ P_{i,\tau}^{\mathrm{first}} : \tau \le t"
                        r" \;\land\; \mathrm{knowledge\_time} \le t \right\},"
                        r" \quad y_{i,t} = \ln P_{i,t}^{\mathrm{first}}"
                    ),
                    (
                        r"x_{i,t} = \begin{bmatrix}\ell_{i,t} \\ v_{i,t}\end{bmatrix}"
                        r" = F x_{i,t-1} + \eta_{i,t},\quad"
                        r" F = \begin{bmatrix}1 & 1 \\ 0 & 1\end{bmatrix},\quad"
                        r" Q = q\begin{bmatrix}\tfrac{1}{3} & \tfrac{1}{2} \\ \tfrac{1}{2} & 1\end{bmatrix}"
                    ),
                ],
                "Only `first_release` log-prices with `knowledge_time <= t` enter the causal 2-state "
                "local-linear-trend Kalman filter. The top-`24` liquid point-in-time index members are "
                "refreshed monthly using trailing 252-day dollar volume known at the prior month-end. "
                "Two-sided zero-phase filtering (`sosfiltfilt`) is forbidden in signal generation.",
                "modules/strategies/strat-dsp-kalman/src/dsp_kalman/logic.py",
            ),
            _sec(
                "estimators",
                "Kalman Velocity, Spectral Entropy, CUSUM & Graph-Laplacian",
                [
                    (
                        r"P_{t\mid t} = (I - K_t H) P_{t\mid t-1} (I - K_t H)^\top + K_t R K_t^\top,"
                        r" \quad s^{\mathrm{kal}}_{i,t} = \tanh\!\left(\frac{\hat{v}_{i,t\mid t}}"
                        r"{2\sqrt{P^{(1,1)}_{i,t\mid t}}}\right)"
                    ),
                    (
                        r"D_{ij} = \sqrt{2(1 - C_{ij})},\quad A_{ij} = e^{-D_{ij}}\,\mathbf{1}_{(i,j)\in\mathrm{MST}},"
                        r" \quad L_{\mathrm{rw}} = I - \Delta^{-1}A,\quad"
                        r" \tilde{s}_t = (I - \gamma_L L_{\mathrm{rw},t})\,s^{\mathrm{kal}}_t"
                    ),
                    (
                        r"H_{\mathrm{spec},t} = -\frac{1}{\ln K}\sum_{k=1}^{K} p_{k,t}\ln p_{k,t},"
                        r" \quad g^{\mathrm{ent}}_t = \mathrm{clip}\!\left("
                        r"1 - 0.5\frac{\max(0, H_{\mathrm{spec},t}-0.70)}{0.30}, 0.50, 1.0\right)"
                    ),
                    (r"S^+_t = \max(0, S^+_{t-1} + z_t - k),\quad S^-_t = \max(0, S^-_{t-1} - z_t - k)"),
                    (
                        r"z_t = \mathrm{clip}\!\left(\frac{r_{m,t} - \hat{\mu}_{t-1}}"
                        r"{\max(\hat{\sigma}_{t-1}, 10^{-8})},\; -8,\; 8\right)\; (\mathrm{ddof}=1)"
                    ),
                ],
                "Every 21 sessions, the Mantegna Minimum Spanning Tree (`MST`) and random-walk "
                "Laplacian `L_rw` are estimated on the trailing `cov_days=126` daily returns. "
                "Positive `laplacian_weight` (`gamma_L`) attenuates idiosyncratic residual spikes "
                "against MST neighbors. Rolling Welch spectral entropy (`window=64, nperseg=32`) "
                "dampens gross risk in noise-dominated regimes, while lagged tabular CUSUM (`k=0.5, h=4.0`) "
                "halves risk for `5` sessions following a downward structural break (`S_t^- > h = 4.0`, "
                "resetting accumulators `S_t^+, S_t^-` to `0` on any alarm).",
                "libs/qsp_core/src/qsp_core/dsp.py",
            ),
            _sec(
                "optimization",
                "Marchenko-Pastur RMT Covariance & Risk-Targeted Allocation",
                [
                    (
                        r"\lambda_+ = \left(1 + \sqrt{\frac{N}{T}}\right)^2,\quad"
                        r" \tilde{\lambda}_k = \begin{cases}\bar{\lambda}_{\mathcal{B}} & \lambda_k \le \lambda_+ \\"
                        r" \lambda_k & \lambda_k > \lambda_+\end{cases}"
                    ),
                    (
                        r"u_{i,t} = \frac{\max(0, \tilde{s}_{i,t})}"
                        r"{\sqrt{\max(\widehat{\Sigma}^{\mathrm{RMT}}_{ii,t}, 10^{-10})}},"
                        r" \quad \bar{w}_{i,t} = \mathrm{clip\_simplex}(u_t / \|u_t\|_1,\; w_{\max}=0.12)"
                    ),
                    (
                        r"w^{\mathrm{target}}_t = g^{\mathrm{ent}}_t\,g^{\mathrm{cusum}}_t"
                        r" \min\!\left(1.0,\;\frac{\sigma^*}"
                        r"{\sqrt{252\,\bar{w}_t^\top \widehat{\Sigma}^{\mathrm{RMT}}_t \bar{w}_t}}\right)\bar{w}_t"
                    ),
                    (
                        r"w_{i,t} = \begin{cases} w^{\mathrm{target}}_{i,t} &"
                        r" |w^{\mathrm{target}}_{i,t} - w_{i,t-1}| > \delta_{i,t}"
                        r" \;\lor\; (w^{\mathrm{target}}_{i,t} = 0 \land w_{i,t-1} > 0) \\"
                        r" w_{i,t-1} & \text{otherwise} \end{cases},"
                        r" \quad \delta_{i,t} = \begin{cases} 1.4\,\delta_{\mathrm{db}} & \text{partial trim}"
                        r" \\ \delta_{\mathrm{db}} & \text{otherwise} \end{cases},"
                        r" \quad \delta_{\mathrm{db}} = 0.015"
                    ),
                ],
                "Noise eigenvalues of the trailing `126`-day correlation matrix below the Marchenko-Pastur "
                "edge `lambda_+` are collapsed to their trace-preserving constant mean before covariance "
                "rescaling and SPD flooring (`min_eig > 0`). Default `laplacian_weight=0.0` (M10 pre-cutoff "
                "ablation champion; Stage 5 of `filter_waterfall` retains `use_laplacian=True`). Target weights "
                "apply an asymmetric tax-aware deadband (`0.015` entries/adds, `0.021` partial trims).",
                "libs/qsp_core/src/qsp_core/portfolio.py#marchenko_pastur_cov",
            ),
            _sec(
                "execution_costs",
                "Execution Lag, Linear Cost & Square-Root Impact",
                [
                    _COST_LATEX,
                    _IMPACT_LATEX,
                ],
                "Signals computed at close `t` execute at `lag=1` on `latest` vintage adjusted returns "
                "(plus a `lag=2` delay-test diagnostic). Linear transaction costs `c` (bps) and Almgren-style "
                "square-root market impact are applied identically across all QSP strategies.",
                "libs/qsp_core/src/qsp_core/engine.py",
            ),
            _sec(
                "bias_decomposition",
                "5-Stage Filter Waterfall & Look-Ahead Warning",
                [
                    (
                        r"\Delta\widehat{\mathrm{SR}}_{\mathrm{LA}} = \widehat{\mathrm{SR}}^{\mathrm{sosfiltfilt}} - "
                        r"\widehat{\mathrm{SR}}^{\mathrm{causal\;Kalman}}"
                    ),
                ],
                "Stage 1 of the filter waterfall evaluates two-sided `sosfiltfilt` *solely* as an ex-post "
                "look-ahead contrast (tagged `lookahead=True`) to quantify how zero-phase leakage inflates "
                "naive backtests. Stages 2-5 are strictly causal: `SMA/EMA` baseline, causal 1D Kalman, "
                "+ Welch entropy & CUSUM brake, and full hardened Kalman + MST Laplacian + RMT sizing.",
                "modules/strategies/strat-dsp-kalman/src/dsp_kalman/logic.py#filter_waterfall",
            ),
        ],
        "kpis": [
            _kpi_def(
                "effective_group_delay_bars",
                "Effective Group Delay",
                r"\tau_g = \mathrm{median}_{\omega \le \omega_c}\!\left(-\frac{d\phi}{d\omega}\right)",
                "[1.0, 12.0] bars",
                "> 20 bars (excessive lag)",
                "bars",
                "diagnostics.effective_group_delay_bars",
                green_lo=0.5,
                green_hi=12.0,
                yellow_lo=0.0,
                yellow_hi=20.0,
            ),
            _kpi_def(
                "ema_lag_reduction_bars",
                "Lag Reduction vs. EMA(40)",
                r"\tau_{g,\mathrm{EMA}(40)} - \tau_{g,\mathrm{DSP}}",
                ">= 2.0 bars",
                "< 0 bars (slower than EMA)",
                "bars",
                "diagnostics.ema_lag_reduction_bars",
                green_lo=2.0,
                yellow_lo=0.0,
            ),
            _kpi_def(
                "mean_spectral_entropy",
                "Mean Spectral Entropy",
                r"\overline{H}_{\mathrm{spec}} = -\frac{1}{\ln K}\sum_{k=1}^{K} p_k\ln p_k",
                "[0.55, 0.90]",
                "> 0.97 (pure white noise)",
                "ratio",
                "diagnostics.mean_spectral_entropy",
                green_lo=0.45,
                green_hi=0.92,
                yellow_lo=0.25,
                yellow_hi=0.97,
            ),
            _kpi_def(
                "spectral_snr_db",
                "Spectral SNR (Low/High)",
                r"\mathrm{SNR}_{\mathrm{dB}} = 10\log_{10}\frac{\sum_{f \le f_c} P(f)}{\sum_{f > f_c} P(f)}",
                ">= -6.0 dB",
                "< -12.0 dB (high-freq noise)",
                "dB",
                "diagnostics.spectral_snr_db",
                green_lo=-6.0,
                yellow_lo=-12.0,
            ),
            _kpi_def(
                "turnover_ratio_vs_ema",
                "Turnover Ratio vs. EMA(40)",
                r"\frac{\overline{\tau}_{\mathrm{DSP}}}{\overline{\tau}_{\mathrm{EMA}(40)}}",
                "[0.20, 1.50]",
                "> 2.50 (whipsaw churn)",
                "ratio",
                "diagnostics.turnover_ratio_vs_ema",
                green_lo=0.10,
                green_hi=1.50,
                yellow_lo=0.0,
                yellow_hi=2.50,
            ),
            _kpi_def(
                "delay_test_sharpe_ratio",
                "Lag-2 Delay Sharpe Retention",
                r"\frac{\mathrm{SR}_{\mathrm{lag}=2}}{\mathrm{SR}_{\mathrm{lag}=1}}",
                ">= 0.65",
                "< 0.30 (fragile timing)",
                "ratio",
                "diagnostics.delay_test_sharpe_ratio",
                green_lo=0.65,
                yellow_lo=0.30,
            ),
            _kpi_def(
                "rmt_denoised_eig_pct",
                "RMT Denoised Eigenvalues",
                r"\frac{|\{k : \lambda_k \le \lambda_+\}|}{N}",
                "[0.40, 0.95]",
                "< 0.10 (no denoising)",
                "pct",
                "diagnostics.rmt_denoised_eig_pct",
                green_lo=0.40,
                green_hi=0.95,
                yellow_lo=0.10,
                yellow_hi=0.99,
            ),
            _kpi_def(
                "mst_fiedler_lambda2",
                "MST Fiedler Connectivity",
                r"\lambda_2(L_{\mathrm{sym}})",
                "[0.02, 0.50]",
                "<= 0.00 (disconnected graph)",
                "ratio",
                "diagnostics.mst_fiedler_lambda2",
                green_lo=0.02,
                green_hi=0.60,
                yellow_lo=0.001,
                yellow_hi=1.0,
            ),
            _kpi_def(
                "cusum_alarm_rate_ann",
                "CUSUM Break Rate (/yr)",
                r"\frac{252}{T}\sum_t \mathbf{1}[a_t \ne 0]",
                "[0.5, 10.0] /yr",
                "> 25 /yr (over-sensitive)",
                "events/yr",
                "diagnostics.cusum_alarm_rate_ann",
                green_lo=0.5,
                green_hi=12.0,
                yellow_lo=0.0,
                yellow_hi=25.0,
            ),
        ],
    },
    "strat-stat-arb": {
        "module_id": "strat-stat-arb",
        "title": "Market-Neutral Cointegration Stat-Arb (Kalman + OU)",
        "archetype": "Statistical Arbitrage / Cointegration",
        "calendar": 252,
        "sections": [
            _sec(
                "filtration",
                "Information Filtration & Causal State Space",
                [
                    r"\mathcal{F}_t = \{P_{i,s} : s \le t,\ \mathrm{knowledge\_time} \le t\},\quad \mathrm{lag} \ge 1",
                ],
                "Reads equities.us.ohlcv strictly via PointInTimeView using first_release prices for signals "
                "and latest prices for realized PnL. Every rebalancing decision executes with lag >= 1.",
                "modules/strategies/strat-stat-arb/src/strat_stat_arb/logic.py#run",
            ),
            _sec(
                "estimators",
                "Causal Online 2D Kalman Hedge Ratio & OU Half-Life",
                [
                    r"y_t = \alpha_t + \beta_t x_t + \nu_t,\qquad Q = \frac{\delta}{1-\delta} I_2",
                    r"s_t = \phi s_{t-1} + \varepsilon_t \implies \tau_{1/2} = -\frac{\ln 2}{\ln \phi}",
                ],
                "Log-price spread innovations are updated in a single causal Kalman pass (no backward smoother). "
                "Pairs are gated by Engle-Granger ADF t-statistic <= -2.2 and OU half-life in [2, 45] days.",
                "modules/strategies/strat-stat-arb/src/strat_stat_arb/logic.py#_kalman_hedge",
            ),
            _sec(
                "optimization",
                "Market-Beta Orthogonalization & Gross Cap",
                [
                    r"\tilde{\mathbf{w}}_t = \mathbf{w}_t - \frac{\mathbf{w}_t^\top \boldsymbol{\beta}_t}"
                    r"{\|\boldsymbol{\beta}_t\|_2^2}\,\boldsymbol{\beta}_t",
                ],
                "Raw spread weights are projected orthogonal to trailing market betas so ex-post |beta_Mkt| <= 0.10, "
                "then rescaled if gross exposure exceeds gross_target.",
                "modules/strategies/strat-stat-arb/src/strat_stat_arb/logic.py#_compute_pair_weights",
            ),
            _sec(
                "execution_costs",
                "Convex Cost-Aware No-Trade Execution Band",
                [
                    r"\min_{w} \frac{\gamma}{2}\sigma_i^2(w_i - w_i^\star)^2"
                    r" + \lambda_{\mathrm{lin}}|\Delta w_i|"
                    r" + \lambda_{\mathrm{imp}}\sigma_i\frac{|\Delta w_i|^{3/2}}{\sqrt{\mathrm{ADV}_i}}",
                    _COST_LATEX,
                ],
                "Applies qsp_core.execution at every bar: exact L1 no-trade deadband suppresses churn inside the "
                "fee threshold and smooth square-root impact (lambda_imp = c_imp * sqrt(A)) dampens large jumps.",
                "libs/qsp_core/src/qsp_core/execution.py#cost_aware_step",
            ),
            _sec(
                "bias_decomposition",
                "Grid Trial Accounting & Perturbation Gate",
                [
                    r"N_{\mathrm{trials}} = |\mathrm{entry\_z} \times \mathrm{kalman\_delta}| = 4",
                ],
                "All 4 grid configurations pass the empirical future-perturbation causality test and are recorded "
                "in the append-only hash-chained TrialLedger so DSR accounts for multiple testing.",
                "modules/strategies/strat-stat-arb/src/strat_stat_arb/logic.py#grid_configs",
            ),
        ],
        "kpis": [
            _kpi_def(
                "adf_t_stat",
                "Engle-Granger ADF t-stat",
                r"\hat{\gamma} / \mathrm{SE}(\hat{\gamma})",
                "<= -2.2",
                "> -1.5 (non-stationary)",
                "t",
                "diagnostics.adf_t_stat",
                green_hi=-2.2,
                yellow_hi=-1.5,
            ),
            _kpi_def(
                "ou_half_life_days",
                "OU Half-Life",
                r"\tau_{1/2} = -\ln(2)/\ln(\phi)",
                "[2, 45] d",
                "> 60 d (slow reversion)",
                "days",
                "diagnostics.ou_half_life_days",
                green_lo=2.0,
                green_hi=45.0,
                yellow_lo=1.0,
                yellow_hi=65.0,
            ),
            _kpi_def(
                "kalman_beta_drift",
                "Kalman Beta Drift",
                r"|\beta_t - \beta_{t-L}|",
                "< 0.25",
                "> 0.60 (regime break)",
                "ratio",
                "diagnostics.kalman_beta_drift",
                green_hi=0.25,
                yellow_hi=0.60,
            ),
            _kpi_def(
                "ex_post_market_beta",
                "Ex-Post Market Beta",
                r"\mathrm{Cov}(r_p, r_m)/\mathrm{Var}(r_m)",
                "|beta| <= 0.10",
                "|beta| > 0.25",
                "ratio",
                "diagnostics.ex_post_market_beta",
                green_lo=-0.10,
                green_hi=0.10,
                yellow_lo=-0.25,
                yellow_hi=0.25,
            ),
            _kpi_def(
                "no_trade_turnover_saved",
                "No-Trade Turnover Saved",
                r"1 - \bar{\tau}_{\mathrm{exec}}/\bar{\tau}_{\mathrm{raw}}",
                ">= 15%",
                "< 5%",
                "pct",
                "diagnostics.no_trade_turnover_saved",
                green_lo=0.15,
                yellow_lo=0.05,
            ),
            _kpi_def(
                "pairs_active",
                "Candidate Cointegrated Pairs",
                r"|\mathcal{P}_{\mathrm{active}}|",
                ">= 1",
                "0 (no eligible pairs)",
                "count",
                "diagnostics.pairs_active",
                green_lo=1.0,
                yellow_lo=0.0,
            ),
        ],
    },
    "strat-macro-etf-rotator": {
        "module_id": "strat-macro-etf-rotator",
        "title": "Macro-Regime ETF Rotator",
        "archetype": "Tax- & Fee-Efficient Cross-Asset ETF Rotation",
        "calendar": 252,
        "sections": [
            _sec(
                "filtration",
                "Dynamic EUR-Converted ETF Filtration",
                [
                    r"P^{\mathrm{EUR}}_{i,t} = \begin{cases} P^{\mathrm{first}}_{i,t} & c_i = \mathrm{EUR} \\"
                    r" P^{\mathrm{first}}_{i,t} / \mathrm{FX}^{\mathrm{first}}_{c_i/\mathrm{EUR},t}"
                    r" & c_i \neq \mathrm{EUR} \end{cases}",
                    r"r^{\mathrm{netTER}}_{i,t} = \frac{P^{\mathrm{EUR},\mathrm{latest}}_{i,t}}"
                    r"{P^{\mathrm{EUR},\mathrm{latest}}_{i,t-1}} - 1 - \frac{\mathrm{TER}_i}{252}",
                ],
                "Discovers all asset_class == 'etf' instruments dynamically from instruments.reference "
                "(zero hardcoded ticker names), converts prices causally via ECB fx.eur.reference, and "
                "deducts daily TER/252 on P&L returns with execution lag >= 1.",
                "modules/strategies/strat-macro-etf-rotator/src/strat_macro_etf_rotator/logic.py#_to_eur_panel",
            ),
            _sec(
                "estimators",
                "ESTR Excess-Trend Score & Macro Stress Gate",
                [
                    r"\widehat{\mathrm{SR}}_{i,t}(L) = \frac{\bar{r}_{i,t-L:t}"
                    r" - \bar{r}^{\mathrm{ESTR}}_{t-L:t}}"
                    r"{\mathrm{sd}_{t-L:t}(r_i)\;(\mathrm{ddof}=1)}\sqrt{252}",
                    r"\mathrm{stressed}_t = \mathbf{1}\!\left[\mathrm{median}_i\!\left("
                    r"\frac{\hat{\sigma}_{i,20,t}}{\hat{\sigma}_{i,126,t}}\right) > 1.25 \;\lor\; "
                    r"\Delta_{63} r^{\mathrm{ESTR},\mathrm{ann}}_t > 0.005\right]",
                ],
                "Measures risk-adjusted excess trend over ECB ESTR across L in {63, 126} days. When the "
                "volatility ratio spikes above 1.25 or 63-day ESTR jumps > +50 bps, rotation shifts defensively.",
                "modules/strategies/strat-macro-etf-rotator/src/strat_macro_etf_rotator/logic.py#_build_weights",
            ),
            _sec(
                "optimization",
                "Defensive Lowest-Vol Sleeve & Position Cap",
                [
                    r"w^{\star}_{i,t} = \mathrm{clip}\!\left(\frac{1/\hat{\sigma}_{i,126,t}}"
                    r"{\sum_{j \in \mathcal{P}_t} 1/\hat{\sigma}_{j,126,t}},\; 0,\; 0.25\right)"
                    r" \quad (\text{calm; residual } 1 - \sum w \to \mathcal{D}_t)",
                    r"w^{\star}_{i,t} = 0.25\;\mathbf{1}_{i \in \mathcal{D}_t}"
                    r" + 0.25\;\mathbf{1}_{i \notin \mathcal{D}_t \land \widehat{\mathrm{SR}}_{i,t} > 0.2}"
                    r" \quad (\text{stressed, } \sum_i w^{\star}_{i,t} \le 1)",
                ],
                "In calm regimes, inverse-volatility weights allocate across positive excess-trend ETFs up to "
                "w_max = 0.25 with residual routed into the two lowest-vol defensive ETFs D_t (also capped at "
                "0.25). In stressed regimes, D_t receives priority (0.25 each) plus positive-trend hedges "
                "with SR > 0.2 until weight hits 1.0. Missing bars drop to 0.",
                "modules/strategies/strat-macro-etf-rotator/src/strat_macro_etf_rotator/logic.py#_build_weights",
            ),
            _sec(
                "execution_costs",
                "Monthly Cadence & L1 German Tax Deadband",
                [
                    r"w_{i,t} = \begin{cases} w^{\star}_{i,t} & |w^{\star}_{i,t} - w_{i,t-1}| \ge \delta_{\mathrm{db}}"
                    r" \;\lor\; \neg\mathrm{valid}_{i,t} \\ w_{i,t-1} & \text{otherwise} \end{cases},"
                    r" \quad \delta_{\mathrm{db}} \in \{0.04, 0.08\}",
                    _COST_LATEX,
                ],
                "Rebalances every 21 trading days with an exact L1 deadband suppressing marginal churn to "
                "protect German Abgeltungsteuer+Soli drag (30% equity-ETF Teilfreistellung under InvStG).",
                "modules/strategies/strat-macro-etf-rotator/src/strat_macro_etf_rotator/logic.py#run",
            ),
            _sec(
                "bias_decomposition",
                "Grid Trial Accounting & Perturbation Gate",
                [
                    r"N_{\mathrm{trials}} = |\mathrm{lookback\_days} \times \mathrm{deadband}| = 4",
                ],
                "All 4 grid configurations pass bit-identical future-perturbation invariance and are permanently "
                "recorded in the hash-chained TrialLedger. Carries hindsight_universe: true caveat.",
                "modules/strategies/strat-macro-etf-rotator/src/strat_macro_etf_rotator/logic.py#grid_configs",
            ),
        ],
        "kpis": [
            _kpi_def(
                "etf_count",
                "Active ETF Universe",
                r"|\mathcal{U}_{\mathrm{ETF}}|",
                ">= 4",
                "< 2 (no diversification)",
                "count",
                "diagnostics.etf_count",
                green_lo=4.0,
                yellow_lo=2.0,
            ),
            _kpi_def(
                "stressed_regime_share",
                "Stressed Regime Share",
                r"\frac{1}{R}\sum \mathrm{stressed}_t",
                "[10%, 45%]",
                "> 80% (always defensive)",
                "pct",
                "diagnostics.stressed_regime_share",
                green_lo=0.10,
                green_hi=0.45,
                yellow_lo=0.0,
                yellow_hi=0.75,
            ),
            _kpi_def(
                "vol_ratio_latest",
                "Median Vol Ratio (20/126d)",
                r"\mathrm{median}_i(\hat{\sigma}_{i,20}/\hat{\sigma}_{i,126})",
                "<= 1.25",
                "> 1.50 (vol shock)",
                "ratio",
                "diagnostics.vol_ratio_latest",
                green_hi=1.25,
                yellow_hi=1.50,
            ),
            _kpi_def(
                "estr_rate_latest",
                "ECB ESTR Rate",
                r"r^{\mathrm{ESTR},\mathrm{ann}}_t",
                "0% - 5%",
                "< 0% (negative cash)",
                "pct",
                "diagnostics.estr_rate_latest",
                green_lo=0.0,
                green_hi=0.06,
                yellow_lo=-0.01,
                yellow_hi=0.08,
            ),
            _kpi_def(
                "weighted_ter_bps",
                "Portfolio Weighted TER",
                r"\sum_i w_i\,\mathrm{TER}_i \cdot 10^4",
                "<= 25 bps",
                "> 45 bps (fee drag)",
                "bps",
                "diagnostics.weighted_ter_bps",
                green_hi=25.0,
                yellow_hi=45.0,
            ),
            _kpi_def(
                "deadband_turnover_saved",
                "Deadband Turnover Saved",
                r"1 - \bar{\tau}_{\mathrm{db}}/\bar{\tau}_{\mathrm{raw}}",
                ">= 5%",
                "< 0%",
                "pct",
                "diagnostics.deadband_turnover_saved",
                green_lo=0.05,
                yellow_lo=0.0,
            ),
        ],
    },
    "strat-residual-momentum": {
        "module_id": "strat-residual-momentum",
        "title": "Residual Momentum & Low-Beta",
        "archetype": "Idiosyncratic Equity Factor Momentum",
        "calendar": 252,
        "sections": [
            _sec(
                "filtration",
                "PIT S&P 500 Filtration & Delisting Safety",
                [
                    r"\mathcal{F}_t = \left\{ X_{i,\tau} : \tau \le t \;\land\;"
                    r" \mathrm{knowledge\_time}(X_{i,\tau}) \le t \right\},\quad i \in \mathrm{PIT\_SP500}(t)",
                ],
                "Reads strictly first_release prices for signals and latest adjusted close for P&L with "
                "lag >= 1. Missing or halted bars immediately set weight to 0 (no zombie ffill).",
                "modules/strategies/strat-residual-momentum/src/strat_residual_momentum/logic.py#_build_pit_mask",
            ),
            _sec(
                "estimators",
                "Zero-Intercept CAPM Residual Momentum (Skip-21d)",
                [
                    r"\hat{\beta}_{i,t} = \frac{\sum_{\tau \in \mathcal{T}_t}(x_\tau - \bar{x})"
                    r"(y_{i,\tau} - \bar{y}_i)}{\sum_{\tau \in \mathcal{T}_t}(x_\tau - \bar{x})^2},"
                    r" \qquad \tilde{\varepsilon}_{i,\tau} = y_{i,\tau} - \hat{\beta}_{i,t}\,x_\tau",
                    r"s_{i,t} = \frac{\bar{\tilde{\varepsilon}}_{i,t}}"
                    r"{\mathrm{sd}_{\tau \in \mathcal{T}_t}(\tilde{\varepsilon}_{i,\tau})\;(\mathrm{ddof}=1)}"
                    r"\sqrt{n_{i,t}} - \lambda_{\beta} \max\!\left(0,\; \hat{\beta}_{i,t} - 1\right)",
                ],
                "Fits centered beta on strictly published factor days T_t inside [t - W - 21, t - 21) "
                "(max(event_time, knowledge_time) <= t, W in {189, 252}) skipping the most recent 21 trading "
                "days. Zero-intercept residuals y - beta_hat * x preserve idiosyncratic drift alpha_i.",
                "modules/strategies/strat-residual-momentum/src/strat_residual_momentum/logic.py#_build_weights",
            ),
            _sec(
                "optimization",
                "Inverse Downside-Vol Sizing, Regime Gate & Vol Target",
                [
                    r"w^{\mathrm{raw}}_{i,t} = \min\!\left(\frac{1/\hat{\sigma}^{-}_{i,63,t}}"
                    r"{\sum_{j \in \mathcal{K}_t} 1/\hat{\sigma}^{-}_{j,63,t}},\; 0.10\right),"
                    r"\quad \mathrm{scale}_t = g_t \cdot \min\!\left(1,\;"
                    r" \frac{0.12}{\hat{\sigma}_{p,63,t}\sqrt{252}}\right)",
                    r"g_t = \mathrm{clip}\!\left(\frac{1}{1+(\Delta^{+} r_{f,63,t}/125\mathrm{bps})^2}"
                    r"\cdot \mathrm{clip}\!\left(1.15 - 0.35\max(0, \hat{\sigma}_{m,20}/\hat{\sigma}_{m,60} - 1),"
                    r"\,0.35,\,1.0\right),\,0.25,\,1.0\right)",
                ],
                "Selects top K=20 eligible names weighted by inverse 63-day downside semi-volatility, "
                "capped at w_max = 0.10 (<= 0.25), scaled to 12% annualized ex-ante volatility target, and "
                "attenuated by the causal M28-M30 FRED short-rate shock and realized vol-ratio regime gate g_t.",
                "modules/strategies/strat-residual-momentum/src/strat_residual_momentum/logic.py#_build_weights",
            ),
            _sec(
                "execution_costs",
                "Monthly Rebalance & Asymmetric Tax-Aware L1 Buffer",
                [
                    r"w_{i,t} = \begin{cases} w^{\star}_{i,t} & |w^{\star}_{i,t} - w_{i,t-1}| \ge \delta_{i,t}"
                    r" \;\lor\; w^{\star}_{i,t} = 0 \\ w_{i,t-1} & \text{otherwise} \end{cases},"
                    r" \quad (\delta_{\mathrm{buy}}, \delta_{\mathrm{sell}}) = (0.012, 0.022)",
                    _COST_LATEX,
                ],
                "Rebalances every 21 trading days with an asymmetric tax-aware L1 deadband (1.2% adds/entries, "
                "2.2% partial trims) suppressing unnecessary churn and premature taxable gain realization "
                "under 10 bps linear fees and square-root market impact.",
                "modules/strategies/strat-residual-momentum/src/strat_residual_momentum/logic.py#run",
            ),
            _sec(
                "bias_decomposition",
                "Grid Trial Accounting & Perturbation Gate",
                [
                    r"N_{\mathrm{trials}} = |\mathrm{window\_days} \times \mathrm{beta\_penalty}| = 4",
                ],
                "All 4 grid configs pass bit-identical future-perturbation invariance and are permanently "
                "hashed into the append-only TrialLedger. Standalone FF5 beta ~ 0.53 (not market-neutral).",
                "modules/strategies/strat-residual-momentum/src/strat_residual_momentum/logic.py#grid_configs",
            ),
        ],
        "kpis": [
            _kpi_def(
                "active_names_avg",
                "Avg Active Constituents",
                r"\frac{1}{T}\sum_t |\{i : w_{i,t} > 0\}|",
                ">= 15",
                "< 8 (concentrated)",
                "count",
                "diagnostics.active_names_avg",
                green_lo=15.0,
                yellow_lo=8.0,
            ),
            _kpi_def(
                "mean_selected_beta",
                "Mean Selected Market Beta",
                r"\overline{\hat{\beta}}_{i \in \mathcal{K}_t}",
                "<= 1.05",
                "> 1.35 (high-beta tilt)",
                "ratio",
                "diagnostics.mean_selected_beta",
                green_hi=1.05,
                yellow_hi=1.35,
            ),
            _kpi_def(
                "residual_t_top20",
                "Avg Residual t-Score (Top 20)",
                r"\overline{s}^{\mathrm{res}}_{i \in \mathcal{K}_t}",
                ">= 1.0",
                "< 0.3 (weak drift)",
                "t",
                "diagnostics.residual_t_top20",
                green_lo=1.0,
                yellow_lo=0.3,
            ),
            _kpi_def(
                "downside_vol_ann",
                "Realized Downside Vol (Ann.)",
                r"\sqrt{252\,\mathbb{E}[\min(r_t, 0)^2]}",
                "<= 10%",
                "> 16%",
                "pct",
                "diagnostics.downside_vol_ann",
                green_hi=0.10,
                yellow_hi=0.16,
            ),
            _kpi_def(
                "ex_post_market_beta",
                "Ex-Post Portfolio Beta",
                r"\mathrm{Cov}(r_p, r_m)/\mathrm{Var}(r_m)",
                "<= 0.70",
                "> 1.05",
                "ratio",
                "diagnostics.ex_post_market_beta",
                green_hi=0.70,
                yellow_hi=1.05,
            ),
            _kpi_def(
                "no_trade_turnover_saved",
                "No-Trade Turnover Saved",
                r"1 - \bar{\tau}_{\mathrm{db}}/\bar{\tau}_{\mathrm{raw}}",
                ">= 5%",
                "< 0%",
                "pct",
                "diagnostics.no_trade_turnover_saved",
                green_lo=0.05,
                yellow_lo=0.0,
            ),
        ],
    },
    "strat-dsp-supersmoother": {
        "module_id": "strat-dsp-supersmoother",
        "title": "SuperSmoother Carry (M09 Offspring)",
        "archetype": "Low-Phase Causal DSP Trend + Funding Carry",
        "calendar": 365,
        "sections": [
            _sec(
                "filtration",
                "Information Filtration & Causal State Space",
                [
                    (
                        r"\mathcal{F}_t = \left\{ (C^{\mathrm{first}}_{i,\tau}, V^{\mathrm{first}}_{i,\tau},"
                        r" f^{\mathrm{first}}_{i,\tau}) : \tau \le t \;\land\; \mathrm{knowledge\_time} \le t \right\}"
                    ),
                ],
                "Daily UTC perpetual bars (`24h` right-closed bins) use `first_release` close, volume, and "
                "summed 8-hour funding rates for signal construction; P&L evaluates `latest` prices plus "
                "`carry = -funding_rate` with `lag = 1`. Zero-phase filtering is prohibited.",
                "modules/strategies/strat-dsp-supersmoother/src/dsp_supersmoother/logic.py#daily",
            ),
            _sec(
                "estimators",
                "Causal 2-Pole Ehlers SuperSmoother (sosfilt)",
                [
                    (
                        r"a_1(P) = \exp\!\left(-\frac{\sqrt{2}\pi}{P}\right), \quad"
                        r" c_2 = 2a_1\cos\!\left(\frac{\sqrt{2}\pi}{P}\right), \quad"
                        r" c_3 = -a_1^2, \quad c_1 = 1 - c_2 - c_3"
                    ),
                    (
                        r"y_t = \frac{c_1}{2}(x_t + x_{t-1}) + c_2 y_{t-1} + c_3 y_{t-2}, \quad"
                        r" s^{\mathrm{SS}}_{i,t} = \tanh\!\left("
                        r"\frac{\mathrm{SS}_{16}(x_{i,t}) - \mathrm{SS}_{64}(x_{i,t})}"
                        r"{\hat{\sigma}^{\mathrm{daily}}_{i,t}\sqrt{L_{\mathrm{slow}}}}\right)"
                    ),
                ],
                "Promoted from `strat-trend-carry` via `OP_DSP_FILTER_SWAP` (`M09-TC-SUPERSMOOTHER`): "
                "replaces lagged dual-EMA smoothing on `ln(close)` with causal 2-pole Ehlers SuperSmoother "
                "`sosfilt` filters (`fast_period=16`, `slow_period=64`), cutting mid-band phase lag.",
                "modules/strategies/strat-dsp-supersmoother/src/dsp_supersmoother/logic.py#_supersmoother_crossover",
            ),
            _sec(
                "optimization",
                "Carry Tilt, Volatility Targeting & Single-Asset Cap",
                [
                    (
                        r"\mathrm{raw}_{i,t} = (1 - \lambda_c)\,s^{\mathrm{SS}}_{i,t}"
                        r" - \lambda_c\,z^{\mathrm{carry}}_{i,t},"
                        r" \quad \lambda_c = 0.25, \quad"
                        r" \tilde{w}_{i,t} = \mathrm{clip}\!\left(\frac{\mathrm{raw}_{i,t}}{N_{\mathrm{sym}}}"
                        r"\cdot\frac{\sigma^*}{\hat{\sigma}^{\mathrm{ann}}_{i,t}},\,-0.25,\,0.25\right)"
                    ),
                ],
                "Combines the SuperSmoother trend signal with a contrarian 90-day funding-rate z-score "
                "(`ddof=1`, clipped to `[-2, 2]/2`), targets `25%` annualized volatility, and enforces "
                "strict `|w_{i,t}| <= 0.25` single-asset exposure bounds.",
                "modules/strategies/strat-dsp-supersmoother/src/dsp_supersmoother/logic.py#_raw_target",
            ),
            _sec(
                "execution_costs",
                "Per-Asset L1 Deadband & Perpetual Carry Settlement",
                [
                    (
                        r"w_{i,t} = \begin{cases} \tilde{w}_{i,t} & |\tilde{w}_{i,t} - w_{i,t-1}| > b"
                        r" \;\lor\; |\tilde{w}_{i,t}| \le 10^{-12} \\ w_{i,t-1} & \text{otherwise} \end{cases},"
                        r" \quad b = 0.04"
                    ),
                    _COST_LATEX,
                    _IMPACT_LATEX,
                ],
                "Per-asset L1 deadband (`b = 0.04`) damps whipsaw churn while allowing full exits to zero. "
                "Perpetuals trade `365` days/year with `carry = -funding_rate` and square-root market impact.",
                "modules/strategies/strat-dsp-supersmoother/src/dsp_supersmoother/logic.py#_apply_band",
            ),
            _sec(
                "bias_decomposition",
                "Grid Trial Accounting & Plateau Provenance",
                [
                    r"N_{\mathrm{trials}} = |\mathrm{fast\_period} \times \mathrm{slow\_period}| = 4",
                ],
                "All 4 configurations (`fast_period in {12, 16}`, `slow_period in {48, 64}`) share one "
                "common warm-up (`max(slow_period) = 64` days) and pass bit-identical future-perturbation "
                "tests (`<= 1e-12`). Mutation `M09` achieved plateau stability `0.8745` (`±15–20%`).",
                "modules/strategies/strat-dsp-supersmoother/src/dsp_supersmoother/logic.py#grid",
            ),
        ],
        "kpis": [
            _kpi_def(
                "phase_lag_gain_days",
                "Phase-Lag Reduction vs EMA",
                (
                    r"\Delta\tau_{\mathrm{gd}} = \overline{\tau}^{\mathrm{EMA}}_{\mathrm{gd}}"
                    r" - \overline{\tau}^{\mathrm{SS}}_{\mathrm{gd}}"
                ),
                ">= 8 d",
                "< 2 d",
                "days",
                "diagnostics.phase_lag_gain_days",
                green_lo=8.0,
                yellow_lo=2.0,
            ),
            _kpi_def(
                "carry_pnl_share",
                "Carry PnL Share",
                (
                    r"\frac{\mathrm{PnL}_{\mathrm{carry}}}"
                    r"{|\mathrm{PnL}_{\mathrm{trend}}| + |\mathrm{PnL}_{\mathrm{carry}}|}"
                ),
                "[0.05, 0.70]",
                "< -0.20 (funding drag)",
                "pct",
                "diagnostics.carry_pnl_share",
                green_lo=0.05,
                yellow_lo=-0.10,
            ),
            _kpi_def(
                "band_turnover_saved_pct",
                "Deadband Turnover Saved",
                r"1 - \frac{\sum|\Delta w|}{\sum|\Delta\tilde{w}|}",
                ">= 10%",
                "< 0%",
                "pct",
                "diagnostics.band_turnover_saved_pct",
                green_lo=0.10,
                yellow_lo=0.0,
            ),
            _kpi_def(
                "realized_ann_vol",
                "Realized Ann. Volatility",
                r"\mathrm{std}(r^{\mathrm{gross}},\,\mathrm{ddof}=1)\sqrt{365}",
                "[10%, 35%]",
                "> 50%",
                "pct",
                "diagnostics.realized_ann_vol",
                green_lo=0.10,
                green_hi=0.35,
                yellow_lo=0.05,
                yellow_hi=0.50,
            ),
            _kpi_def(
                "funding_basis_capture_bps_yr",
                "Funding Capture (bps/yr)",
                r"\frac{\mathrm{PnL}_{\mathrm{carry}}}{T/365}\times 10^4",
                ">= 50 bps/yr",
                "< 0 bps/yr",
                "bps/yr",
                "diagnostics.funding_basis_capture_bps_yr",
                green_lo=50.0,
                yellow_lo=0.0,
            ),
            _kpi_def(
                "avg_holding_days",
                "Average Holding Period",
                r"H = \frac{2\,\overline{\mathrm{GE}}}{\overline{\tau}}",
                "[5, 90] d",
                "< 2 d",
                "days",
                "diagnostics.avg_holding_days",
                green_lo=5.0,
                green_hi=90.0,
                yellow_lo=2.0,
                yellow_hi=180.0,
            ),
        ],
    },
}


def build_math_spec(module_id: str, eval_doc: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build a structured Dual-Layer Math & KPI spec for ``module_id``.

    Raises ``KeyError`` if ``module_id`` is not registered in :data:`MATH_SPEC_IDS`.
    When ``eval_doc`` is supplied, KPI values are populated dynamically from
    ``eval_doc["diagnostics"]``, ``eval_doc["factor_attribution"]``, and ``eval_doc["kpis"]``.
    """
    if module_id not in _SPECS:
        raise KeyError(f"unknown math spec module_id: {module_id!r}")
    tpl = _SPECS[module_id]
    prov = (eval_doc or {}).get("provenance") or {}
    data_mode = prov.get("data_mode")
    data_origin = prov.get("data_origin")
    live = _is_live_mode(data_mode, data_origin)

    kpis_out: list[dict[str, Any]] = []
    for kdef in tpl["kpis"]:
        raw = _get_path(eval_doc, kdef["source_path"])
        if raw is None:
            for fb in kdef["fallback_paths"]:
                raw = _get_path(eval_doc, fb)
                if raw is not None:
                    break
        val = _num(raw)
        if eval_doc is None:
            val_sim, val_live, measured = None, None, None
        elif live:
            val_sim, val_live, measured = None, val, val
        else:
            val_sim, val_live, measured = val, None, val
        kpis_out.append(
            {
                "key": kdef["key"],
                "label": kdef["label"],
                "formula_latex": kdef["formula_latex"],
                "target_range": kdef["target_range"],
                "red_flag": kdef["red_flag"],
                "value_sim": val_sim,
                "value_live": val_live,
                "measured": measured,
                "unit": kdef["unit"],
                "status": _status_for(measured, kdef),
            }
        )

    waterfall = ((eval_doc or {}).get("diagnostics") or {}).get("waterfall") or []
    return {
        "module_id": tpl["module_id"],
        "title": tpl["title"],
        "archetype": tpl["archetype"],
        "calendar": tpl["calendar"],
        "data_mode": data_mode,
        "sections": [dict(s) for s in tpl["sections"]],
        "kpis": kpis_out,
        "waterfall": list(waterfall),
    }


def list_math_specs(module_ids: list[str] | None = None) -> list[dict[str, Any]]:
    """Return specs for ``module_ids`` (or all registered strategies when omitted)."""
    ids = MATH_SPEC_IDS if module_ids is None else [m for m in module_ids if m in _SPECS]
    return [build_math_spec(mid) for mid in ids]
