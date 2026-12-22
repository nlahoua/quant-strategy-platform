"""Module Contract v1.3: manifest, topology, provenance envelope, capability catalogue and data schemas.

The contract is the only coupling between the platform core and its modules. It is versioned with
SemVer semantics: a minor version may only add optional fields, a major version may break.

1.1 (additive): kinds ``rnd`` and ``observability``, the ``topology`` block (networks and containers a
module declares; the control-plane adds what it observes) and the ``lineage`` block of generated strategies.

1.2 (additive, M2.5): the ``egress`` block – the internet hosts a module on ``qsp_egress`` may contact. Stage 1
of E19: enforced by the SDK's ``HttpFetcher`` for every request and redirect hop, NOT by the network (the
egress network itself routes to any host).

1.3 (additive, M8): kind ``universe`` (home zone ``qsp_compute``), M8 source capabilities
(``equities.global.ohlcv``, ``fx.eur.reference``, ``macro.eu.rates``, ``etf.holdings``,
``instruments.reference``), bitemporal internal datasets (``portfolio.holdings``, ``universe.active_basket``)
and optional endpoints ``screen``, ``basket`` and ``propose``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

import pyarrow as pa
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

CONTRACT_VERSION = "1.3"

ModuleKind = Literal["source", "strategy", "allocator", "risk_gatekeeper", "rnd", "observability", "universe"]
ALL_KINDS: tuple[str, ...] = ("source", "strategy", "allocator", "risk_gatekeeper", "rnd", "observability", "universe")
NetworkName = Literal["qsp_edge", "qsp_compute", "qsp_ingest", "qsp_egress"]

# Zero-trust zoning (PLAN 3.6, invariants 2 and 3): which platform networks a module of a kind may join.
# The platform decides this, not the module; conformance tests and the control-plane check against it.
ALLOWED_NETWORKS: dict[str, frozenset[str]] = {
    "source": frozenset({"qsp_ingest", "qsp_egress"}),  # egress only for online ingestors
    "strategy": frozenset({"qsp_compute"}),
    "allocator": frozenset({"qsp_compute"}),
    "risk_gatekeeper": frozenset({"qsp_compute"}),
    "rnd": frozenset({"qsp_compute", "qsp_egress"}),
    "observability": frozenset({"qsp_compute"}),
    "universe": frozenset({"qsp_compute"}),
}
# the internal zone a module of a kind registers from (source IP of its lease, see control-plane)
HOME_ZONE: dict[str, str] = {
    "source": "qsp_ingest",
    "strategy": "qsp_compute",
    "allocator": "qsp_compute",
    "risk_gatekeeper": "qsp_compute",
    "rnd": "qsp_compute",
    "observability": "qsp_compute",
    "universe": "qsp_compute",
}
DataMode = Literal["simulated", "online", "hybrid", "replay"]
ALL_DATA_MODES: tuple[DataMode, ...] = ("simulated", "online", "hybrid", "replay")
DATA_MODES: tuple[str, ...] = ("simulated", "online", "hybrid", "replay")

_MODULE_ID = re.compile(r"^[a-z][a-z0-9-]{2,47}$")
_SEMVER = re.compile(r"^\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)?$")


# --------------------------------------------------------------------------------------------------
# Capability catalogue (Data Contract v1)
# --------------------------------------------------------------------------------------------------
#
# Every capability declares its Arrow schema, its key (which columns identify one series; ``event_time`` is
# always part of the key on top), what ``event_time`` means and the rule by which a source stamps
# ``knowledge_time``. The data-hub validates against this at the ingest edge, the CLI pins a hash of each
# schema in ``qsp.lock``, and a schema change is a contract change (new capability = minor, changed = major).

DATA_CONTRACT_VERSION = "1.1"

_TS = pa.timestamp("us", tz="UTC")
_BASE = [("symbol", pa.string()), ("event_time", _TS), ("knowledge_time", _TS)]


@dataclass(frozen=True)
class CapabilitySpec:
    schema: pa.Schema
    description: str
    event_time: str  # what the timestamp of a row means
    knowledge_time: str  # how a source stamps when the value became known
    key: tuple[str, ...] = ("symbol",)
    # relative tolerance below which a re-delivered float is the same value (not a revision): providers that
    # recompute values per request in float32 (adjusted prices) jitter in the 7th significant digit
    value_rtol: float = 1e-9


CAPABILITY_SPECS: dict[str, CapabilitySpec] = {
    "crypto.spot.ohlcv": CapabilitySpec(
        pa.schema(
            [
                *_BASE,
                ("open", pa.float64()),
                ("high", pa.float64()),
                ("low", pa.float64()),
                ("close", pa.float64()),
                ("volume", pa.float64()),
            ]
        ),
        "Spot OHLCV bars (interval of the source, e.g. 5 min); volume in base units",
        "bar close",
        "bar close: exchange data is final when the bar closes; open bars are never ingested",
    ),
    "crypto.perp.funding": CapabilitySpec(
        pa.schema([*_BASE, ("funding_rate", pa.float64())]),
        "Funding rate of perpetual futures per funding interval (decimal, 0.0001 = 1 bp)",
        "funding settlement",
        "settlement time",
    ),
    "macro.us.rates": CapabilitySpec(
        pa.schema([*_BASE, ("value", pa.float64())]),  # symbol = series id, e.g. DTB3
        "US risk-free rates, annualised decimal (0.043 = 4.3 %); series DTB3 (FRED) or TBILL13W (US Treasury)",
        "observation date 00:00 UTC",
        "observation date + 1 day (publication lag); revisions: first seen by the platform",
    ),
    "equities.us.ohlcv": CapabilitySpec(
        pa.schema(
            [
                *_BASE,
                ("open", pa.float64()),
                ("high", pa.float64()),
                ("low", pa.float64()),
                ("close", pa.float64()),
                ("adj_close", pa.float64()),
                ("volume", pa.float64()),
            ]
        ),
        "Daily bars of US equities and ETFs; adj_close is split- and dividend-adjusted as of knowledge_time",
        "session close (21:00 UTC upper bound of the NYSE close)",
        "session close; every retroactive change of adj_close (dividends, splits) is a new row, first seen by "
        "the platform",
        value_rtol=1e-6,  # float32 recomputation noise of adjusted prices is ~3e-7; a dividend moves >= 1e-4
    ),
    "equities.us.universe": CapabilitySpec(
        pa.schema(
            [
                *_BASE,
                ("index_id", pa.string()),
                ("member", pa.bool_()),
                ("security", pa.string()),
                ("sector", pa.string()),
                ("article", pa.string()),
            ]
        ),
        "Index membership events: member=true when a symbol joins index_id, false when it leaves",
        "date the membership changed (the listed date added; for removals the first revision without it)",
        "timestamp of the first source revision that shows the change (never before event_time)",
        key=("index_id", "symbol"),
    ),
    "equities.us.factors": CapabilitySpec(
        pa.schema([*_BASE, ("value", pa.float64())]),  # symbol = factor: MKT_RF, SMB, HML, RMW, CMA, RF, MOM
        "Fama-French five factors and momentum, daily returns as decimals",
        "trading day 00:00 UTC",
        "min(trading day + 60 days, fetch time): the library is updated monthly with a lag; revisions of the "
        "CRSP vintage are new rows, first seen by the platform",
    ),
    "alt.attention.pageviews": CapabilitySpec(
        pa.schema([*_BASE, ("article", pa.string()), ("views", pa.int64())]),  # symbol = ticker
        "Daily Wikipedia pageviews (all access, users only) of the article of a company",
        "day 00:00 UTC",
        "day + 36 hours (daily pageview data is published within a day of the day's end)",
    ),
    "equities.global.ohlcv": CapabilitySpec(
        pa.schema(
            [
                *_BASE,
                ("open", pa.float64()),
                ("high", pa.float64()),
                ("low", pa.float64()),
                ("close", pa.float64()),
                ("adj_close", pa.float64()),
                ("volume", pa.float64()),
                ("currency", pa.string()),
            ]
        ),
        "Daily bars of global equities and ETFs in native listing currency with split/dividend-adjusted close",
        "session close (21:00 UTC upper bound)",
        "session close; retroactive adjustments of adj_close become revision rows",
        value_rtol=1e-6,
    ),
    "fx.eur.reference": CapabilitySpec(
        pa.schema([*_BASE, ("rate", pa.float64())]),  # symbol = ISO currency code; units per 1 EUR (ECB convention)
        "ECB FX reference rates: units of foreign currency per 1 EUR",
        "reference date 15:00 UTC (16:00 CET)",
        "publication at 15:00 UTC on reference date",
    ),
    "macro.eu.rates": CapabilitySpec(
        pa.schema([*_BASE, ("value", pa.float64())]),  # symbol = ESTR
        "Euro risk-free rate (€STR), annualised decimal (0.029 = 2.9 %)",
        "observation date 00:00 UTC",
        "observation date + 1 day (ECB publication lag)",
    ),
    "etf.holdings": CapabilitySpec(
        pa.schema(
            [
                *_BASE,
                ("holding_symbol", pa.string()),
                ("holding_isin", pa.string()),
                ("holding_name", pa.string()),
                ("weight", pa.float64()),
                ("sector", pa.string()),
                ("currency", pa.string()),
            ]
        ),
        "ETF constituent holdings and fractional weights (sum ~ 1.0 per ETF snapshot)",
        "as-of holdings date 00:00 UTC",
        "publication date (never before event_time)",
        key=("symbol", "holding_symbol"),
    ),
    "instruments.reference": CapabilitySpec(
        pa.schema(
            [
                *_BASE,
                ("isin", pa.string()),
                ("name", pa.string()),
                ("asset_class", pa.string()),
                ("exchange", pa.string()),
                ("currency", pa.string()),
                ("sector", pa.string()),
                ("industry", pa.string()),
                ("region", pa.string()),
                ("ter", pa.float64()),
            ]
        ),
        "Instrument master metadata: ISIN, asset class, primary listing currency, sector, industry, region, TER",
        "effective date 00:00 UTC",
        "effective date 00:00 UTC (revisions append new rows)",
    ),
    "market.intraday.ohlcv": CapabilitySpec(
        pa.schema(
            [
                *_BASE,
                ("asset_class", pa.string()),
                ("open", pa.float64()),
                ("high", pa.float64()),
                ("low", pa.float64()),
                ("close", pa.float64()),
                ("volume", pa.float64()),
                pa.field("trade_count", pa.int64(), nullable=True),
                pa.field("taker_buy_notional", pa.float64(), nullable=True),
            ]
        ),
        "Intraday 1-minute OHLCV bars partitioned by asset_class (equity, etf, crypto); "
        "optional trade_count and taker_buy_notional remain null when unavailable",
        "bar close (UTC)",
        "strictly after bar close (knowledge_time > event_time); equal or earlier timestamps are quarantined",
        key=("symbol",),
        value_rtol=1e-6,
    ),
    "market.flow.aggregates": CapabilitySpec(
        pa.schema(
            [
                *_BASE,
                ("asset_class", pa.string()),
                ("method", pa.string()),  # measured | estimated | options_premium | simulated
                ("bullish_notional", pa.float64()),
                ("bearish_notional", pa.float64()),
                ("total_notional", pa.float64()),
                ("volume", pa.float64()),
                pa.field("trade_count", pa.int64(), nullable=True),
            ]
        ),
        "Per-ticker order-flow aggregates partitioned by asset_class (equity, etf, crypto, option) "
        "with explicit estimation method per row",
        "window close (UTC)",
        "strictly after window close (knowledge_time > event_time); equal or earlier timestamps are quarantined",
        key=("symbol", "method"),
        value_rtol=1e-6,
    ),
    "market.news.events": CapabilitySpec(
        pa.schema(
            [
                ("news_id", pa.string()),
                ("event_time", _TS),
                ("knowledge_time", _TS),
                ("headline", pa.string()),
                ("summary", pa.string()),
                ("url", pa.string()),
                ("source", pa.string()),
                ("tickers", pa.list_(pa.field("element", pa.string()))),
                ("topics", pa.list_(pa.field("element", pa.string()))),
                ("sentiment", pa.float64()),
                ("scorer", pa.string()),
                ("scorer_version", pa.string()),
            ]
        ),
        "Bitemporal news and catalyst events with deterministic CPU sentiment score in [-1, 1] and topic tags",
        "publisher timestamp (UTC)",
        "platform first-seen timestamp (UTC), never before event_time",
        key=("news_id",),
        value_rtol=0.0,
    ),
}

# Partitioned capabilities: one writer per (capability, partition) and mode.
PARTITIONED_CAPABILITIES: dict[str, tuple[str, tuple[str, ...]]] = {
    "market.intraday.ohlcv": ("asset_class", ("equity", "etf", "crypto")),
    "market.flow.aggregates": ("asset_class", ("equity", "etf", "crypto", "option")),
}

# Capabilities whose schema allows explicit null values in named columns (never coerced to 0).
NULLABLE_COLUMNS: dict[str, frozenset[str]] = {
    "market.intraday.ohlcv": frozenset({"trade_count", "taker_buy_notional"}),
    "market.flow.aggregates": frozenset({"trade_count"}),
}

# Capabilities requiring strictly positive ingest lag (knowledge_time > event_time).
STRICT_LAG_CAPABILITIES: frozenset[str] = frozenset({"market.intraday.ohlcv", "market.flow.aggregates"})

CAPABILITY_SCHEMAS: dict[str, pa.Schema] = {cap: spec.schema for cap, spec in CAPABILITY_SPECS.items()}
CAPABILITY_KEYS: dict[str, tuple[str, ...]] = {cap: spec.key for cap, spec in CAPABILITY_SPECS.items()}
CAPABILITY_RTOL: dict[str, float] = {cap: spec.value_rtol for cap, spec in CAPABILITY_SPECS.items()}

# Capabilities produced by strategies and meta/universe modules; stored outside snapshots.
RESULT_CAPABILITIES = (
    "strategy.returns",
    "strategy.signals",
    "portfolio.target_weights",
    "universe.active_basket",
    "portfolio.proposals",
    "rnd.trials",
)

# Bitemporal datasets served by the data-hub compute listener outside snapshots.
INTERNAL_DATASET_CAPABILITIES = (
    "strategy.returns",
    "portfolio.holdings",
    "universe.active_basket",
    "portfolio.approved_orders",
)

# Planned capabilities (M11+). All M10 market.* and portfolio.approved_orders capabilities are now live.
PLANNED_CAPABILITIES: tuple[str, ...] = ()

KNOWN_CAPABILITIES = (
    frozenset(CAPABILITY_SCHEMAS)
    | frozenset(RESULT_CAPABILITIES)
    | frozenset(INTERNAL_DATASET_CAPABILITIES)
    | frozenset(PLANNED_CAPABILITIES)
)


def schema_fingerprint(capability: str) -> str:
    """Short hash of a capability's schema, pinned in qsp.lock (a change is visible as a contract change)."""
    import hashlib

    return hashlib.sha256(str(CAPABILITY_SCHEMAS[capability]).encode()).hexdigest()[:16]


RETURNS_SCHEMA = pa.schema(
    [
        ("ts", _TS),
        ("gross_return", pa.float64()),  # portfolio return of the bar, before costs
        ("turnover", pa.float64()),  # sum |Δw| traded at the start of the bar
        ("gross_exposure", pa.float64()),
        ("net_exposure", pa.float64()),
    ]
)

# Optional per-bar columns (additive since M3; a module that omits them keeps working):
# * impact_unit: square-root market impact of the bar's trades per sqrt(dollar) of capital (qsp_core.costs), so
#   the compare-engine can price any AUM without re-running the strategy;
# * benchmark_return: return of the strategy's own benchmark (e.g. the equal-weight return of its universe),
#   computed causally from the same snapshot.
RETURNS_OPTIONAL = pa.schema([("impact_unit", pa.float64()), ("benchmark_return", pa.float64())])


def returns_schema(columns: list[str] | tuple[str, ...]) -> pa.Schema:
    """The returns schema for a table that carries the optional columns present in ``columns``."""
    return pa.schema([*RETURNS_SCHEMA, *(f for f in RETURNS_OPTIONAL if f.name in columns)])


SIGNALS_SCHEMA = pa.schema([("ts", _TS), ("symbol", pa.string()), ("weight", pa.float64())])

# The strategy's parameter grid, evaluated in the same run (M3): one gross return and turnover per bar and
# configuration. ``config_id`` keys into ``envelope.params["grid"]``; the data-hub records every configuration in
# the trial ledger and derives walk-forward, CSCV/PBO and the Deflated Sharpe's N and var(SR) from it.
TRIALS_SCHEMA = pa.schema(
    [("ts", _TS), ("config_id", pa.string()), ("gross_return", pa.float64()), ("turnover", pa.float64())]
)

# Daily strategy-return feed served to meta modules (M7 allocator) via GET /v1/datasets/strategy.returns?as_of=...
STRATEGY_RETURNS_DATASET_SCHEMA = pa.schema(
    [
        ("symbol", pa.string()),  # constituent strategy module_id
        ("event_time", _TS),  # max bar close ts in UTC day bucket
        ("knowledge_time", _TS),  # equals event_time (strategy bars are causal at close)
        ("gross_return", pa.float64()),  # sum of per-bar gross_return in bucket (matches compare.py)
        ("turnover", pa.float64()),  # sum of per-bar turnover in bucket
        ("impact_unit", pa.float64()),  # sum of per-bar impact_unit (0.0 if absent)
        ("gross_exposure", pa.float64()),  # mean gross_exposure in bucket
        ("net_exposure", pa.float64()),  # mean net_exposure in bucket
    ]
)

# Bitemporal portfolio holdings (M8): stored outside snapshots (Privacy Invariant 13).
PORTFOLIO_HOLDINGS_DATASET_SCHEMA = pa.schema(
    [
        ("portfolio_id", pa.string()),
        ("symbol", pa.string()),
        ("event_time", _TS),
        ("knowledge_time", _TS),
        ("isin", pa.string()),
        ("name", pa.string()),
        ("asset_class", pa.string()),
        ("status", pa.string()),  # core_hold | tradable | non_tradable
        ("value_eur", pa.float64()),
        ("unrealized_return_pct", pa.float64()),
        ("savings_plan", pa.bool_()),
        ("currency", pa.string()),
        ("sector", pa.string()),
        ("region", pa.string()),
        ("is_private", pa.bool_()),
    ]
)

# Bitemporal active target universe basket (M8): written by universe-selector via POST /v1/results?kind=basket.
ACTIVE_BASKET_DATASET_SCHEMA = pa.schema(
    [
        ("symbol", pa.string()),
        ("event_time", _TS),
        ("knowledge_time", _TS),
        ("active", pa.bool_()),
        ("added_by", pa.string()),
        ("note", pa.string()),
    ]
)

# Bitemporal approved rebalance order checklist (M10): manual execution only, zero broker connectivity.
PORTFOLIO_APPROVED_ORDERS_SCHEMA = pa.schema(
    [
        ("approval_id", pa.string()),
        ("portfolio_id", pa.string()),
        ("method", pa.string()),
        ("symbol", pa.string()),
        ("event_time", _TS),
        ("knowledge_time", _TS),
        ("asset_class", pa.string()),
        ("action", pa.string()),
        ("current_eur", pa.float64()),
        ("target_eur", pa.float64()),
        ("delta_eur", pa.float64()),
        ("estimated_fee_eur", pa.float64()),
        ("status", pa.string()),
        ("is_private", pa.bool_()),
    ]
)

# R&D Alpha Lab trial ledger records (M9): every LLM candidate attempt, including rejected ones.
RND_TRIALS_SCHEMA = pa.schema(
    [
        ("experiment_id", pa.string()),
        ("attempt", pa.int32()),
        ("candidate_id", pa.string()),
        ("ts", _TS),
        ("llm_model", pa.string()),
        ("prompt_sha256", pa.string()),
        ("response_sha256", pa.string()),
        ("code_sha256", pa.string()),
        ("outcome", pa.string()),  # rejected_ast | rejected_sandbox | timeout | lookahead | below_bar | staged
        ("reason", pa.string()),
        ("in_sample_sharpe", pa.float64()),  # annualised excess Sharpe (display)
        ("in_sample_sharpe_period", pa.float64()),  # per-period excess Sharpe (DSR / TrialLedger input)
        ("in_sample_dsr", pa.float64()),
        ("breakeven_bps", pa.float64()),
        ("ann_turnover", pa.float64()),
        ("n_obs", pa.int32()),
        ("tokens_in", pa.int32()),
        ("tokens_out", pa.int32()),
        ("latency_ms", pa.float64()),
        ("staged_module_id", pa.string()),
    ]
)


# --------------------------------------------------------------------------------------------------
# Manifest
# --------------------------------------------------------------------------------------------------


class Endpoints(BaseModel):
    model_config = ConfigDict(extra="forbid")
    health: str = "/health"
    manifest: str | None = "/manifest"  # None: served by the lease-agent on behalf of a foreign image
    metrics: str = "/metrics"
    run: str | None = None
    refresh: str | None = None
    check: str | None = None  # risk_gatekeeper
    experiments: str | None = None  # rnd
    screen: str | None = None  # universe
    basket: str | None = None  # universe
    propose: str | None = None  # portfolio-optimizer


class Resources(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cpus: float = Field(default=0.5, gt=0, le=8)
    memory: str = "384m"


class UiHints(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: str
    color: str = Field("#5b8def", pattern=r"^#[0-9a-fA-F]{6}$")
    panels: list[str] = Field(default_factory=list)


class TopologyContainer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(pattern=r"^[a-z][a-z0-9-]{2,62}$")
    role: Literal["main", "sidecar", "sandbox", "storage"] = "main"
    networks: list[NetworkName] = Field(default_factory=list)


class Topology(BaseModel):
    """Declared part of the topology block. Upstream/downstream, observed zone and probe status are added by
    the control-plane when it serves the manifest – a module never self-reports them."""

    model_config = ConfigDict(extra="forbid")
    compose_project: str = Field(pattern=r"^qsp-mod-[a-z][a-z0-9-]{2,47}$")
    networks: list[NetworkName] = Field(min_length=1)
    containers: list[TopologyContainer] = Field(default_factory=list)

    @field_validator("networks")
    @classmethod
    def _unique(cls, v: list[str]) -> list[str]:
        if len(set(v)) != len(v):
            raise ValueError("networks must be unique")
        return v


_EGRESS_HOST = re.compile(r"^(\*\.)?([a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}$")


class Egress(BaseModel):
    """Internet hosts a module may contact (1.2). Exact host names; ``*.example.org`` matches subdomains only.
    No schemes, ports, paths or IP literals: the list names services, not addresses."""

    model_config = ConfigDict(extra="forbid")
    allow: list[str] = Field(min_length=1, max_length=32)

    @field_validator("allow")
    @classmethod
    def _hosts(cls, v: list[str]) -> list[str]:
        bad = [h for h in v if not _EGRESS_HOST.match(h)]
        if bad:
            raise ValueError(f"egress.allow takes lowercase host names (optionally '*.' + domain), got {bad}")
        if len(set(v)) != len(v):
            raise ValueError("egress.allow must be unique")
        return v


def egress_allows(allow: list[str] | tuple[str, ...], host: str) -> bool:
    """True if ``host`` is in the allowlist (exact match, or a subdomain of a ``*.`` entry)."""
    host = host.lower().rstrip(".")
    for entry in allow:
        if entry.startswith("*."):
            if host.endswith(entry[1:]) and host != entry[2:]:
                return True
        elif host == entry:
            return True
    return False


class Lineage(BaseModel):
    """Where a generated strategy came from (rnd-alpha-lab, PLAN 3.10)."""

    model_config = ConfigDict(extra="forbid")
    generator: str
    experiment_id: str
    attempt: int = Field(ge=1)
    llm_model: str
    train_cutoff_as_of: datetime
    code_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    prompt_sha256: str | None = None
    cumulative_trials_n: int | None = None
    generation: int = 0
    evolution_mode: str = "from_scratch"
    parent_ids: list[str] = Field(default_factory=list)


class ModuleManifest(BaseModel):
    """``module.manifest.json`` – what a module is, needs and offers."""

    model_config = ConfigDict(extra="forbid")

    module_id: str
    kind: ModuleKind
    version: str
    contract: str = CONTRACT_VERSION
    description: str = ""
    capabilities_required: list[str] = Field(default_factory=list)
    capabilities_provided: list[str] = Field(default_factory=list)
    partitions_provided: dict[str, list[str]] = Field(
        default_factory=dict,
        description="Optional per-capability partition list for partitioned capabilities (e.g. asset_class).",
    )
    data_modes: list[DataMode] = Field(
        default_factory=lambda: list(ALL_DATA_MODES),
        description="Data modes in which a source can serve its capabilities, or in which a strategy is scheduled.",
    )
    trials: int = Field(default=1, ge=1, description="Strategy variants evaluated during research (DSR input).")
    port: int = 8080
    endpoints: Endpoints = Field(default_factory=Endpoints)
    resources: Resources = Field(default_factory=Resources)
    ui: UiHints
    topology: Topology | None = None  # 1.1; mandatory for modules in the repository (conformance suite)
    lineage: Lineage | None = None  # 1.1; generated strategies only
    egress: Egress | None = None  # 1.2; mandatory for repository modules on qsp_egress (conformance suite)

    @field_validator("module_id")
    @classmethod
    def _module_id(cls, v: str) -> str:
        if not _MODULE_ID.match(v):
            raise ValueError("module_id must match ^[a-z][a-z0-9-]{2,47}$")
        return v

    @field_validator("version")
    @classmethod
    def _semver(cls, v: str) -> str:
        if not _SEMVER.match(v):
            raise ValueError("version must be SemVer (MAJOR.MINOR.PATCH)")
        return v

    @field_validator("contract")
    @classmethod
    def _contract(cls, v: str) -> str:
        if not is_contract_compatible(v):
            raise ValueError(f"contract {v} is incompatible with platform contract {CONTRACT_VERSION}")
        return v

    @field_validator("capabilities_required", "capabilities_provided")
    @classmethod
    def _caps(cls, v: list[str]) -> list[str]:
        unknown = [c for c in v if c not in KNOWN_CAPABILITIES]
        if unknown:
            raise ValueError(f"unknown capabilities: {unknown}")
        return v

    @model_validator(mode="after")
    def _topology(self) -> ModuleManifest:
        t = self.topology
        if self.partitions_provided:
            for cap, parts in self.partitions_provided.items():
                if cap not in self.capabilities_provided:
                    raise ValueError(f"partitions_provided references {cap!r} not in capabilities_provided")
                if cap in PARTITIONED_CAPABILITIES:
                    _, allowed = PARTITIONED_CAPABILITIES[cap]
                    bad = [p for p in parts if p not in allowed]
                    if bad or not parts:
                        raise ValueError(
                            f"partitions_provided[{cap!r}] must be a non-empty subset of {allowed}, got {parts}"
                        )
        if self.egress is not None and self.kind not in ("source", "rnd"):
            raise ValueError(f"a {self.kind} module has no internet access, egress.allow makes no sense")
        if t is None:
            return self
        if self.egress is not None and "qsp_egress" not in t.networks:
            raise ValueError("egress.allow requires qsp_egress in topology.networks")
        if t.compose_project != f"qsp-mod-{self.module_id}":
            raise ValueError(f"topology.compose_project must be qsp-mod-{self.module_id}")
        forbidden = set(t.networks) - ALLOWED_NETWORKS[self.kind]
        if forbidden:
            raise ValueError(f"a {self.kind} module may not join {sorted(forbidden)} (zero-trust zoning)")
        if HOME_ZONE[self.kind] not in t.networks:
            raise ValueError(f"a {self.kind} module must join {HOME_ZONE[self.kind]}")
        for c in t.containers:
            extra = set(c.networks) - set(t.networks)
            if extra:
                raise ValueError(f"container {c.name} joins {sorted(extra)} outside topology.networks")
            if c.role == "sandbox" and c.networks:
                raise ValueError(f"sandbox container {c.name} must have no network")
        return self


def is_contract_compatible(module_contract: str) -> bool:
    """Same major version and module minor <= platform minor (minor versions are additive)."""
    try:
        m_major, m_minor = (int(x) for x in module_contract.split(".")[:2])
        p_major, p_minor = (int(x) for x in CONTRACT_VERSION.split(".")[:2])
    except ValueError:
        return False
    return m_major == p_major and m_minor <= p_minor


# --------------------------------------------------------------------------------------------------
# Provenance
# --------------------------------------------------------------------------------------------------


class ProvenanceEnvelope(BaseModel):
    """Attached to every snapshot, signal, return series and KPI."""

    model_config = ConfigDict(extra="forbid")

    module_id: str
    module_version: str
    data_mode: DataMode
    snapshot_hash: str
    rng_seed: int | None
    as_of: datetime
    run_id: str
    created_at: datetime
    trials: int = 1
    params: dict[str, Any] = Field(default_factory=dict)
    module_kind: str | None = None


class RunRequest(BaseModel):
    """Sent by the control-plane scheduler to ``POST /v1/run`` of a strategy."""

    run_id: str
    snapshot_hash: str
    data_mode: DataMode
    as_of: datetime
    rng_seed: int | None = None
    params: dict[str, Any] = Field(default_factory=dict)


class RefreshRequest(BaseModel):
    """Sent by the scheduler to ``POST /v1/refresh`` of a source."""

    run_id: str
    data_mode: DataMode
    rng_seed: int | None = None
    capabilities: list[str] | None = None
