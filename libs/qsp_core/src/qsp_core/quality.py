"""Data Contract v1 validation, shared by the data-hub's ingest edge and every source's offline tests.

Bad rows are split off with a reason and quarantined: they never reach a snapshot, the snapshot manifest counts
them. A whole batch is rejected only when it cannot be cast to the contract schema at all.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from .contract import CAPABILITY_KEYS, CAPABILITY_SCHEMAS, NULLABLE_COLUMNS, STRICT_LAG_CAPABILITIES

NAIVE_TS = pa.timestamp("us")


class SchemaError(ValueError):
    pass


def storage_schema(capability: str) -> pa.Schema:
    """Internal storage uses naive UTC timestamps (no timezone database needed in the query engine)."""
    schema = CAPABILITY_SCHEMAS[capability]
    return pa.schema([pa.field(f.name, NAIVE_TS if pa.types.is_timestamp(f.type) else f.type) for f in schema])


def to_storage(capability: str, table: pa.Table) -> pa.Table:
    schema = CAPABILITY_SCHEMAS[capability]
    missing = [f.name for f in schema if f.name not in table.column_names]
    if missing:
        raise SchemaError(f"{capability}: missing columns {missing}")
    try:
        table = table.select([f.name for f in schema]).cast(schema)
    except (pa.ArrowInvalid, pa.ArrowNotImplementedError) as exc:
        raise SchemaError(f"{capability}: cannot cast to contract schema: {exc}") from exc
    cols = []
    for f in schema:
        col = table.column(f.name)
        if pa.types.is_timestamp(f.type):
            col = col.cast(pa.timestamp("us", tz="UTC")).cast(NAIVE_TS)  # value-preserving: UTC wall clock
        cols.append(col)
    return pa.Table.from_arrays(cols, schema=storage_schema(capability))


Flag = Callable[[pd.Series, str], None]


def _bars(df: pd.DataFrame, flag: Flag) -> None:
    flag(df["high"] < df[["open", "close"]].max(axis=1), "high_below_body")
    flag(df["low"] > df[["open", "close"]].min(axis=1), "low_above_body")
    flag((df[["open", "high", "low", "close"]] <= 0).any(axis=1), "non_positive_price")
    flag(df["volume"] < 0, "negative_volume")


def _equity_bars(df: pd.DataFrame, flag: Flag) -> None:
    _bars(df, flag)
    flag(df["adj_close"] <= 0, "non_positive_price")


def _global_equity_bars(df: pd.DataFrame, flag: Flag) -> None:
    _equity_bars(df, flag)
    flag(df["currency"] == "", "empty_currency")


def _intraday_ohlcv(df: pd.DataFrame, flag: Flag) -> None:
    _bars(df, flag)
    flag(~df["asset_class"].isin(["equity", "etf", "crypto"]), "invalid_asset_class")
    flag(df["trade_count"].notna() & (df["trade_count"] < 0), "negative_trade_count")
    flag(df["taker_buy_notional"].notna() & (df["taker_buy_notional"] < 0), "negative_notional")


def _flow_aggregates(df: pd.DataFrame, flag: Flag) -> None:
    flag(~df["asset_class"].isin(["equity", "etf", "crypto", "option"]), "invalid_asset_class")
    flag(~df["method"].isin(["measured", "estimated", "options_premium", "simulated"]), "invalid_flow_method")
    flag(
        (df["bullish_notional"] < 0) | (df["bearish_notional"] < 0) | (df["total_notional"] < 0) | (df["volume"] < 0),
        "negative_flow",
    )
    flag(
        (df["bullish_notional"] + df["bearish_notional"]) > (df["total_notional"] * (1.0 + 1e-6) + 1e-9),
        "flow_sum_exceeds_total",
    )
    flag(df["trade_count"].notna() & (df["trade_count"] < 0), "negative_trade_count")


def _news_events(df: pd.DataFrame, flag: Flag) -> None:
    for col in ("news_id", "headline", "source", "scorer", "scorer_version"):
        flag(df[col].astype(str).str.strip() == "", "empty_required_text")
    flag((df["sentiment"] < -1.0) | (df["sentiment"] > 1.0), "sentiment_out_of_range")


# Value rules per capability (on top of nulls, knowledge-before-event, duplicates and monotonic knowledge).
RULES: dict[str, Callable[[pd.DataFrame, Flag], None]] = {
    "crypto.spot.ohlcv": _bars,
    "crypto.perp.funding": lambda df, flag: flag(df["funding_rate"].abs() > 0.01, "implausible_funding"),
    "macro.us.rates": lambda df, flag: flag((df["value"] < -0.05) | (df["value"] > 0.25), "implausible_rate"),
    "equities.us.ohlcv": _equity_bars,
    "equities.us.universe": lambda df, flag: flag(df["index_id"] == "", "empty_index_id"),
    "equities.us.factors": lambda df, flag: flag(df["value"].abs() > 0.5, "implausible_factor_return"),
    "alt.attention.pageviews": lambda df, flag: flag(df["views"] < 0, "negative_views"),
    "equities.global.ohlcv": _global_equity_bars,
    "fx.eur.reference": lambda df, flag: flag(df["rate"] <= 0, "non_positive_fx_rate"),
    "macro.eu.rates": lambda df, flag: flag((df["value"] < -0.05) | (df["value"] > 0.25), "implausible_rate"),
    "etf.holdings": lambda df, flag: flag(
        (df["weight"] < 0) | (df["weight"] > 1.0) | (df["holding_symbol"] == ""), "invalid_holding"
    ),
    "instruments.reference": lambda df, flag: flag(
        (~df["asset_class"].isin(["equity", "etf", "crypto"])) | (df["ter"] < 0) | (df["ter"] > 0.15),
        "invalid_instrument",
    ),
    "market.intraday.ohlcv": _intraday_ohlcv,
    "market.flow.aggregates": _flow_aggregates,
    "market.news.events": _news_events,
}


def validate(capability: str, table: pa.Table) -> tuple[pa.Table, pa.Table]:
    """Split a batch into (valid rows, quarantined rows with a ``reason`` column)."""
    table = to_storage(capability, table)
    df = table.to_pandas()
    reasons = pd.Series("", index=df.index, dtype=object)
    key = list(CAPABILITY_KEYS[capability])

    def flag(mask: pd.Series | np.ndarray, why: str) -> None:
        mask = pd.Series(mask, index=df.index).fillna(False).astype(bool)
        reasons[mask] = reasons[mask].where(reasons[mask] == "", reasons[mask] + ";") + why

    nullable = NULLABLE_COLUMNS.get(capability, frozenset())
    req_cols = [c for c in df.columns if c not in nullable]
    flag(df[req_cols].isna().any(axis=1), "null_value")
    if capability in STRICT_LAG_CAPABILITIES:
        flag(df["knowledge_time"] <= df["event_time"], "knowledge_not_after_bar_close")
    else:
        flag(df["knowledge_time"] < df["event_time"], "knowledge_before_event")
    RULES[capability](df, flag)
    flag(df.duplicated([*key, "event_time", "knowledge_time"], keep="first"), "duplicate")

    # bitemporal monotonicity: a later event cannot have been first known before an earlier one
    ok = df[reasons == ""].sort_values([*key, "event_time", "knowledge_time"])
    first = ok.drop_duplicates([*key, "event_time"], keep="first")
    running_max = first.groupby(key)["knowledge_time"].cummax()
    late = first.index[first["knowledge_time"] < running_max]
    flag(df.index.isin(late), "non_monotonic_knowledge")

    bad_arr = pa.array((reasons != "").to_numpy(), type=pa.bool_())
    valid = table.filter(pc.invert(bad_arr))
    quarantine_tbl = table.filter(bad_arr)
    if quarantine_tbl.num_rows:
        quarantine_tbl = quarantine_tbl.append_column(
            "reason", pa.array(reasons[reasons != ""].astype(str).tolist(), type=pa.string())
        )
    else:
        quarantine_tbl = quarantine_tbl.append_column("reason", pa.array([], type=pa.string()))
    return canonical(capability, valid), quarantine_tbl


def canonical(capability: str, table: pa.Table) -> pa.Table:
    """Deterministic row order so equal content always hashes equally."""
    if table.num_rows <= 1:
        return table
    key = [*CAPABILITY_KEYS[capability], "event_time", "knowledge_time"]
    idx = pc.sort_indices(table, sort_keys=[(c, "ascending") for c in key])
    return table.take(idx)
