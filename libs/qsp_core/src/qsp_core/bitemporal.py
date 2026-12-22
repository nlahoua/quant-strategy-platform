"""Bitemporal point-in-time views – the second causality barrier.

Every row carries ``event_time`` (when the market event happened) and ``knowledge_time`` (from when this
value or revision was known). Revisions are new rows, never overwrites.

Barrier 1 lives in the data-hub: it only serves rows with ``event_time <= as_of AND knowledge_time <= as_of``.
Barrier 2 is :class:`PointInTimeView`: inside a backtest, every decision time ``t`` may only see rows with
``knowledge_time <= t``. Asking for anything later raises :class:`LookAheadError`.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd


class LookAheadError(RuntimeError):
    """Raised when code asks for information that was not known at the requested time."""


def latest_as_of(df: pd.DataFrame, as_of: pd.Timestamp, keys: Sequence[str] = ("symbol",)) -> pd.DataFrame:
    """Reference implementation of the as-of read: latest known revision per (keys, event_time)."""
    known = df[(df["event_time"] <= as_of) & (df["knowledge_time"] <= as_of)]
    known = known.sort_values([*keys, "event_time", "knowledge_time"], kind="stable")
    return known.drop_duplicates([*keys, "event_time"], keep="last").reset_index(drop=True)


class PointInTimeView:
    """Immutable bitemporal view over one capability, bounded by ``as_of``."""

    def __init__(self, df: pd.DataFrame, as_of: pd.Timestamp, keys: Sequence[str] = ("symbol",)) -> None:
        self.keys = list(keys)
        self.as_of = pd.Timestamp(as_of)
        self._panels: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
        if df.empty:
            self._first = df.copy()
            self._revisions = df.copy()
            return
        if (df["knowledge_time"] < df["event_time"]).any():
            raise ValueError("knowledge_time < event_time violates the data contract")
        if df["knowledge_time"].max() > self.as_of or df["event_time"].max() > self.as_of:
            raise LookAheadError("view received rows that were not known at as_of (barrier 1 breached)")
        df = df.sort_values([*self.keys, "event_time", "knowledge_time"], kind="stable")
        first_mask = ~df.duplicated([*self.keys, "event_time"], keep="first")
        self._first = df[first_mask].reset_index(drop=True)
        self._revisions = df[~first_mask].reset_index(drop=True)

    # ------------------------------------------------------------------------------------------
    def _guard(self, t: pd.Timestamp) -> pd.Timestamp:
        t = pd.Timestamp(t)
        if t > self.as_of:
            raise LookAheadError(f"requested t={t} beyond as_of={self.as_of}")
        return t

    def frame_as_of(self, t: pd.Timestamp) -> pd.DataFrame:
        """Exact vintage at ``t``: latest revision per (keys, event_time) with knowledge_time <= t."""
        t = self._guard(t)
        base = self._first[self._first["knowledge_time"] <= t]
        revs = self._revisions[self._revisions["knowledge_time"] <= t]
        if revs.empty:
            return base.reset_index(drop=True)
        merged = pd.concat([base, revs], ignore_index=True)
        merged = merged.sort_values([*self.keys, "event_time", "knowledge_time"], kind="stable")
        return merged.drop_duplicates([*self.keys, "event_time"], keep="last").reset_index(drop=True)

    def first_release(self) -> pd.DataFrame:
        """Real-time vintage: each value as first published. Causal for decisions at its knowledge_time."""
        return self._first.copy()

    def latest(self) -> pd.DataFrame:
        """Best estimate at as_of (all revisions known by then). Used for P&L marking, never for signals."""
        return self.frame_as_of(self.as_of)

    def revisions(self) -> pd.DataFrame:
        return self._revisions.copy()

    def panel_as_of(self, column: str, t: pd.Timestamp) -> pd.DataFrame:
        """Wide frame (index event_time, one column per key) of ``column`` exactly as known at ``t``.

        Fast path for backtests: the first-release panel is built once; revisions known by ``t`` are
        patched in. Equivalent to pivoting :meth:`frame_as_of` (property-tested).
        """
        t = self._guard(t)
        if len(self.keys) != 1:
            raise ValueError("panel_as_of() needs exactly one key column")
        key = self.keys[0]
        if column not in self._panels:
            values = self._first.pivot(index="event_time", columns=key, values=column).sort_index()
            known = self._first.pivot(index="event_time", columns=key, values="knowledge_time").sort_index()
            self._panels[column] = (values, known)
        values, known = self._panels[column]
        upto = values.index <= t
        panel = values[upto].where(known[upto] <= t)
        revs = self._revisions[self._revisions["knowledge_time"] <= t]
        if not revs.empty:
            panel = panel.copy()
            for row in revs.sort_values("knowledge_time").itertuples(index=False):
                panel.loc[row.event_time, getattr(row, key)] = getattr(row, column)
        return panel

    def panel(self, column: str, vintage: str = "first_release") -> pd.DataFrame:
        """Wide frame (index event_time, one column per key) of a value column for a given vintage."""
        frame = self.first_release() if vintage == "first_release" else self.latest()
        if len(self.keys) != 1:
            raise ValueError("panel() needs exactly one key column")
        return frame.pivot(index="event_time", columns=self.keys[0], values=column).sort_index()
