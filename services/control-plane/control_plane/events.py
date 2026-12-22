"""In-process event bus fanned out to Server-Sent-Events subscribers (workbench, CLI, tests)."""

from __future__ import annotations

import asyncio
import itertools
import json
from collections import deque
from datetime import UTC, datetime
from typing import Any


class EventBus:
    def __init__(self, history: int = 200) -> None:
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self._ids = itertools.count(1)
        self.history: deque[dict[str, Any]] = deque(maxlen=history)
        self._loop: asyncio.AbstractEventLoop | None = None

    def bind(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def publish(self, event: str, data: dict[str, Any]) -> None:
        """Thread-safe: may be called from worker threads and from the event loop."""
        item = {"id": next(self._ids), "event": event, "ts": datetime.now(UTC).isoformat(), "data": data}
        self.history.append(item)
        if self._loop is None:
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is self._loop:
            self._fanout(item)
        else:
            self._loop.call_soon_threadsafe(self._fanout, item)

    def _fanout(self, item: dict[str, Any]) -> None:
        for q in list(self._subscribers):
            if q.full():
                q.get_nowait()  # slow consumer: drop the oldest event rather than block the platform
            q.put_nowait(item)

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=500)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        self._subscribers.discard(q)


def sse(item: dict[str, Any]) -> str:
    return f"id: {item['id']}\nevent: {item['event']}\ndata: {json.dumps(item, default=str)}\n\n"
