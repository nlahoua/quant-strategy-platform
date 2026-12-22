"""Lease registry: the platform's single source of truth about which modules are alive.

Zero-socket discovery: modules announce themselves; nothing inspects Docker. A lease lives ``ttl`` seconds
after the last heartbeat. The registry is deliberately volatile – after a control-plane restart it is
rebuilt within one heartbeat interval from re-registrations.
"""

from __future__ import annotations

import secrets
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from qsp_core.contract import ModuleManifest


class LeaseConflict(Exception):
    """Another live instance already holds this module_id."""


@dataclass
class Lease:
    manifest: ModuleManifest
    instance_id: str
    lease_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    lease_token: str = field(default_factory=lambda: secrets.token_urlsafe(32))
    registered_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    last_heartbeat: float = field(default_factory=time.monotonic)
    heartbeats: int = 0
    # observed by the control-plane, never self-reported
    source_ip: str | None = None
    observed_zone: str | None = None
    # platform-defined isolation probes handed out with the lease, and the latest report
    probes: list[dict[str, Any]] = field(default_factory=list)
    probe_report: dict[str, Any] | None = None
    conformance: dict[str, Any] = field(default_factory=lambda: {"status": "pending"})
    read_ceiling: datetime | None = None  # hold-out barrier for this lease's data reads (rnd modules)

    @property
    def module_id(self) -> str:
        return self.manifest.module_id

    @property
    def address(self) -> str:
        # the hostname is the module_id by contract (compose service name), never self-reported
        return f"{self.manifest.module_id}:{self.manifest.port}"

    def public(self, ttl: float, now: float) -> dict[str, Any]:
        m = self.manifest
        return {
            "module_id": m.module_id,
            "kind": m.kind,
            "version": m.version,
            "contract": m.contract,
            "description": m.description,
            "capabilities_required": m.capabilities_required,
            "capabilities_provided": m.capabilities_provided,
            "data_modes": m.data_modes,
            "trials": m.trials,
            "address": self.address,
            "ui": m.ui.model_dump(),
            "resources": m.resources.model_dump(),
            "lease_id": self.lease_id,
            "registered_at": self.registered_at.isoformat(),
            "heartbeats": self.heartbeats,
            "ttl_remaining": round(max(0.0, ttl - (now - self.last_heartbeat)), 2),
            "ttl_seconds": ttl,
            "observed_zone": self.observed_zone,
            "read_ceiling": self.read_ceiling.isoformat() if self.read_ceiling else None,
        }


Listener = Callable[[str, Lease], None]


class Registry:
    def __init__(self, ttl: float = 15.0, heartbeat: float = 5.0, clock: Callable[[], float] = time.monotonic):
        self.ttl = ttl
        self.heartbeat = heartbeat
        self.clock = clock
        self._by_id: dict[str, Lease] = {}
        self._lock = threading.RLock()
        self._listeners: list[Listener] = []
        self.expirations = 0

    def subscribe(self, fn: Listener) -> None:
        self._listeners.append(fn)

    def _emit(self, event: str, lease: Lease) -> None:
        for fn in self._listeners:
            fn(event, lease)

    # ------------------------------------------------------------------------------------------
    def register(
        self,
        manifest: ModuleManifest,
        instance_id: str,
        source_ip: str | None = None,
        observed_zone: str | None = None,
        probes: list[dict[str, Any]] | None = None,
        read_ceiling: datetime | None = None,
    ) -> Lease:
        with self._lock:
            now = self.clock()
            current = self._by_id.get(manifest.module_id)
            replaced = False
            if current is not None:
                stale = now - current.last_heartbeat > 2 * self.heartbeat
                if current.instance_id != instance_id and not stale:
                    raise LeaseConflict(f"module_id {manifest.module_id} is held by a live instance")
                replaced = True
            lease = Lease(
                manifest=manifest,
                instance_id=instance_id,
                last_heartbeat=now,
                source_ip=source_ip,
                observed_zone=observed_zone,
                probes=probes or [],
                read_ceiling=read_ceiling,
            )
            self._by_id[manifest.module_id] = lease
        self._emit("module_changed" if replaced else "module_added", lease)
        return lease

    def _find(self, lease_id: str, token: str | None) -> Lease | None:
        for lease in self._by_id.values():
            if lease.lease_id == lease_id and token is not None and secrets.compare_digest(lease.lease_token, token):
                return lease
        return None

    def heartbeat_lease(self, lease_id: str, token: str | None) -> Lease | None:
        with self._lock:
            lease = self._find(lease_id, token)
            if lease is not None:
                lease.last_heartbeat = self.clock()
                lease.heartbeats += 1
            return lease

    def unregister(self, lease_id: str, token: str | None) -> Lease | None:
        with self._lock:
            lease = self._find(lease_id, token)
            if lease is not None:
                del self._by_id[lease.module_id]
        if lease is not None:
            self._emit("module_removed", lease)
        return lease

    def reap(self) -> list[Lease]:
        with self._lock:
            now = self.clock()
            dead = [lease for lease in self._by_id.values() if now - lease.last_heartbeat > self.ttl]
            for lease in dead:
                del self._by_id[lease.module_id]
                self.expirations += 1
        for lease in dead:
            self._emit("module_expired", lease)
        return dead

    # ------------------------------------------------------------------------------------------
    def get(self, module_id: str) -> Lease | None:
        return self._by_id.get(module_id)

    def leases(self) -> list[Lease]:
        with self._lock:
            return sorted(self._by_id.values(), key=lambda lease: (lease.manifest.kind, lease.module_id))

    def by_token(self, token: str | None) -> Lease | None:
        if token is None:
            return None
        with self._lock:
            for lease in self._by_id.values():
                if secrets.compare_digest(lease.lease_token, token):
                    return lease
        return None

    def verify(self, module_id: str, token: str | None) -> bool:
        lease = self._by_id.get(module_id)
        return lease is not None and token is not None and secrets.compare_digest(lease.lease_token, token)

    def public(self) -> list[dict[str, Any]]:
        now = self.clock()
        return [lease.public(self.ttl, now) for lease in self.leases()]
