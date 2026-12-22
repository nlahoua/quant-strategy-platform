"""Lease registry: TTL, heartbeats, conflicts, re-registration, events."""

import pytest
from control_plane.registry import LeaseConflict, Registry
from qsp_core.contract import ModuleManifest


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def manifest(mid="strat-x"):
    return ModuleManifest.model_validate(
        {
            "module_id": mid,
            "kind": "strategy",
            "version": "1.2.3",
            "capabilities_required": ["crypto.spot.ohlcv"],
            "ui": {"label": "X"},
        }
    )


def test_ttl_expiry_and_heartbeat():
    clock = Clock()
    events = []
    reg = Registry(ttl=15, heartbeat=5, clock=clock)
    reg.subscribe(lambda e, lease: events.append((e, lease.module_id)))
    lease = reg.register(manifest(), "inst-1")
    clock.t = 10
    assert reg.heartbeat_lease(lease.lease_id, lease.lease_token)
    clock.t = 24
    assert reg.reap() == []
    clock.t = 25.1
    assert [x.module_id for x in reg.reap()] == ["strat-x"]
    assert events == [("module_added", "strat-x"), ("module_expired", "strat-x")]


def test_token_required_and_conflicts():
    clock = Clock()
    reg = Registry(clock=clock)
    lease = reg.register(manifest(), "inst-1")
    assert reg.heartbeat_lease(lease.lease_id, "wrong") is None
    with pytest.raises(LeaseConflict):
        reg.register(manifest(), "inst-2")  # live instance holds the id
    clock.t = 11  # > 2 heartbeats silent: a restarted container may take over
    assert reg.register(manifest(), "inst-2").instance_id == "inst-2"
    assert reg.verify("strat-x", reg.get("strat-x").lease_token)
    assert not reg.verify("strat-x", lease.lease_token)


def test_contract_validation():
    with pytest.raises(ValueError):
        ModuleManifest.model_validate({"module_id": "X", "kind": "strategy", "version": "1", "ui": {"label": "x"}})
    with pytest.raises(ValueError):
        ModuleManifest.model_validate(
            {"module_id": "strat-y", "kind": "strategy", "version": "1.0.0", "contract": "2.0", "ui": {"label": "x"}}
        )
