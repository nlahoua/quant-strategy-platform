"""control-plane: observed zones, platform-defined probes, violations, HTTP-SD for ingest modules, read ceilings,
the topology map and the shadow-container report."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

ADMIN = {"Authorization": "Bearer test-admin-token"}


@pytest.fixture(scope="module")
def cp():
    from control_plane import main

    return main


def manifest(mid: str, kind: str = "strategy", nets=None, **kw) -> dict:
    nets = nets or (["qsp_ingest"] if kind == "source" else ["qsp_compute"])
    return {
        "module_id": mid,
        "kind": kind,
        "version": "0.1.0",
        "contract": "1.1",
        "ui": {"label": mid},
        "topology": {"compose_project": f"qsp-mod-{mid}", "networks": nets},
        **kw,
    }


def client(cp, ip: str) -> TestClient:
    return TestClient(cp.app, client=(ip, 40000))


def register(cp, mid: str, ip: str, **kw) -> dict:
    r = client(cp, ip).post("/v1/register", json={"manifest": manifest(mid, **kw), "instance_id": f"{mid}-1"})
    assert r.status_code == 201, r.text
    return r.json()


def test_zone_mapping(cp):
    from control_plane.topology import zone_of

    assert zone_of("10.230.10.42") == "qsp_compute"
    assert zone_of("10.230.20.7") == "qsp_ingest"
    assert zone_of("10.230.40.3") == "qsp_egress"
    assert zone_of("192.168.1.1") is None and zone_of("testclient") is None


def test_probes_are_defined_by_the_platform(cp):
    lease = register(cp, "strat-zone-a", "10.230.10.50")
    assert lease["observed_zone"] == "qsp_compute"
    by_name = {p["name"]: p for p in lease["probes"]}
    assert by_name["data-hub compute API"]["expect"] == "reachable"  # positive control
    assert by_name["data-hub ingest listener"]["expect"] == "blocked"
    assert by_name["internet"]["expect"] == "blocked"
    src = register(cp, "src-zone-a", "10.230.20.50", kind="source", capabilities_provided=["macro.us.rates"])
    names = {p["name"]: p["expect"] for p in src["probes"]}
    assert names["data-hub ingest listener"] == "reachable" and names["gateway"] == "blocked"


def test_zone_mismatch_is_a_violation(cp):
    before = len([e for e in cp.bus.history if e["event"] == "isolation_violation"])
    register(cp, "strat-zone-b", "10.230.20.60")  # a strategy registering from the ingest zone
    events = [e for e in cp.bus.history if e["event"] == "isolation_violation"]
    assert len(events) == before + 1 and events[-1]["data"]["reason"] == "zone_mismatch"
    topo = TestClient(cp.app).get("/v1/topology").json()
    mod = next(m for m in topo["modules"] if m["module_id"] == "strat-zone-b")
    assert mod["topology"]["zone_ok"] is False and topo["summary"]["zone_mismatches"] >= 1


def test_red_probe_report_raises_one_violation(cp):
    lease = register(cp, "strat-zone-c", "10.230.10.61")
    c = client(cp, "10.230.10.61")
    auth = {"Authorization": f"Bearer {lease['lease_token']}"}
    red = {"status": "red", "results": [{"name": "internet", "ok": False}]}
    n0 = len([e for e in cp.bus.history if e["event"] == "isolation_violation"])
    for _ in range(3):  # repeated red reports: one event (on transition), not one per heartbeat
        assert (
            c.post("/v1/heartbeat", json={"lease_id": lease["lease_id"], "probes": red}, headers=auth).status_code
            == 200
        )
    assert len([e for e in cp.bus.history if e["event"] == "isolation_violation"]) == n0 + 1
    mod = next(m for m in TestClient(cp.app).get("/v1/topology").json()["modules"] if m["module_id"] == "strat-zone-c")
    assert mod["isolation"]["status"] == "red"


def test_http_sd_routes_ingest_modules_through_the_metrics_proxy(cp):
    register(cp, "src-zone-b", "10.230.20.70", kind="source", capabilities_provided=["crypto.spot.ohlcv"])
    register(cp, "strat-zone-d", "10.230.10.70")
    targets = {t["labels"]["module_id"]: t for t in TestClient(cp.app).get("/v1/prometheus/targets").json()}
    assert targets["src-zone-b"]["targets"] == ["control-plane:8000"]
    assert targets["src-zone-b"]["labels"]["__metrics_path__"] == "/v1/metrics/proxy/src-zone-b"
    assert targets["strat-zone-d"]["targets"] == ["strat-zone-d:8080"]
    assert targets["strat-zone-d"]["labels"]["__metrics_path__"] == "/metrics"
    assert TestClient(cp.app).get("/v1/metrics/proxy/not-registered").status_code == 404


def test_flows_follow_the_capability_graph(cp):
    topo = TestClient(cp.app).get("/v1/topology").json()
    flows = {(f["from"], f["to"], f["label"]) for f in topo["flows"]}
    assert ("src-zone-b", "qsp-data-hub", "crypto.spot.ohlcv") in flows
    assert {z["id"] for z in topo["zones"]} >= {"qsp_egress", "qsp_ingest", "qsp_compute", "qsp_edge", "none"}
    assert {c["component"] for c in topo["core"]} == {"gateway", "control-plane", "data-hub", "ui-workbench"}


def test_rnd_lease_carries_the_holdout_ceiling(cp, monkeypatch):
    nets = ["qsp_compute", "qsp_egress"]
    body = {"manifest": manifest("rnd-zone-a", kind="rnd", nets=nets), "instance_id": "r1"}
    monkeypatch.setattr(cp, "RND_CUTOFF", "")
    assert client(cp, "10.230.10.80").post("/v1/register", json=body).status_code == 422  # fail closed
    monkeypatch.setattr(cp, "RND_CUTOFF", "2026-03-31T00:00:00Z")
    lease = client(cp, "10.230.10.80").post("/v1/register", json=body).json()
    info = TestClient(cp.app).post("/v1/leases/resolve", json={"lease_token": lease["lease_token"]}).json()
    assert info["module_id"] == "rnd-zone-a" and info["read_ceiling"].startswith("2026-03-31")
    assert "internet" not in {p["name"] for p in lease["probes"]}  # egress modules may reach the internet
    assert TestClient(cp.app).post("/v1/leases/resolve", json={"lease_token": "forged"}).status_code == 403


def test_shadow_report_needs_admin_and_lands_in_the_map(cp):
    report = {"checked_at": "2026-12-19T12:00:00Z", "networks": ["qsp_compute"], "containers": []}
    assert TestClient(cp.app).post("/v1/topology/shadow", json=report).status_code == 401
    shadow = {**report, "containers": [{"name": "rogue", "networks": ["qsp_compute"], "class": "shadow"}]}
    assert TestClient(cp.app).post("/v1/topology/shadow", json=shadow, headers=ADMIN).status_code == 204
    topo = TestClient(cp.app).get("/v1/topology").json()
    assert topo["summary"]["shadow_containers"] == 1 and topo["shadow"]["containers"][0]["name"] == "rogue"
    TestClient(cp.app).post("/v1/topology/shadow", json=report, headers=ADMIN)


# ---- E19: the control-plane answers only the lease lifecycle on qsp_ingest --------------------------


def test_ingest_listener_serves_only_the_lease_lifecycle(cp):
    ingest = TestClient(cp.lease_app, client=("10.230.20.61", 40000))
    body = {"manifest": manifest("src-lease-only", kind="source"), "instance_id": "src-lease-only-1"}
    r = ingest.post("/v1/register", json=body)
    assert r.status_code == 201 and r.json()["observed_zone"] == "qsp_ingest"
    lease = r.json()
    auth = {"Authorization": f"Bearer {lease['lease_token']}"}
    assert ingest.post("/v1/heartbeat", json={"lease_id": lease["lease_id"]}, headers=auth).status_code == 200
    # the same registry: the full API (compute listener) sees the module
    assert "src-lease-only" in {m["module_id"] for m in client(cp, "10.230.10.9").get("/v1/modules").json()}
    # everything else is not even routed on the ingest listener
    for method, path in [
        ("GET", "/v1/topology"),
        ("GET", "/v1/modules"),
        ("GET", "/v1/capabilities"),
        ("GET", "/v1/events"),
        ("GET", "/v1/prometheus/targets"),
        ("GET", "/v1/gateway/authorize"),
        ("POST", "/v1/leases/resolve"),
        ("POST", "/v1/pipeline/run"),
        ("GET", "/metrics"),
        ("GET", "/docs"),
        ("GET", "/openapi.json"),
    ]:
        assert ingest.request(method, path, headers=ADMIN).status_code == 404, path
    assert ingest.get("/health").json() == {"status": "ok", "scope": "lease"}
    gone = ingest.request("DELETE", "/v1/unregister", json={"lease_id": lease["lease_id"]}, headers=auth)
    assert gone.status_code == 204


def test_lease_listener_routes_are_exactly_the_sdk_calls(cp):
    routes = {r.path for r in cp.lease_app.routes if getattr(r, "methods", None)}
    assert routes == {*cp.LEASE_PATHS, "/health"}


def test_topology_exposes_listeners_and_the_egress_allowlist(cp):
    nets = ["qsp_ingest", "qsp_egress"]
    register(cp, "src-egress-map", "10.230.20.62", kind="source", nets=nets, egress={"allow": ["api.example.org"]})
    topo = client(cp, "10.230.10.9").get("/v1/topology").json()
    mod = next(m for m in topo["modules"] if m["module_id"] == "src-egress-map")
    assert mod["topology"]["egress"] == {"allow": ["api.example.org"], "enforced_by": "sdk"}
    cp_core = next(c for c in topo["core"] if c["component"] == "control-plane")
    scopes = {lst["network"]: lst["scope"] for lst in cp_core["listeners"]}
    assert scopes == {"qsp_compute": "full", "qsp_ingest": "lease"}
