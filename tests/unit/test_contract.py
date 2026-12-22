"""Module Contract v1.2: topology zoning and the egress allowlist are validated in the manifest itself."""

import pytest
from qsp_core.contract import CONTRACT_VERSION, ModuleManifest, is_contract_compatible


def manifest(kind="strategy", nets=("qsp_compute",), containers=None, **kw):
    mid = kw.pop("module_id", "strat-x")
    return {
        "module_id": mid,
        "kind": kind,
        "version": "1.0.0",
        "contract": "1.2",
        "ui": {"label": "X"},
        "topology": {
            "compose_project": kw.pop("project", f"qsp-mod-{mid}"),
            "networks": list(nets),
            "containers": containers if containers is not None else [{"name": f"qsp-{mid}", "networks": list(nets)}],
        },
        **kw,
    }


def test_version_and_compatibility():
    assert CONTRACT_VERSION == "1.3"
    assert (
        is_contract_compatible("1.0")
        and is_contract_compatible("1.1")
        and is_contract_compatible("1.2")
        and is_contract_compatible("1.3")
    )
    assert not is_contract_compatible("1.4") and not is_contract_compatible("2.0")


def test_universe_module_zoning():
    m = ModuleManifest.model_validate(
        manifest(kind="universe", module_id="universe-selector", nets=("qsp_compute",), contract="1.3")
    )
    assert m.kind == "universe"
    with pytest.raises(ValueError, match="may not join"):
        ModuleManifest.model_validate(
            manifest(
                kind="universe",
                module_id="universe-selector",
                nets=("qsp_compute", "qsp_ingest"),
                contract="1.3",
            )
        )
    with pytest.raises(ValueError, match="no internet access"):
        ModuleManifest.model_validate(
            manifest(
                kind="universe",
                module_id="universe-selector",
                nets=("qsp_compute",),
                contract="1.3",
                egress={"allow": ["api.example.org"]},
            )
        )


def test_contract_1_0_manifest_still_registers():
    m = ModuleManifest.model_validate(
        {"module_id": "strat-old", "kind": "strategy", "version": "0.1.0", "contract": "1.0", "ui": {"label": "o"}}
    )
    assert m.topology is None


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"nets": ("qsp_compute", "qsp_ingest")}, "may not join"),
        ({"kind": "source", "module_id": "src-x", "nets": ("qsp_compute",)}, "may not join"),
        ({"kind": "observability", "module_id": "obs-x", "nets": ("qsp_compute", "qsp_egress")}, "may not join"),
        ({"project": "qsp-mod-other"}, "compose_project"),
        ({"containers": [{"name": "qsp-strat-x", "networks": ["qsp_egress"]}]}, "outside topology.networks"),
    ],
)
def test_topology_rejected(kwargs, message):
    with pytest.raises(ValueError, match=message):
        ModuleManifest.model_validate(manifest(**kwargs))


def test_rnd_module_with_network_less_sandbox():
    m = ModuleManifest.model_validate(
        manifest(
            kind="rnd",
            module_id="rnd-alpha-lab",
            nets=("qsp_compute", "qsp_egress"),
            containers=[
                {"name": "qsp-rnd-alpha-lab", "role": "main", "networks": ["qsp_compute", "qsp_egress"]},
                {"name": "qsp-rnd-sandbox", "role": "sandbox", "networks": []},
            ],
        )
    )
    assert m.kind == "rnd"
    with pytest.raises(ValueError, match="sandbox"):
        ModuleManifest.model_validate(
            manifest(
                kind="rnd",
                module_id="rnd-alpha-lab",
                nets=("qsp_compute",),
                containers=[{"name": "qsp-rnd-sandbox", "role": "sandbox", "networks": ["qsp_compute"]}],
            )
        )


# ---- 1.2: egress allowlist ---------------------------------------------------------------------------


def source(nets=("qsp_ingest", "qsp_egress"), allow=("api.example.org",)):
    extra = {"egress": {"allow": list(allow)}} if allow is not None else {}
    return manifest(kind="source", nets=nets, module_id="src-x", **extra)


def test_egress_allowlist_is_validated():
    assert ModuleManifest.model_validate(source()).egress.allow == ["api.example.org"]
    assert ModuleManifest.model_validate(source(allow=["*.example.org"])).egress is not None
    for bad in (["https://api.example.org"], ["api.example.org/path"], ["10.0.0.1"], ["API.example.org"], []):
        with pytest.raises(ValueError):
            ModuleManifest.model_validate(source(allow=bad))
    with pytest.raises(ValueError, match="requires qsp_egress"):
        ModuleManifest.model_validate(source(nets=("qsp_ingest",)))
    with pytest.raises(ValueError, match="no internet access"):
        ModuleManifest.model_validate(manifest(egress={"allow": ["api.example.org"]}))


def test_egress_matching():
    from qsp_core.contract import egress_allows

    allow = ["api.example.org", "*.cdn.example.net"]
    assert egress_allows(allow, "api.example.org") and egress_allows(allow, "API.example.org.")
    assert egress_allows(allow, "eu.cdn.example.net")
    assert not egress_allows(allow, "cdn.example.net")  # a wildcard names subdomains only
    assert not egress_allows(allow, "evil-api.example.org") and not egress_allows(allow, "api.example.org.evil.com")
    assert not egress_allows(allow, "example.org")
