"""Desired state (qsp.toml), pinned state (qsp.lock) and local runtime secrets (.qsp/)."""

from __future__ import annotations

import json
import os
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import tomlkit

# Values that may come from the git-ignored .env and are passed through to compose (never written anywhere else).
PASSTHROUGH_ENV = (
    "QSP_HTTP_CONTACT",
    "FRED_API_KEY",
    "QSP_LLM_BASE_URL",
    "QSP_LLM_MODEL",
    "QSP_LLM_API_KEY",
    "QSP_LLM_REASONING_EFFORT",
)

DEFAULT_SUBNETS = {"compute": "10.230.10", "ingest": "10.230.20", "edge": "10.230.30.0/24", "egress": "10.230.40.0/24"}


def find_root(start: Path | None = None) -> Path:
    cur = (start or Path.cwd()).resolve()
    for p in (cur, *cur.parents):
        if (p / "qsp.toml").exists() and (p / "deploy" / "core" / "docker-compose.yml").exists():
            return p
    raise SystemExit("qsp.toml not found – run qsp inside the quant-strategy-platform repository")


@dataclass
class ModuleDef:
    module_id: str
    kind: str
    path: Path
    manifest: dict[str, Any]

    @property
    def compose(self) -> Path:
        return self.path / "docker-compose.yml"

    @property
    def project(self) -> str:
        return f"qsp-mod-{self.module_id}"


class Config:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.toml_path = root / "qsp.toml"
        self.lock_path = root / "qsp.lock"
        self.doc = tomlkit.parse(self.toml_path.read_text(encoding="utf-8"))
        self.state_dir = root / ".qsp"

    # ---- qsp.toml -------------------------------------------------------------------------------
    @property
    def https_port(self) -> int:
        env = self.dotenv()
        raw = os.environ.get("HTTPS_PORT") or env.get("HTTPS_PORT") or "8443"
        try:
            return int(raw)
        except ValueError:
            return 8443

    @property
    def web_port(self) -> int:
        return int(self.doc.get("platform", {}).get("web_port", 8088))

    @property
    def runtime(self) -> str:
        return str(self.doc.get("platform", {}).get("runtime", "auto"))

    @property
    def data_mode(self) -> str:
        return str(self.doc.get("data", {}).get("mode", "simulated"))

    def routing(self) -> dict[str, str]:
        """[data.routing]: capability -> source module (hybrid composition; picks one of several providers)."""
        return {str(k): str(v) for k, v in dict(self.doc.get("data", {}).get("routing", {})).items()}

    @property
    def seed(self) -> int:
        return int(self.doc.get("data", {}).get("simulation", {}).get("seed", 2026))

    def enabled(self) -> list[str]:
        mods = self.doc.get("modules", {})
        return [
            *mods.get("sources", []),
            *mods.get("strategies", []),
            *mods.get("meta", []),
            *mods.get("universe", []),
            *mods.get("rnd", []),
            *mods.get("observability", []),
        ]

    def portfolio_paths(self) -> tuple[Path, Path]:
        """Return (private_file_path, fallback_demo_path) from qsp.toml [portfolio]."""
        sec = self.doc.get("portfolio", {})
        priv = self.root / str(sec.get("file", "config/portfolios/user_real_portfolio.toml"))
        demo = self.root / str(sec.get("fallback", "config/portfolios/demo_portfolio.toml"))
        return priv, demo

    def rnd(self) -> dict[str, Any]:
        return dict(self.doc.get("rnd", {}))

    def compare_defaults(self) -> dict[str, Any]:
        return dict(self.doc.get("compare", {}))

    def subnets(self) -> dict[str, str]:
        net = dict(self.doc.get("platform", {}).get("networks", {}))
        return {**DEFAULT_SUBNETS, **net}

    def set_mode(self, mode: str) -> None:
        self.doc["data"]["mode"] = mode
        self.save()

    def set_enabled(self, module: ModuleDef, enabled: bool) -> None:
        key = {
            "source": "sources",
            "strategy": "strategies",
            "universe": "universe",
            "rnd": "rnd",
            "observability": "observability",
        }.get(module.kind, "meta")
        if key not in self.doc["modules"]:
            self.doc["modules"][key] = tomlkit.array()
        arr = self.doc["modules"][key]
        if enabled and module.module_id not in arr:
            arr.append(module.module_id)
        if not enabled and module.module_id in arr:
            arr.remove(module.module_id)
        self.save()

    def save(self) -> None:
        self.toml_path.write_text(tomlkit.dumps(self.doc), encoding="utf-8")

    # ---- modules on disk --------------------------------------------------------------------------
    def modules(self) -> dict[str, ModuleDef]:
        out: dict[str, ModuleDef] = {}
        for manifest_path in sorted((self.root / "modules").glob("*/*/module.manifest.json")):
            m = json.loads(manifest_path.read_text(encoding="utf-8"))
            out[m["module_id"]] = ModuleDef(m["module_id"], m["kind"], manifest_path.parent, m)
        return out

    def module(self, module_id: str) -> ModuleDef:
        mods = self.modules()
        # accept a path as well (`qsp module add modules/strategies/strat-x/`): resolve via its manifest
        if module_id not in mods and (Path(module_id) / "module.manifest.json").is_file():
            module_id = json.loads((Path(module_id) / "module.manifest.json").read_text(encoding="utf-8"))["module_id"]
        if module_id not in mods:
            raise SystemExit(f"unknown module {module_id!r}; available: {', '.join(mods)}")
        return mods[module_id]

    # ---- runtime secrets & state --------------------------------------------------------------------
    def _secret(self, name: str) -> str:
        """Local runtime secret under .qsp/ (git-ignored), generated on first use."""
        path = self.state_dir / name
        if not path.exists():
            self.state_dir.mkdir(exist_ok=True)
            path.write_text(secrets.token_urlsafe(32), encoding="utf-8")
        return path.read_text(encoding="utf-8").strip()

    def admin_token(self) -> str:
        return self._secret("admin.token")

    def viewer_token(self) -> str:
        """Read-only token the gateway injects for browser requests from the edge."""
        return self._secret("viewer.token")

    def grafana_password(self) -> str:
        return self._secret("grafana.password")

    def runtime_state(self) -> dict[str, Any]:
        path = self.state_dir / "runtime.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def save_runtime_state(self, **changes: Any) -> None:
        self.state_dir.mkdir(exist_ok=True)
        st = {**self.runtime_state(), **changes}
        (self.state_dir / "runtime.json").write_text(json.dumps(st, indent=2), encoding="utf-8")

    def dotenv(self) -> dict[str, str]:
        """KEY=VALUE pairs of the git-ignored .env at the repository root (operator secrets, contact)."""
        path = self.root / ".env"
        out: dict[str, str] = {}
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    out[k.strip()] = v.strip().strip('"').strip("'")
        return out

    def compose_env(self) -> dict[str, str]:
        s = self.subnets()
        dotenv = self.dotenv()
        rnd_cfg = self.rnd()
        passthrough = {k: os.environ.get(k) or dotenv.get(k, "") for k in PASSTHROUGH_ENV}
        # module settings such as QSP_BINANCE_SYMBOLS: compose interpolates them only where a file references them;
        # the platform's own values below (tokens, subnets, ports) always win over a same-named .env entry
        passthrough |= {k: os.environ.get(k) or v for k, v in dotenv.items() if k.startswith("QSP_")}
        if not passthrough.get("QSP_LLM_BASE_URL"):
            passthrough["QSP_LLM_BASE_URL"] = str(rnd_cfg.get("llm_base_url", "mock://"))
        if not passthrough.get("QSP_LLM_MODEL"):
            passthrough["QSP_LLM_MODEL"] = str(rnd_cfg.get("llm_model", "mock-catalog-v1"))
        return {
            **passthrough,
            "QSP_ROOT": str(self.root),
            "QSP_ADMIN_TOKEN": self.admin_token(),
            "QSP_VIEWER_TOKEN": self.viewer_token(),
            "QSP_GRAFANA_ADMIN_PASSWORD": self.grafana_password(),
            "WEB_PORT": str(self.web_port),
            "HTTPS_PORT": str(self.https_port),
            "QSP_COMPUTE_PREFIX": s["compute"],
            "QSP_INGEST_PREFIX": s["ingest"],
            "QSP_EDGE_SUBNET": s["edge"],
            "QSP_EGRESS_SUBNET": s["egress"],
            "QSP_RND_TRAIN_CUTOFF_AS_OF": str(rnd_cfg.get("train_cutoff_as_of", "")),
            "QSP_RND_MAX_ATTEMPTS": str(rnd_cfg.get("max_attempts", 50)),
            "QSP_RND_MAX_TOKENS_TOTAL": str(rnd_cfg.get("max_tokens_total", 400000)),
            "QSP_RND_MIN_IS_DSR": str(rnd_cfg.get("min_in_sample_dsr", 0.95)),
            "QSP_BASE_TAG": "local",
        }

    # ---- qsp.lock --------------------------------------------------------------------------------------
    def lock(self) -> dict[str, Any]:
        if not self.lock_path.exists():
            return {}
        return tomlkit.parse(self.lock_path.read_text(encoding="utf-8")).unwrap()

    def write_lock(self, data: dict[str, Any]) -> None:
        doc = tomlkit.document()
        doc.add(
            tomlkit.comment("qsp.lock – pinned, reproducible binding. Written by `qsp snapshot freeze`; commit it.")
        )
        doc.add(tomlkit.comment("`qsp up` in replay mode rebuilds this snapshot from the seed and checks the hash."))
        for key, value in data.items():
            doc[key] = value
        self.lock_path.write_text(tomlkit.dumps(doc), encoding="utf-8")
