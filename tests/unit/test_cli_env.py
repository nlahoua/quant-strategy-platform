"""`.env` handling of the CLI: module settings pass through to compose, platform values cannot be overridden."""

from __future__ import annotations

from pathlib import Path

import pytest
from qsp_cli.config import Config


@pytest.fixture
def cfg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Config:
    for k in ("QSP_HTTP_CONTACT", "FRED_API_KEY", "QSP_BINANCE_SYMBOLS", "QSP_ADMIN_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    (tmp_path / "qsp.toml").write_text('[platform]\nweb_port = 8088\n[data]\nmode = "simulated"\n', encoding="utf-8")
    (tmp_path / ".env").write_text(
        "# comment\nQSP_BINANCE_SYMBOLS=SOLUSDT\nFRED_API_KEY='k'\nQSP_ADMIN_TOKEN=evil\nOTHER=x\n", encoding="utf-8"
    )
    return Config(tmp_path)


def test_module_settings_pass_through_and_platform_values_win(cfg: Config) -> None:
    env = cfg.compose_env()
    assert env["QSP_BINANCE_SYMBOLS"] == "SOLUSDT"
    assert env["FRED_API_KEY"] == "k"
    assert env["QSP_HTTP_CONTACT"] == ""  # declared passthrough, empty when unset
    assert env["QSP_ADMIN_TOKEN"] != "evil"  # .env cannot replace a platform secret
    assert "OTHER" not in env


def test_process_environment_overrides_dotenv(cfg: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QSP_BINANCE_SYMBOLS", "BTCUSDT")
    assert cfg.compose_env()["QSP_BINANCE_SYMBOLS"] == "BTCUSDT"
