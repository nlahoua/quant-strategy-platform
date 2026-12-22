"""Secrets never land in committed files: no API keys in qsp.toml, runtime secrets git-ignored (PLAN 3.6)."""

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KEYLIKE = re.compile(r"(sk-[A-Za-z0-9]{16,}|sk-ant-[A-Za-z0-9-]{16,}|AIza[0-9A-Za-z_-]{30,}|ghp_[A-Za-z0-9]{30,})")


def test_qsp_toml_holds_no_secrets() -> None:
    text = (ROOT / "qsp.toml").read_text(encoding="utf-8")
    cfg = tomllib.loads(text)
    assert not KEYLIKE.search(text)

    def keys(d, prefix=""):
        for k, v in d.items():
            yield prefix + k
            if isinstance(v, dict):
                yield from keys(v, prefix + k + ".")

    assert not [
        k for k in keys(cfg) if re.search(r"(api_?key|_token$|^token$|secret|password)", k.split(".")[-1], re.I)
    ]


def test_runtime_secrets_are_ignored() -> None:
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8").split()
    assert ".qsp/" in ignored and ".env" in ignored


def test_no_keylike_strings_in_tracked_sources() -> None:
    hits = []
    for p in ROOT.rglob("*"):
        if any(part in {".venv", "node_modules", ".git", ".qsp", "dist", ".hypothesis"} for part in p.parts):
            continue
        text_file = p.is_file() and p.suffix in {".py", ".toml", ".yml", ".yaml", ".json", ".md", ".ts", ".tsx"}
        if text_file and KEYLIKE.search(p.read_text(encoding="utf-8", errors="ignore")):
            hits.append(str(p.relative_to(ROOT)))
    assert not hits
