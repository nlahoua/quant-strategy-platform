"""Emit the CI module matrix: every directory under modules/ that carries a module.manifest.json.

Used by `.github/workflows/ci.yml` (job `modules`), so a new module is tested the moment it lands in the repository,
without editing the workflow. Prints `{"include": [{"id", "kind", "dir", "has_tests"}, ...]}` on one line.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def matrix() -> dict[str, list[dict[str, object]]]:
    rows = []
    for manifest in sorted(ROOT.glob("modules/*/*/module.manifest.json")):
        data = json.loads(manifest.read_text(encoding="utf-8"))
        d = manifest.parent
        rows.append(
            {
                "id": data["module_id"],
                "kind": data["kind"],
                "dir": d.relative_to(ROOT).as_posix(),
                "name": d.name,
                "has_tests": (d / "tests").is_dir(),
            }
        )
    return {"include": rows}


if __name__ == "__main__":
    print(json.dumps(matrix(), separators=(",", ":")))
