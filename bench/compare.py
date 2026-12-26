"""Puts the verdicts of all four scanners side by side in reports/compare.json.

    python -m bench.attacks && python -m bench.real_models
    python -m bench.compare
"""

from __future__ import annotations

import collections
import json
import subprocess
from pathlib import Path

from mfs.scan import scan_path

ENVIRONMENTS = {".venv-others": ["picklescan", "modelscan"], ".venv-fickling": ["fickling"]}
WORDS = {"dangerous": "flagged", "unknown": "suspicious", "safe": "passed"}


def verdicts(folder: str) -> dict[str, dict[str, str]]:
    rows: dict[str, dict[str, str]] = collections.defaultdict(dict)
    running = [
        (tools, subprocess.Popen([f"{env}/bin/python", "bench/other_scanners.py", folder, *tools],
                                 stdout=subprocess.PIPE, stderr=subprocess.DEVNULL))
        for env, tools in ENVIRONMENTS.items()
    ]  # fmt: skip
    for tools, p in running:
        for name, row in json.loads(p.communicate()[0]).items():
            rows[name] |= {t: row[t] for t in tools}
    for name in rows:
        rows[name]["this"] = WORDS[scan_path(Path(folder) / name).verdict]
    return rows


def tally(rows) -> dict[str, dict[str, int]]:
    out: dict = collections.defaultdict(collections.Counter)
    for row in rows:
        for tool, verdict in row.items():
            out[tool][verdict] += 1
    return {t: dict(c) for t, c in out.items()}


def main() -> None:
    index = json.loads(Path("data/attacks/index.json").read_text())
    attacks = verdicts("data/attacks")
    groups = {
        g: tally(r for n, r in attacks.items() if index[n]["group"] == g)
        for g in ("plain", "indirect", "hidden")
    }
    report = {
        "versions": {"picklescan": "1.0.5", "modelscan": "0.8.8", "fickling": "0.1.13"},
        "attack_files": len(attacks),
        "attack_files_that_really_run_code": sum(r["fires"] for r in index.values()),
        "attacks": groups,
        "real_pickles": len(list(Path("data/real_pickles").glob("*.pkl"))),
        "real": tally(verdicts("data/real_pickles").values()),
    }
    Path("reports/compare.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
