r"""Runs picklescan, modelscan or fickling over a folder.

Their requirements conflict, so they need two environments:

    uv venv .venv-others && uv pip install --python .venv-others/bin/python \
        picklescan==1.0.5 modelscan==0.8.8 numpy==2.2.6
    uv venv .venv-fickling && uv pip install --python .venv-fickling/bin/python \
        "fickling[torch]==0.1.13"
    .venv-others/bin/python bench/other_scanners.py FOLDER picklescan modelscan
    .venv-fickling/bin/python bench/other_scanners.py FOLDER fickling

Prints {file: {tool: "flagged" | "suspicious" | "passed" | "could not check"}}.
"""

import contextlib
import io
import json
import sys
from pathlib import Path


def picklescan(path: Path) -> str:
    from picklescan.scanner import scan_file_path

    r = scan_file_path(str(path))
    if r.infected_files or r.issues_count:
        return "flagged"
    if r.suspicious_count:
        return "suspicious"
    return "could not check" if r.scan_err or not r.scanned_files else "passed"


def modelscan(path: Path) -> str:
    from modelscan.modelscan import ModelScan

    r = ModelScan().scan(path)
    summary = r["summary"]
    if summary["total_issues"]:
        return "flagged"
    return "could not check" if r["errors"] or not summary["scanned"]["total_scanned"] else "passed"


def fickling(path: Path) -> str:
    from fickling.analysis import Severity, check_safety
    from fickling.fickle import StackedPickle

    if path.read_bytes()[:4] == b"PK\3\4" and path.suffix != ".npz":
        from fickling.pytorch import PyTorchModelWrapper

        pickles = [PyTorchModelWrapper(path).pickled]
    else:
        with path.open("rb") as f:
            pickles = StackedPickle.load(f)
    worst = max((check_safety(p).severity for p in pickles), default=Severity.LIKELY_SAFE)
    return "passed" if worst <= Severity.LIKELY_SAFE else "flagged"


def main() -> None:
    out = {}
    for path in sorted(Path(sys.argv[1]).rglob("*")):
        if not path.is_file() or path.name == "index.json":
            continue
        row = out[str(path.relative_to(sys.argv[1]))] = {}
        for tool in (globals()[name] for name in sys.argv[2:]):
            quiet = io.StringIO()
            try:
                with contextlib.redirect_stdout(quiet), contextlib.redirect_stderr(quiet):
                    row[tool.__name__] = tool(path)
            except BaseException as e:  # noqa: BLE001 - a crash is a result here
                row[tool.__name__] = "could not check"
                row.setdefault("errors", {})[tool.__name__] = f"{type(e).__name__}: {e}"[:120]
    json.dump(out, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
