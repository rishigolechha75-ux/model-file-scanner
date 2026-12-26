"""Scans real models from well-known organisations on Hugging Face.

Only the parts that could run code are fetched, and nothing is ever loaded.
These organisations have no reason to publish a harmful file, so a "dangerous"
verdict here is almost certainly a false alarm.

    python -m bench.real_models
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from mfs.remote import open_url
from mfs.scan import open_entry, scan_stream, zip_entries

OWNERS = """openai-community google google-bert google-t5 facebook FacebookAI microsoft distilbert
sentence-transformers scikit-learn albert EleutherAI bigscience Salesforce allenai intfloat BAAI
nvidia openai stabilityai timm pyannote""".split()
FILES = re.compile(r"\.(bin|pt|pth|pkl|pickle|joblib|ckpt|npy|npz)$")
NOT_PICKLES = re.compile(r"openvino|coreml|mlpackage|onnx|tflite", re.I)
PICKLES = Path("data/real_pickles")


def files(owner: str, limit: int) -> list[str]:
    """One file from each of the owner's most downloaded models."""
    url = f"https://huggingface.co/api/models?author={owner}&sort=downloads&limit=40&full=true"
    req = urllib.request.Request(url, headers={"User-Agent": "mfs/0.1"})
    with urllib.request.urlopen(req, timeout=30) as r:
        models = json.load(r)
    out = []
    for m in models:
        names = [s["rfilename"] for s in m.get("siblings", [])]
        names = [n for n in names if FILES.search(n) and not NOT_PICKLES.search(n)]
        if names and not m.get("gated"):
            out.append(f"hf://{m['id']}/{names[0]}")
    return out[:limit]


def keep_pickles(f, name: str, report) -> None:
    """Save just the pickled part, so that other scanners can be given it too."""
    stem = re.sub(r"\W+", "_", name[5:])
    f.seek(0)
    if f.read(4) == b"PK\3\4":
        for e in zip_entries(f, report):
            if e.name.endswith("data.pkl"):
                with open_entry(f, e) as part:
                    (PICKLES / f"{stem}.pkl").write_bytes(part.read())
    elif report.traces and len(report.traces) < 9:
        end = max(t.end for t in report.traces)
        if end < 1 << 23:
            f.seek(0)
            (PICKLES / f"{stem}.pkl").write_bytes(f.read(end))


def scan(name: str) -> dict:
    began = time.perf_counter()
    try:
        raw, f = open_url(name, max_seconds=30)
        r = scan_stream(f, name)
        out = r.as_dict()
        out |= {"size": raw.size, "read": raw.fetched}
        keep_pickles(f, name, r)
    except (OSError, ValueError) as e:
        return {"file": name, "failed": str(e)[:200]}
    out["seconds"] = round(time.perf_counter() - began, 2)
    return out


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--per-owner", type=int, default=15)
    args = a.parse_args()
    PICKLES.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(12) as pool:
        names = [n for found in pool.map(lambda o: files(o, args.per_owner), OWNERS) for n in found]
        rows = list(pool.map(scan, names))
    good = [r for r in rows if "failed" not in r]
    unsure = [
        {"file": r["file"], "verdict": r["verdict"],
         "why": sorted({f["what"][:100] for f in r["findings"]})[:5]}
        for r in good if r["verdict"] != "safe"
    ]  # fmt: skip
    report = {
        "organisations": len(OWNERS),
        "files": len(good),
        "could_not_fetch": [r for r in rows if "failed" in r],
        "verdicts": dict(collections.Counter(r["verdict"] for r in good)),
        "kinds": dict(collections.Counter(r["kind"] for r in good)),
        "total_size_gb": round(sum(r["size"] for r in good) / 1e9, 1),
        "total_read_mb": round(sum(r["read"] for r in good) / 1e6, 1),
        "median_read_kb": round(statistics.median(r["read"] for r in good) / 1024),
        "median_seconds": statistics.median(r["seconds"] for r in good),
        "not_safe": unsure,
        "scanned": [{k: r[k] for k in ("file", "kind", "verdict", "size", "read")} for r in good],
    }
    Path("reports/real_models.json").write_text(json.dumps(report, indent=1) + "\n")
    report.pop("scanned")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
