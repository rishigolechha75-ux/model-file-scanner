"""Command line.

    mfs scan model.pt other.pkl folder/
    mfs scan hf://owner/model/pytorch_model.bin
    mfs convert model.pt model.safetensors

``scan`` exits with 0 if everything is safe, 1 if something is unknown and 2 if
something is dangerous.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import policy
from .convert import CannotConvert, convert
from .remote import open_url
from .scan import Report, scan_path, scan_stream

COLOURS = {policy.SAFE: "32", policy.UNKNOWN: "33", policy.DANGER: "31"}
SHOWN = 12


def printable(text: str) -> str:
    """A file must not be able to send control codes to the terminal."""
    return "".join(c if c.isprintable() else repr(c)[1:-1] for c in text)


def show(r: Report, colour: bool, extra: str = "") -> None:
    verdict = r.verdict.upper()
    if colour:
        verdict = f"\x1b[1;{COLOURS[r.verdict]}m{verdict}\x1b[0m"
    print(f"{verdict}  {printable(r.name)}  ({r.kind}{extra})")
    findings = sorted(r.findings, key=lambda f: -policy.ORDER[f.level])
    for f in findings[:SHOWN]:
        print(f"    {printable(f.what)}")
        print(f"        {printable(f.why)}, in {printable(f.where)}")
    if len(findings) > SHOWN:
        print(f"    and {len(findings) - SHOWN} more")
    if not findings and r.imports:
        print(f"    uses only known-safe functions: {printable(', '.join(sorted(r.imports)[:6]))}"
              + (", ..." if len(r.imports) > 6 else ""))  # fmt: skip
    for n in r.notes:
        print(f"    note: {printable(n)}")


def reports(names: list[str]):
    for name in names:
        if name.startswith(("hf://", "https://", "http://")):
            raw, f = open_url(name)
            r = scan_stream(f, name)
            yield r, f", read {raw.fetched / 1024:,.0f} KB of {raw.size / 1024:,.0f} KB"
        elif Path(name).is_dir():
            for p in sorted(Path(name).rglob("*")):
                if p.is_file() and not p.is_symlink():
                    yield scan_path(p), ""
        else:
            yield scan_path(name), ""


def main(argv: list[str] | None = None) -> int:
    a = argparse.ArgumentParser(prog="mfs", description="See what loading a model file would do")
    sub = a.add_subparsers(dest="command", required=True)
    s = sub.add_parser("scan", help="check files, folders, hf:// or https:// addresses")
    s.add_argument("names", nargs="+")
    s.add_argument("--json", action="store_true")
    c = sub.add_parser("convert", help="copy the tensors to a safetensors file")
    c.add_argument("source")
    c.add_argument("target")
    args = a.parse_args(argv)
    try:
        if args.command == "convert":
            print(f"wrote {convert(args.source, args.target)} tensors to {args.target}")
            return 0
        worst, out = 0, []
        for r, extra in reports(args.names):
            worst = max(worst, policy.ORDER[r.verdict])
            if args.json:
                out.append(r.as_dict())
            else:
                show(r, sys.stdout.isatty(), extra)
        if args.json:
            print(json.dumps(out, indent=2))
        return worst
    except (OSError, ValueError, CannotConvert) as e:
        print(f"mfs: {e}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
