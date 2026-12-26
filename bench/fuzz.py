"""Random pickles: does the machine see everything Python would do?

Programs are random instruction sequences, or real pickles with bytes changed.
Python's C and pure-Python unpicklers run each one with recorders in place of
imports. The machine must report the same imports and calls in the same order.
It may report more after the point where Python gives up, but never less.

    python -m bench.fuzz --count 200000
"""

from __future__ import annotations

import argparse
import collections
import datetime
import io
import json
import pickle
import random
import resource
import struct
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from mfs.machine import Machine, run
from mfs.values import Call, Global
from tests import truth

NAMES = [b"os", b"system", b"builtins", b"eval", b"a.b", b"numpy", b"dtype", b"__builtin__"]


def text(r, s: bytes) -> bytes:
    pick = r.randrange(5)
    if pick == 0:
        return b"\x8c" + bytes([len(s)]) + s
    if pick == 1:
        return b"X" + struct.pack("<I", len(s)) + s
    if pick == 2:
        return b"V" + s + b"\n"
    if pick == 3:
        return b"S'" + s + b"'\n"
    return b"U" + bytes([len(s)]) + s


def value(r) -> bytes:
    pick = r.randrange(9)
    if pick < 3:
        return text(r, r.choice(NAMES))
    return [b"N", b"K\x05", b")", b"]", b"}", b"I01\n"][pick - 3]


def instruction(r) -> bytes:
    pick = r.randrange(26)
    if pick < 5:
        return value(r)
    if pick < 8:
        return b"c" + r.choice(NAMES) + b"\n" + r.choice(NAMES) + b"\n"
    if pick < 10:
        return text(r, r.choice(NAMES)) + text(r, r.choice(NAMES)) + b"\x93"
    if pick < 12:
        return r.choice([b")", b"N\x85", value(r) + value(r) + b"\x86"]) + r.choice([b"R", b"\x81"])
    if pick == 12:
        return b"(" + value(r) + b"i" + r.choice(NAMES) + b"\n" + r.choice(NAMES) + b"\n"
    if pick == 13:
        return b"(c" + r.choice(NAMES) + b"\n" + r.choice(NAMES) + b"\n" + value(r) + b"o"
    if pick == 14:
        return value(r) + b"b"
    if pick == 15:
        return r.choice([b"q", b"h"]) + bytes([r.randrange(3)])
    if pick == 16:
        return b"\x94"
    if pick == 17:
        return b"(" + value(r) + value(r) + r.choice([b"u", b"d", b"t", b"l", b"e", b"\x90"])
    if pick == 18:
        return r.choice([value(r) + b"Q", b"Pid\n"])
    if pick == 19:
        return r.choice([b"p1\n", b"g1\n", b"r\x01\0\0\0", b"j\x01\0\0\0"])
    if pick == 20:
        return b"\x95" + struct.pack("<Q", r.choice([0, 3, 40]))
    return r.choice([b"0", b"1", b"2", b"(", b"a", b"s", b"R", b"\x93", b"o", b"\x92", b"\x85"])


SEEDS = [
    pickle.dumps(v, protocol=p)
    for p in range(6)
    for v in (
        collections.OrderedDict(a=1, b=[1, 2.5, "x"]),
        datetime.datetime(2024, 1, 2, 3, 4),
        {"k": {1, 2}, "z": complex(1, 2), "n": 1 << 80},
        [collections.Counter("abca"), slice(1, 2), b"bytes"],
    )
]


def program(r: random.Random) -> bytes:
    if r.random() < 0.3:
        data = bytearray(r.choice(SEEDS))
        for _ in range(r.randint(0, 3)):
            data[r.randrange(len(data))] = r.randrange(256)
        return bytes(data[: r.randint(1, len(data))] if r.random() < 0.2 else data)
    head = r.choice([b"", b"\x80" + bytes([r.randrange(2, 6)])])
    body = b"".join(instruction(r) for _ in range(r.randint(1, 14)))
    return head + body + r.choice([b".", b".", b".", b""])


TOO_BIG = 1 << 16
MEMORY_LIMIT_MB = 300


class Memo(dict):
    largest = 0

    def __setitem__(self, i, v):
        self.largest = max(self.largest, i)
        super().__setitem__(i, v)


class Screen(Machine):
    """Notes the largest length and memo index a program asks for."""

    def __init__(self, f):
        super().__init__(f)
        self.memo = Memo()
        self.largest = 0

    def data(self, n: int):
        return self.take(n)

    def take(self, n: int) -> bytes:
        self.largest = max(self.largest, n if n >= 0 else TOO_BIG + 1)
        return super().take(n)


def risky(data: bytes) -> bool:
    """True if Python's own unpickler must not be given this.

    It sets aside memory for a string before checking that the file is long
    enough, so a few damaged bytes can cost gigabytes. Ours does not, and goes at
    least as far through the program, so it can look first. A bytearray (0x96)
    that is cut short crashes the interpreter outright.
    """
    screen = Screen(io.BytesIO(data))
    screen.run()
    return b"\x96" in data or max(screen.largest, screen.memo.largest) > TOO_BIG


def check_memory() -> None:
    used = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    used //= 1 << 20 if sys.platform == "darwin" else 1 << 10
    if used > MEMORY_LIMIT_MB:
        raise MemoryError(f"stopped: a worker reached {used} MB")


def seen(data: bytes) -> tuple[list, bool]:
    """The machine's events, in the recorder's terms."""
    t = run(data)
    out = []
    for e in t.events:
        g = e.target
        label = truth.modern(g.module, g.name) if isinstance(g, Global) else "result"
        if e.kind == "import":
            out.append(("import", label))
        elif e.kind in ("call", "new"):
            out.append(("call", label))
        elif e.kind == "persistent":
            out.append(("persistent", ""))
        elif isinstance(e.target, Global | Call):
            out.append(("setstate", label))
    return out, t.finished


def check(data: bytes) -> str | None:
    """None if nothing was missed; otherwise a description."""
    ours, finished = seen(data)
    for name, unpickler in (("C", truth.C), ("pure", truth.PURE)):
        real, completed = truth.record(data, unpickler)
        # cls.__new__(cls) on a recorder is not logged as a call, so compare without "new".
        if ours[: len(real)] != real:
            return f"{name}: {data!r}\n  python {real}\n  ours   {ours}"
        if completed and (not finished or len(ours) != len(real)):
            return f"{name} finished, we did not agree: {data!r}\n  python {real}\n  ours   {ours}"
    return None


def shard(args, watch_memory: bool = True) -> dict:
    start, count = args
    stats = collections.Counter()
    problems = []
    for seed in range(start, start + count):
        if watch_memory:
            check_memory()
        data = program(random.Random(seed))
        if run(data).crosses_frame:
            stats["flagged for bad frames"] += 1  # what Python does next is unpredictable
            continue
        if risky(data):
            stats["not given to Python (memory)"] += 1
            continue
        problem = check(data)
        real, completed = truth.record(data)
        stats["finished in Python"] += completed
        stats["imports or calls something"] += bool(real)
        stats["does so and then breaks"] += bool(real) and not completed
        if problem:
            problems.append(problem)
    return {"stats": stats, "problems": problems}


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--count", type=int, default=200_000)
    a.add_argument("--start", type=int, default=0)
    a.add_argument("--workers", type=int, default=3)
    a.add_argument("--out", type=Path)
    args = a.parse_args()
    began = time.time()
    size = 1000
    jobs = [(s, min(size, args.start + args.count - s))
            for s in range(args.start, args.start + args.count, size)]  # fmt: skip
    stats, problems = collections.Counter(), []
    with ProcessPoolExecutor(args.workers) as pool:
        for r in pool.map(shard, jobs):
            stats += r["stats"]
            problems += r["problems"]
    report = {"programs": args.count, "missed": len(problems), **stats,
              "seconds": round(time.time() - began, 1)}  # fmt: skip
    for p in problems[:5]:
        print(p, "\n")
    print(json.dumps(report, indent=2))
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    raise SystemExit(bool(problems))


if __name__ == "__main__":
    main()
