"""Finds the parts of a model file that could run code, and checks each one.

The type of a file is decided by its contents, never by its name.
"""

from __future__ import annotations

import bz2
import io
import json
import lzma
import re
import struct
import tarfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path

from . import policy
from .machine import Broken, Machine, Trace
from .policy import DANGER, SAFE, UNKNOWN
from .values import Call, Global, Unknown

MAX_UNPACKED = 4 << 30  # stop decompressing after this much
MAX_DEPTH = 4
MAX_PART = 1 << 30


@dataclass
class Finding:
    level: str
    where: str  # which part of the file
    what: str
    why: str


@dataclass
class Report:
    name: str
    kind: str = "unknown"
    findings: list[Finding] = field(default_factory=list)
    imports: dict[str, int] = field(default_factory=dict)
    parts: list[str] = field(default_factory=list)  # the parts that were examined
    notes: list[str] = field(default_factory=list)
    traces: list[Trace] = field(default_factory=list)

    @property
    def verdict(self) -> str:
        return max((f.level for f in self.findings), key=policy.ORDER.get, default=SAFE)

    def add(self, level: str, where: str, what: str, why: str) -> None:
        f = Finding(level, where, what, why)
        if f not in self.findings:
            self.findings.append(f)

    def as_dict(self) -> dict:
        return {
            "file": self.name,
            "kind": self.kind,
            "verdict": self.verdict,
            "findings": [vars(f) for f in self.findings],
            "imports": self.imports,
            "parts": self.parts,
            "notes": self.notes,
        }


# --- pickles ----------------------------------------------------------------


def record(report: Report, trace: Trace, where: str) -> None:
    """Turn a trace into findings."""
    report.traces.append(trace)
    flagged: dict[str, tuple[str, str]] = {}
    for e in trace.events:
        if e.kind == "import":
            report.imports[str(e.target)] = report.imports.get(str(e.target), 0) + 1
        bad = policy.judge(e)
        if bad:
            level, why = bad
            if e.kind == "import":
                flagged[str(e.target)] = bad
            report.add(level, where, policy.describe(e), why)
        elif e.kind in ("call", "new") and str(e.target) in flagged:
            # Show the call itself: "os.system('...')" says more than "import os.system".
            level, why = flagged[str(e.target)]
            what = policy.describe(e)
            imported = Finding(level, where, f"import {e.target}", why)
            if imported in report.findings:
                report.findings[report.findings.index(imported)] = Finding(level, where, what, why)
            else:
                report.add(level, where, what, why)
    if trace.crosses_frame:
        report.add(policy.DANGER, where, "instructions that do not fit their frames",
                   "Python can read this file in two different ways")  # fmt: skip
    if trace.error:
        before = " Anything above would already have run by then." if trace.events else ""
        report.add(UNKNOWN, where, f"broken pickle: {trace.error}", f"it cannot be read.{before}")


def looks_like_pickle(head: bytes) -> bool:
    if len(head) >= 2 and head[0] == 0x80 and head[1] <= 5:
        return True
    return head[:1] in b"(c]}ilN)IJKSUVXTGFML\x8c\x8a" and bool(head)


def examine_pickle(report: Report, f, where: str, sure: bool = True) -> Trace | None:
    """Trace the pickle at the current position of ``f``.

    ``sure`` is False when guessing that some bytes might be a pickle; then they
    only count if they do something or read cleanly to the end.
    """
    trace = Machine(f, JoblibArrays(report, where)).run()
    if not sure and trace.error and not trace.events:
        return None
    if where not in report.parts:
        report.parts.append(where)
    record(report, trace, where)
    return trace


class JoblibArrays:
    """joblib writes the bytes of an array straight after the wrapper object.

    The next pickle instruction only starts after them, so their size has to be
    worked out. An array of Python objects is a second, nested pickle.
    """

    def __init__(self, report: Report, where: str):
        self.report, self.where = report, where

    def __call__(self, m: Machine, obj: Call):
        cls = obj.args[0] if obj.func == Global("copyreg", "_reconstructor") else obj.func
        if not (isinstance(cls, Global) and cls.name == "NumpyArrayWrapper"):
            return None
        state = obj.state
        if not hasattr(state, "get"):
            raise Broken("cannot work out the size of an array")
        shape, dtype = state.get("shape"), state.get("dtype")
        size = item_size(dtype)
        if size is None or not isinstance(shape, tuple):
            raise Broken("cannot work out the size of an array")
        if size == 0:
            examine_pickle(self.report, m.f, f"{self.where} (objects in an array)")
            return Unknown()
        if isinstance(state.get("numpy_array_alignment_bytes"), int):
            m.take(m.number("<B"))
        total = size
        for n in shape:
            if not isinstance(n, int) or n < 0:
                raise Broken("cannot work out the size of an array")
            total *= n
        end = m.f.tell() + total
        if total:
            m.f.seek(end - 1)
            m.take(1)  # fails if the file is too short
        return Unknown()


def item_size(dtype) -> int | None:
    """Bytes per element of a pickled numpy dtype; 0 for Python objects."""
    if not (isinstance(dtype, Call) and dtype.func == Global("numpy", "dtype")):
        return None
    code = dtype.args[0] if isinstance(dtype.args, tuple) and dtype.args else None
    if not isinstance(code, str):
        return None
    m = re.fullmatch(r"[<>|=]?([?bBhHiIlLqQefdgFDGOSUVMmuc])(\d*)", code)
    if not m:
        return None
    letter, digits = m.groups()
    if letter == "O":
        return 0
    if letter == "V":  # structured: the total size is in the state
        state = dtype.state
        if not (isinstance(state, tuple) and len(state) > 5 and isinstance(state[5], int)):
            return None
        fields = state[4]
        if fields is not None and any(c.lstrip("|").startswith("O") for c in _dtype_codes(fields)):
            return 0
        return state[5] or None
    if letter == "U":
        return 4 * int(digits or 0) or None
    if digits:
        return int(digits)
    return {"?": 1, "b": 1, "B": 1, "h": 2, "H": 2, "i": 4, "I": 4, "l": 8, "L": 8,
            "q": 8, "Q": 8, "e": 2, "f": 4, "d": 8}.get(letter)  # fmt: skip


def _dtype_codes(fields) -> list[str]:
    out = []
    for _, v in getattr(fields, "pairs", []):
        if isinstance(v, tuple) and v and isinstance(v[0], Call) and v[0].args:
            out.append(str(v[0].args[0]))
            state = v[0].state
            if isinstance(state, tuple) and len(state) > 4 and state[4] is not None:
                out += _dtype_codes(state[4])
    return out


def scan_pickles(report: Report, f, where: str) -> None:
    """One pickle, or several in a row as old PyTorch files have."""
    first = examine_pickle(report, f, where)
    if first is None or first.error:
        return
    old_torch = first.result == 0x1950A86A20F9469CFC6C
    if old_torch:
        report.kind = "PyTorch (old format)"
    n = 1
    while n < 64:
        at = f.tell()
        head = f.read(2)
        if not head:
            return
        f.seek(at)
        if old_torch and n >= 5:
            return  # the tensors themselves
        if not old_torch and not looks_like_pickle(head):
            report.notes.append(f"{where}: other data follows the pickle")
            return
        n += 1
        if examine_pickle(report, f, f"{where} #{n}", sure=old_torch) is None:
            return


# --- containers -------------------------------------------------------------


@dataclass
class Entry:
    name: str
    method: int
    packed: int
    size: int
    offset: int


def zip_entries(f, report: Report) -> list[Entry]:
    """Reads a zip's directory directly.

    Python's zipfile refuses files with a wrong checksum or mismatched names,
    but PyTorch opens some of them. Reading the bytes without those checks means
    a file cannot avoid being looked at by being slightly broken.
    """
    size = f.seek(0, 2)
    tail_at = max(0, size - 65_557)
    f.seek(tail_at)
    tail = f.read()
    end = tail.rfind(b"PK\5\6")
    if end < 0 or len(tail) - end < 22:
        raise Broken("the zip has no directory")
    count, _, start = struct.unpack("<HII", tail[end + 10 : end + 20])
    if start == 0xFFFFFFFF or count == 0xFFFF:
        loc = tail.rfind(b"PK\6\7", 0, end)
        if loc < 0:
            raise Broken("the zip has no directory")
        f.seek(struct.unpack("<Q", tail[loc + 8 : loc + 16])[0])
        z64 = f.read(56)
        if z64[:4] != b"PK\6\6":
            raise Broken("the zip has no directory")
        start = struct.unpack("<Q", z64[48:56])[0]
    f.seek(start)
    data = f.read(min(size - start, 1 << 28))
    out, i, seen = [], 0, set()
    while data[i : i + 4] == b"PK\1\2" and len(data) - i >= 46:
        method, = struct.unpack("<H", data[i + 10 : i + 12])
        packed, full, nn, ne, nc = struct.unpack("<IIHHH", data[i + 20 : i + 34])
        offset, = struct.unpack("<I", data[i + 42 : i + 46])
        name = data[i + 46 : i + 46 + nn].decode("utf-8", "replace")
        extra = data[i + 46 + nn : i + 46 + nn + ne]
        packed, full, offset = _zip64(extra, packed, full, offset)
        if name in seen:
            report.add(DANGER, name, "two entries with the same name",
                       "different programs would read different ones")  # fmt: skip
        seen.add(name)
        out.append(Entry(name, method, packed, full, offset))
        i += 46 + nn + ne + nc
    if not out:
        raise Broken("the zip has no directory")
    return out


def _zip64(extra: bytes, packed: int, full: int, offset: int) -> tuple[int, int, int]:
    i = 0
    while i + 4 <= len(extra):
        tag, n = struct.unpack("<HH", extra[i : i + 4])
        if tag == 1:
            body, j = extra[i + 4 : i + 4 + n], 0
            values = [full, packed, offset]
            for k, v in enumerate(values):
                if v == 0xFFFFFFFF and j + 8 <= len(body):
                    values[k] = struct.unpack("<Q", body[j : j + 8])[0]
                    j += 8
            full, packed, offset = values
        i += 4 + n
    return packed, full, offset


def entry_start(f, e: Entry) -> tuple[int, str]:
    """Where an entry's data begins, and the name written next to it."""
    f.seek(e.offset)
    h = f.read(30)
    if len(h) < 30 or h[:4] != b"PK\3\4":
        raise Broken("a zip entry points at the wrong place")
    nn, ne = struct.unpack("<HH", h[26:30])
    return e.offset + 30 + nn + ne, f.read(nn).decode("utf-8", "replace")


class Window(io.RawIOBase):
    """Part of a file, seen as a file. Nothing is read until it is needed."""

    def __init__(self, f, start: int, size: int):
        self.f, self.start, self.size, self.pos = f, start, size, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, n, whence=0):
        self.pos = max(0, n + (0 if whence == 0 else self.pos if whence == 1 else self.size))
        return self.pos

    def readinto(self, b):
        n = max(0, min(len(b), self.size - self.pos))
        self.f.seek(self.start + self.pos)
        data = self.f.read(n)
        b[: len(data)] = data
        self.pos += len(data)
        return len(data)


def open_entry(f, e: Entry):
    start, _ = entry_start(f, e)
    if e.method == 0:
        return io.BufferedReader(Window(f, start, e.packed), 1 << 16)
    if e.packed > MAX_PART:
        raise Broken("a compressed part is too big to unpack")
    f.seek(start)
    data = f.read(e.packed)
    if e.method == 8:
        return io.BytesIO(unpack(data, zlib.decompressobj(-15)))
    if e.method == 12:
        return io.BytesIO(unpack(data, bz2.BZ2Decompressor()))
    raise Broken(f"zip compression method {e.method} is not supported")


def unpack(data: bytes, d, limit: int = MAX_PART) -> bytes:
    """Decompress with a limit, keeping whatever came out before any error."""
    try:
        out = d.decompress(data, limit)
    except (zlib.error, OSError, EOFError, lzma.LZMAError) as e:
        raise Broken(f"cannot decompress it: {e}") from None
    if len(out) >= limit:
        raise Broken("it unpacks to too much data")
    return out


def scan_zip(report: Report, f, where: str, depth: int) -> None:
    entries = zip_entries(f, report)
    names = [e.name for e in entries]
    if any(n.endswith("/data.pkl") or n == "data.pkl" for n in names):
        report.kind = "PyTorch"
    elif all(n.endswith(".npy") for n in names):
        report.kind = "NumPy archive"
    elif "config.json" in names and "metadata.json" in names:
        report.kind = "Keras"
    elif report.kind == "unknown":
        report.kind = "zip"
    if any("/code/" in n and n.endswith(".py") for n in names):
        report.notes.append("contains TorchScript code, which this tool does not judge")
    for e in entries:
        label = f"{where}:{e.name}" if where else e.name
        if e.name.startswith("/") or ".." in e.name.split("/"):
            report.add(DANGER, label, "a path that leaves the folder",
                       "unpacking it could overwrite files")  # fmt: skip
        if e.name.endswith("/"):
            continue
        if re.search(r"(^|/)data/\d+$", e.name) and report.kind == "PyTorch":
            continue  # raw tensor bytes; PyTorch never unpickles these
        try:
            _, local = entry_start(f, e)
            if local != e.name:
                report.add(DANGER, label, f"also calls itself {local!r}",
                           "different programs would read different things")  # fmt: skip
            with open_entry(f, e) as part:
                if report.kind == "Keras" and e.name == "config.json":
                    scan_keras_config(report, part.read(MAX_PART), label)
                else:
                    scan_part(report, part, label, depth + 1)
        except Broken as err:
            report.add(UNKNOWN, label, str(err), "this part could not be examined")


def scan_tar(report: Report, f, where: str, depth: int) -> None:
    report.kind = "tar" if report.kind == "unknown" else report.kind
    try:
        with tarfile.open(fileobj=f, mode="r:") as tar:
            for m in tar:
                label = f"{where}:{m.name}" if where else m.name
                leaves = m.name.startswith("/") or ".." in m.name.split("/")
                if leaves or ((m.issym() or m.islnk()) and m.linkname.startswith(("/", ".."))):
                    report.add(DANGER, label, "a path that leaves the folder",
                               "unpacking it could overwrite files")  # fmt: skip
                if m.isfile():
                    scan_part(report, tar.extractfile(m), label, depth + 1)
    except (tarfile.TarError, EOFError, OSError) as e:
        report.add(UNKNOWN, where or "file", f"broken tar: {e}", "the rest could not be examined")


def scan_npy(report: Report, f, where: str) -> None:
    f.seek(6)
    major = f.read(2)[0]
    n = struct.unpack("<H", f.read(2))[0] if major == 1 else struct.unpack("<I", f.read(4))[0]
    header = f.read(min(n, 1 << 20)).decode("latin1")
    if report.kind == "unknown":
        report.kind = "NumPy array"
    if re.search(r"['\"][|<>=]?O\d*['\"]", header):
        scan_pickles(report, f, where)
    elif where not in report.parts:
        report.parts.append(where)


# --- formats that should not be able to run code ----------------------------


def scan_safetensors(report: Report, f, where: str, size: int) -> None:
    report.kind = "safetensors"
    report.parts.append(where)
    f.seek(0)
    n = struct.unpack("<Q", f.read(8))[0]
    problem = None
    try:
        header = json.loads(f.read(n))
        spans = sorted(v["data_offsets"] for k, v in header.items() if k != "__metadata__")
        at = 0
        for a, b in spans:
            if a != at or b < a:
                problem = "tensors overlap or leave gaps"
                break
            at = b
        if problem is None and 8 + n + at != size:
            problem = "the size does not match the header"
    except (ValueError, KeyError, TypeError, AttributeError):
        problem = "the header is not valid"
    if problem:
        report.add(UNKNOWN, where, problem, "a correct safetensors file never has this")


UNSAFE_TEMPLATE = re.compile(r"__\w+__|\|\s*attr\b|\b(?:cycler|joiner|lipsum)\b")
GGUF_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def scan_gguf(report: Report, f, where: str) -> None:
    """GGUF is data, except that it can carry a Jinja template, which is code."""
    report.kind = "GGUF"
    report.parts.append(where)
    f.seek(4)

    def num(fmt):
        b = f.read(struct.calcsize(fmt))
        if len(b) != struct.calcsize(fmt):
            raise Broken("the header ends too early")
        return struct.unpack(fmt, b)[0]

    def text() -> str:
        n = num("<Q")
        if n > 1 << 26:
            raise Broken("an impossible length in the header")
        return f.read(n).decode("utf-8", "replace")

    def value(kind: int, depth: int = 0):
        if kind == 8:
            return text()
        if kind == 9:
            inner, n = num("<I"), num("<Q")
            if n > 1 << 26 or depth > 4:
                raise Broken("an impossible length in the header")
            if inner in GGUF_SIZES:
                f.seek(n * GGUF_SIZES[inner], 1)
                return None
            return [value(inner, depth + 1) for _ in range(n)]
        if kind not in GGUF_SIZES:
            raise Broken("an unknown type in the header")
        f.seek(GGUF_SIZES[kind], 1)
        return None

    try:
        num("<I")
        _, count = num("<Q"), num("<Q")
        for _ in range(min(count, 1 << 16)):
            key = text()
            v = value(num("<I"))
            if "chat_template" in key and isinstance(v, str):
                bad = UNSAFE_TEMPLATE.search(v)
                if bad:
                    report.add(DANGER, f"{where}: {key}", f"a template that uses {bad[0]!r}",
                               "templates use this to run code")  # fmt: skip
    except Broken as e:
        report.add(UNKNOWN, where, str(e), "the header could not be read")


def scan_keras_config(report: Report, data: bytes, where: str) -> None:
    report.parts.append(where)
    try:
        config = json.loads(data)
    except ValueError:
        report.add(UNKNOWN, where, "the model description is not valid", "it could not be read")
        return
    todo = [config]
    while todo:
        x = todo.pop()
        if isinstance(x, dict):
            if x.get("class_name") in ("Lambda", "__lambda__"):
                report.add(DANGER, where, "a Lambda layer", "it contains compiled Python code")
            module = x.get("module")
            if isinstance(module, str) and module.split(".")[0] not in ("keras", "builtins"):
                report.add(UNKNOWN, where, f"import {module}.{x.get('class_name')}",
                           "not part of Keras")  # fmt: skip
            todo += x.values()
        elif isinstance(x, list):
            todo += x


# --- entry points -----------------------------------------------------------

COMPRESSED = [
    (b"\x1f\x8b", "gzip", lambda: zlib.decompressobj(31)),
    (b"\x78", "zlib", lambda: zlib.decompressobj()),
    (b"BZh", "bz2", bz2.BZ2Decompressor),
    (b"\xfd7zXZ\0", "xz", lzma.LZMADecompressor),
    (b"\x5d\0\0", "lzma", lzma.LZMADecompressor),
]
OPAQUE = [(b"7z\xbc\xaf\x27\x1c", "7z"), (b"Rar!", "rar"), (b"\x04\x22\x4d\x18", "lz4"),
          (b"\x28\xb5\x2f\xfd", "zstd"), (b"\x89HDF\r\n\x1a\n", "HDF5")]  # fmt: skip


def scan_part(report: Report, f, where: str, depth: int) -> None:
    """Work out what some bytes are and examine them. Stays quiet about plain data."""
    if depth > MAX_DEPTH:
        report.add(UNKNOWN, where, "files nested too deeply", "this part was not examined")
        return
    size = f.seek(0, 2)
    f.seek(0)
    head = f.read(512)
    f.seek(0)
    top = depth == 0
    label = where or "file"
    try:
        if head[:4] in (b"PK\3\4", b"PK\5\6"):
            return scan_zip(report, f, where, depth)
        if head[:6] == b"\x93NUMPY":
            return scan_npy(report, f, label)
        if head[257:262] == b"ustar":
            return scan_tar(report, f, where, depth)
        if head[:4] == b"GGUF":
            return scan_gguf(report, f, label)
        if size > 8 and head[8:9] == b"{" and struct.unpack("<Q", head[:8])[0] <= size:
            return scan_safetensors(report, f, label, size)
        for magic, name in OPAQUE:
            if head.startswith(magic):
                report.kind = name if top else report.kind
                report.add(UNKNOWN, label, f"{name} data", "this tool cannot look inside it")
                return
        for magic, name, make in COMPRESSED:
            if head.startswith(magic):
                try:
                    inner = unpack(f.read(MAX_PART), make())
                except Broken:
                    if name == "zlib":  # two bytes are weak evidence
                        f.seek(0)
                        break
                    raise
                report.notes.append(f"{label}: compressed with {name}")
                return scan_part(report, io.BytesIO(inner), where, depth + 1)
        if looks_like_pickle(head):
            named = re.search(r"\.(pkl|pickle|p|joblib|pt|pth|ckpt|bin|dat|data)$", where)
            sure = head[0] == 0x80 and (top or bool(named))
            if sure:
                report.kind = "pickle" if report.kind == "unknown" else report.kind
                return scan_pickles(report, f, label)
            if examine_pickle(report, f, label, sure=False) is not None:
                report.kind = "pickle" if report.kind == "unknown" else report.kind
                return
    except Broken as e:
        report.add(UNKNOWN, label, str(e), "this part could not be examined")
        return
    # A zip may have other data in front of it, and is still opened as a zip.
    f.seek(max(0, size - 65_557))
    if b"PK\5\6" in f.read():
        try:
            scan_zip(report, f, where, depth)
            report.add(UNKNOWN, label, "data in front of a zip file", "it may be hiding something")
            return
        except Broken:
            pass
    if top:
        report.add(UNKNOWN, label, "a kind of file this tool does not know",
                   "nothing was checked")  # fmt: skip


def scan_stream(f, name: str) -> Report:
    report = Report(name)
    scan_part(report, f, "", 0)
    return report


def scan_path(path: str | Path) -> Report:
    with open(path, "rb") as f:
        return scan_stream(f, str(path))
