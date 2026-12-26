"""Runs a pickle without running it.

A pickle is a small program for a stack machine. Most of its instructions build
plain data. A few import things and call them, and those are how a model file
runs code. This machine follows every instruction, but where Python would import
or call something, it writes down what would have happened and carries on with a
placeholder.

It is deliberately more forgiving than Python. Where Python would stop with an
error, it usually keeps going, so it can report too much but not too little.
"""

from __future__ import annotations

import io
import struct
from codecs import decode, escape_decode
from dataclasses import dataclass, field

try:
    from _compat_pickle import IMPORT_MAPPING, NAME_MAPPING
except ImportError:  # pragma: no cover
    IMPORT_MAPPING, NAME_MAPPING = {}, {}

from .values import Blob, Call, Dict, Global, Set, Unknown

MAX_OPS = 50_000_000
MAX_ITEM = 1 << 31
SKIP_OVER = 1 << 20


class Broken(Exception):
    """The bytes stop making sense as a pickle here."""


class _Mark:
    pass


MARK = _Mark()


@dataclass
class Event:
    """One thing the file would do, in order."""

    kind: str  # import, call, new, setstate, persistent, extension
    target: object
    args: object = None
    at: int = 0  # byte offset of the instruction


@dataclass
class Trace:
    events: list[Event] = field(default_factory=list)
    result: object = None
    error: str | None = None
    ops: int = 0
    start: int = 0
    end: int = 0
    protocol: int = 0
    crosses_frame: bool = False  # Python versions would disagree about what this file says

    @property
    def finished(self) -> bool:
        return self.error is None


class Machine:
    """Executes one pickle from ``f``, which needs read, readline, seek and tell.

    ``after_build`` lets a file format step in after an object gets its state.
    joblib needs this: it puts raw array data in the middle of the pickle.
    """

    def __init__(self, f, after_build=None):
        self.f = f
        self.after_build = after_build
        self.stack: list = []
        self.memo: dict[int, object] = {}
        self.t = Trace(start=f.tell())
        self.frame_end = 0

    # -- reading ------------------------------------------------------------

    def take(self, n: int) -> bytes:
        if n < 0 or n > MAX_ITEM:
            raise Broken(f"impossible length {n}")
        data = self.f.read(n)
        if len(data) != n:
            raise Broken("the file ends in the middle of an instruction")
        return data

    def data(self, n: int):
        """Bytes for the program to keep. Long ones are weights, and are skipped."""
        if n <= SKIP_OVER:
            return self.take(n)
        end = self.f.tell() + n
        self.f.seek(end - 1)
        if len(self.f.read(1)) != 1:  # also stops a length bigger than the file
            raise Broken("the file ends in the middle of an instruction")
        return Blob(n)

    def line(self) -> bytes:
        data = self.f.readline(1 << 24)
        if not data.endswith(b"\n"):
            raise Broken("the file ends in the middle of an instruction")
        return data[:-1]

    def number(self, fmt: str) -> int:
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    # -- stack --------------------------------------------------------------

    def push(self, v) -> None:
        self.stack.append(v)

    def pop(self):
        if not self.stack or self.stack[-1] is MARK:
            raise Broken("an instruction needs a value that is not there")
        return self.stack.pop()

    def top(self):
        if not self.stack or self.stack[-1] is MARK:
            raise Broken("an instruction needs a value that is not there")
        return self.stack[-1]

    def to_mark(self) -> list:
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i] is MARK:
                items = self.stack[i + 1 :]
                del self.stack[i:]
                return items
        raise Broken("an instruction needs a mark that is not there")

    def note(self, kind: str, target, args=None) -> None:
        self.t.events.append(Event(kind, target, args, self.at))

    # -- the interesting instructions ---------------------------------------

    def find(self, module, name) -> object:
        """An import. Old protocols use Python 2 names, which Python 3 translates."""
        if not isinstance(module, str) or not isinstance(name, str):
            if isinstance(module, Unknown | Call) or isinstance(name, Unknown | Call):
                g = Global("?", "?")  # the name is worked out while loading
                self.note("import", g, (module, name))
                return g
            raise Broken("an import needs two strings")
        if self.t.protocol < 3:
            if (module, name) in NAME_MAPPING:
                module, name = NAME_MAPPING[module, name]
            elif module in IMPORT_MAPPING:
                module = IMPORT_MAPPING[module]
        g = Global(module, name)
        self.note("import", g)
        return g

    def call(self, func, args, how="call", kwargs=None):
        if not isinstance(func, Global | Call | Unknown):
            raise Broken("it calls something that is not a function")
        self.note("new" if how == "new" else "call", func, args)
        return Call(func, args, how, kwargs)

    def build(self) -> None:
        state = self.pop()
        obj = self.top()
        self.note("setstate", obj, state)
        if isinstance(obj, Call):
            obj.state = state
            if self.after_build:
                here = self.f.tell()
                replacement = self.after_build(self, obj)
                if replacement is not None:
                    self.stack[-1] = replacement
                    # Raw data was skipped. joblib closes the frame before it.
                    if self.frame_end != here and self.at < self.frame_end:
                        self.t.crosses_frame = True
                    self.at = self.f.tell()

    def add_pairs(self, obj, flat: list) -> None:
        pairs = list(zip(flat[::2], flat[1::2], strict=False))
        if isinstance(obj, Dict):
            obj.pairs += pairs
        elif isinstance(obj, Call):
            obj.items += pairs

    def add_items(self, obj, items: list) -> None:
        if isinstance(obj, list):
            obj += items
        elif isinstance(obj, Call | Set):
            obj.items += items

    def extension(self, code: int):
        g = Global("copyreg", f"extension {code}")
        self.note("import", g)
        return g

    # -- main loop ----------------------------------------------------------

    def run(self) -> Trace:
        t = self.t
        self.at = t.start
        try:
            while True:
                self.at = self.f.tell()
                op = self.f.read(1)
                if not op:
                    raise Broken("the file ends before the pickle does")
                t.ops += 1
                if t.ops > MAX_OPS:
                    raise Broken("too many instructions")
                if op == b".":
                    t.result = self.pop()
                    break
                handler = OPS.get(op)
                if handler is None:
                    raise Broken(f"unknown instruction {op!r}")
                handler(self)
                if self.at < self.frame_end < self.f.tell():
                    t.crosses_frame = True
        except Broken as e:
            t.error = str(e)
        except (ValueError, UnicodeError, struct.error, OverflowError, MemoryError) as e:
            t.error = f"bad data: {type(e).__name__}"
        t.end = self.f.tell()
        if t.end < self.frame_end or self.at < self.frame_end < t.end:
            t.crosses_frame = True
        return t


# --- instruction table ------------------------------------------------------

OPS: dict[bytes, object] = {}


def op(code: bytes):
    def add(fn):
        OPS[code] = fn
        return fn

    return add


def constant(code: bytes, make) -> None:
    OPS[code] = lambda m: m.push(make(m))


def _digits(s: bytes, base: int = 10) -> int:
    return int(s.split(b"\0")[0], base)  # like C, Python stops at a zero byte


def _int_line(m: Machine):
    """A number Python might accept and we cannot read must not end the trace."""
    s = m.line()
    if s in (b"00", b"01"):
        return s == b"01"
    try:
        return _digits(s, 0)
    except ValueError:
        return Unknown()


def _long_line(m: Machine):
    s = m.line()
    try:
        return _digits(s[:-1] if s[-1:] == b"L" else s, 0)
    except ValueError:
        return Unknown()


def _float_line(m: Machine):
    try:
        return float(m.line())
    except ValueError:
        return Unknown()


def _string_line(m: Machine) -> str:
    s = m.line().strip()
    if len(s) < 2 or s[:1] != s[-1:] or s[:1] not in (b'"', b"'"):
        raise Broken("a string is not quoted")
    return escape_decode(s[1:-1])[0].decode("utf-8", "replace")


def _text(m: Machine, fmt: str) -> str:
    return m.take(m.number(fmt)).decode("utf-8", "surrogatepass")


def _old_text(m: Machine, fmt: str) -> str:
    return m.take(m.number(fmt)).decode("utf-8", "replace")


def _bytearray(m: Machine):
    data = m.data(m.number("<Q"))
    return data if isinstance(data, Blob) else bytearray(data)


def _signed(data: bytes) -> int:
    return int.from_bytes(data, "little", signed=True)


constant(b"N", lambda m: None)
constant(b"\x88", lambda m: True)
constant(b"\x89", lambda m: False)
constant(b"I", _int_line)
constant(b"J", lambda m: m.number("<i"))
constant(b"K", lambda m: m.number("<B"))
constant(b"M", lambda m: m.number("<H"))
constant(b"L", _long_line)
constant(b"\x8a", lambda m: _signed(m.take(m.number("<B"))))
constant(b"\x8b", lambda m: _signed(m.take(m.number("<i"))))
constant(b"F", _float_line)
constant(b"G", lambda m: m.number(">d"))
constant(b"S", _string_line)
constant(b"T", lambda m: _old_text(m, "<i"))
constant(b"U", lambda m: _old_text(m, "<B"))
constant(b"B", lambda m: m.data(m.number("<I")))
constant(b"C", lambda m: m.take(m.number("<B")))
constant(b"\x8e", lambda m: m.data(m.number("<Q")))
constant(b"\x96", lambda m: _bytearray(m))
constant(b"\x97", lambda m: Unknown())  # out-of-band buffer
constant(b"V", lambda m: decode(m.line(), "raw-unicode-escape"))
constant(b"X", lambda m: _text(m, "<I"))
constant(b"\x8c", lambda m: _text(m, "<B"))
constant(b"\x8d", lambda m: _text(m, "<Q"))
constant(b")", lambda m: ())
constant(b"]", lambda m: [])
constant(b"}", lambda m: Dict())
constant(b"\x8f", lambda m: Set([]))
constant(b"(", lambda m: MARK)
constant(b"t", lambda m: tuple(m.to_mark()))
constant(b"\x85", lambda m: (m.pop(),))
constant(b"l", lambda m: m.to_mark())
constant(b"2", lambda m: m.top())
constant(b"\x91", lambda m: Set(m.to_mark(), frozen=True))
constant(b"\x82", lambda m: m.extension(m.number("<B")))
constant(b"\x83", lambda m: m.extension(m.number("<H")))
constant(b"\x84", lambda m: m.extension(m.number("<i")))


@op(b"\x80")
def _proto(m: Machine) -> None:
    v = m.number("<B")
    if v > 5:
        raise Broken(f"unknown pickle protocol {v}")
    m.t.protocol = v


@op(b"\x95")
def _frame(m: Machine) -> None:
    """The next n bytes belong together.

    Python's C unpickler reads a frame in one go. If an instruction runs over the
    end of it, the bytes left over are dropped and reading continues somewhere
    else, but only when loading from a file and not from memory. So such a file
    can say two things at once. Nothing writes one by accident.
    """
    n = m.number("<Q")
    here = m.f.tell()
    if here < m.frame_end:
        m.t.crosses_frame = True
    m.frame_end = here + n


@op(b"\x98")
def _readonly(m: Machine) -> None:
    m.top()


@op(b"\x86")
def _tuple2(m: Machine) -> None:
    b, a = m.pop(), m.pop()
    m.push((a, b))


@op(b"\x87")
def _tuple3(m: Machine) -> None:
    c, b, a = m.pop(), m.pop(), m.pop()
    m.push((a, b, c))


@op(b"d")
def _dict(m: Machine) -> None:
    d = Dict()
    m.add_pairs(d, m.to_mark())
    m.push(d)


@op(b"0")
def _pop(m: Machine) -> None:
    if not m.stack:
        raise Broken("an instruction needs a value that is not there")
    m.stack.pop()  # popping a mark is allowed


@op(b"1")
def _pop_mark(m: Machine) -> None:
    m.to_mark()


@op(b"a")
def _append(m: Machine) -> None:
    v = m.pop()
    m.add_items(m.top(), [v])


@op(b"e")
def _appends(m: Machine) -> None:
    items = m.to_mark()
    m.add_items(m.top(), items)


OPS[b"\x90"] = _appends


@op(b"s")
def _setitem(m: Machine) -> None:
    v, k = m.pop(), m.pop()
    m.add_pairs(m.top(), [k, v])


@op(b"u")
def _setitems(m: Machine) -> None:
    items = m.to_mark()
    m.add_pairs(m.top(), items)


def _save(m: Machine, i: int) -> None:
    if i < 0:
        raise Broken("negative memo index")
    m.memo[i] = m.top()


def _load(m: Machine, i: int) -> None:
    if i not in m.memo:
        raise Broken("it refers to a value that was never saved")
    m.push(m.memo[i])


OPS[b"p"] = lambda m: _save(m, _digits(m.line()))
OPS[b"q"] = lambda m: _save(m, m.number("<B"))
OPS[b"r"] = lambda m: _save(m, m.number("<I"))
OPS[b"\x94"] = lambda m: _save(m, len(m.memo))
OPS[b"g"] = lambda m: _load(m, _digits(m.line()))
OPS[b"h"] = lambda m: _load(m, m.number("<B"))
OPS[b"j"] = lambda m: _load(m, m.number("<I"))


@op(b"c")
def _global(m: Machine) -> None:
    module = m.line().decode("utf-8")
    m.push(m.find(module, m.line().decode("utf-8")))


@op(b"\x93")
def _stack_global(m: Machine) -> None:
    name, module = m.pop(), m.pop()
    m.push(m.find(module, name))


@op(b"R")
def _reduce(m: Machine) -> None:
    args, func = m.pop(), m.pop()
    m.push(m.call(func, args))


@op(b"i")
def _inst(m: Machine) -> None:
    module = m.line().decode("ascii")
    name = m.line().decode("ascii")
    func = m.find(module, name)  # imported even if the arguments turn out to be missing
    m.push(m.call(func, tuple(m.to_mark())))


@op(b"o")
def _obj(m: Machine) -> None:
    items = m.to_mark()
    if not items:
        raise Broken("an instruction needs a value that is not there")
    m.push(m.call(items[0], tuple(items[1:])))


@op(b"\x81")
def _newobj(m: Machine) -> None:
    args, cls = m.pop(), m.pop()
    m.push(m.call(cls, args, "new"))


@op(b"\x92")
def _newobj_ex(m: Machine) -> None:
    kwargs, args, cls = m.pop(), m.pop(), m.pop()
    m.push(m.call(cls, args, "new", kwargs))


@op(b"P")
def _persid(m: Machine) -> None:
    pid = m.line().decode("ascii")
    m.note("persistent", pid)
    m.push(Call("persistent", pid, "persistent"))


@op(b"Q")
def _binpersid(m: Machine) -> None:
    pid = m.pop()
    m.note("persistent", pid)
    m.push(Call("persistent", pid, "persistent"))


OPS[b"b"] = Machine.build


def run(data: bytes, start: int = 0) -> Trace:
    """Trace one pickle held in memory."""
    f = io.BytesIO(data)
    f.seek(start)
    return Machine(f).run()
