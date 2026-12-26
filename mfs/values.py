"""What the pickle machine has on its stack: plain constants, or notes about work not done."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Global:
    """Something the file would import, such as ``os.system``."""

    module: str
    name: str

    def __str__(self) -> str:
        return f"{self.module}.{self.name}"


@dataclass(eq=False)
class Call:
    """The result of a call that would have been made."""

    func: object
    args: object
    how: str = "call"  # call, new (cls.__new__) or persistent
    kwargs: object = None
    state: object = None
    items: list = field(default_factory=list)  # added later with obj[k] = v or append


@dataclass(eq=False)
class Dict:
    """A dict, kept as pairs because its keys may be values we did not compute."""

    pairs: list = field(default_factory=list)

    def get(self, key, default=None):
        for k, v in reversed(self.pairs):
            if type(k) is type(key) and k == key:
                return v
        return default


@dataclass(eq=False)
class Set:
    items: list
    frozen: bool = False


@dataclass(frozen=True)
class Blob:
    """A long run of bytes that was skipped rather than read."""

    size: int

    def __repr__(self) -> str:
        return f"<{self.size:,} bytes>"


class Unknown:
    """A value that cannot be known without running the file."""

    def __repr__(self) -> str:
        return "?"


def show(v, depth: int = 0, limit: int = 160) -> str:
    """Readable, bounded text for a value. Never calls anything from the file."""
    if depth > 4:
        return "..."

    def many(xs, n=6):
        out = ", ".join(show(x, depth + 1, limit) for x in list(xs)[:n])
        return out + (", ..." if len(xs) > n else "")

    if isinstance(v, Global):
        text = str(v)
    elif isinstance(v, Call):
        args = many(v.args) if isinstance(v.args, tuple) else show(v.args, depth + 1)
        if v.kwargs is not None:
            args += f", **{show(v.kwargs, depth + 1)}"
        text = f"{show(v.func, depth + 1)}({args})"
    elif isinstance(v, Dict):
        inside = ", ".join(
            f"{show(k, depth + 1)}: {show(x, depth + 1)}" for k, x in v.pairs[:4]
        )
        text = "{" + inside + (", ..." if len(v.pairs) > 4 else "") + "}"
    elif isinstance(v, Set):
        text = "{" + many(v.items) + "}"
    elif isinstance(v, tuple):
        text = "(" + many(v) + ("," if len(v) == 1 else "") + ")"
    elif isinstance(v, list):
        text = "[" + many(v) + "]"
    elif isinstance(v, str | bytes | bytearray):
        text = repr(v if len(v) <= limit else v[:limit]) + ("..." if len(v) > limit else "")
    elif isinstance(v, int) and v.bit_length() > 256:
        text = f"<{v.bit_length()}-bit number>"
    else:
        text = repr(v)
    return text if len(text) <= 4 * limit else text[: 4 * limit] + "..."
