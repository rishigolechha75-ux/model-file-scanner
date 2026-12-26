"""Copies the tensors out of a PyTorch file into a safetensors file, running nothing.

A PyTorch checkpoint describes each tensor as a call to ``_rebuild_tensor_v2``
with a storage, an offset, a shape and strides. The machine has already read all
of that, so the numbers can be copied straight across.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

from .machine import Broken, Machine
from .scan import open_entry, zip_entries
from .values import Call, Dict, Global

TYPES = {
    "DoubleStorage": ("F64", 8), "FloatStorage": ("F32", 4), "HalfStorage": ("F16", 2),
    "BFloat16Storage": ("BF16", 2), "LongStorage": ("I64", 8), "IntStorage": ("I32", 4),
    "ShortStorage": ("I16", 2), "CharStorage": ("I8", 1), "ByteStorage": ("U8", 1),
    "BoolStorage": ("BOOL", 1),
}  # fmt: skip


class CannotConvert(Exception):
    pass


def tensors(value, prefix: str = "") -> dict[str, Call]:
    """Every tensor in a tree of dicts, named by its path."""
    out: dict[str, Call] = {}
    if isinstance(value, Call) and isinstance(value.func, Global):
        name = str(value.func)
        if name in ("torch._utils._rebuild_tensor_v2", "torch._utils._rebuild_tensor"):
            return {prefix: value}
        if name.startswith("torch._utils._rebuild_parameter"):
            return tensors(value.args[0], prefix)
        if name == "collections.OrderedDict":
            pairs = list(value.items)
            if value.args and isinstance(value.args[0], list):
                pairs = [tuple(p) for p in value.args[0]] + pairs
            return tensors(Dict(pairs), prefix)
    if isinstance(value, Dict):
        for k, v in value.pairs:
            out |= tensors(v, f"{prefix}.{k}" if prefix else str(k))
    return out


def copy_strided(data: bytes, width: int, offset: int, shape, stride) -> bytes:
    """The elements of a view in row order, as one block."""
    count = 1
    for n in shape:
        count *= n
    if count == 0:
        return b""
    last = offset + sum((n - 1) * s for n, s in zip(shape, stride, strict=True))
    if offset < 0 or any(s < 0 for s in stride) or (last + 1) * width > len(data):
        raise CannotConvert("a tensor reaches outside its data")
    want, straight = 1, True
    for n, s in zip(reversed(shape), reversed(stride), strict=True):
        if n != 1 and s != want:
            straight = False
        want *= n
    if straight:
        return data[offset * width : (offset + count) * width]
    if count > 1 << 28:
        raise CannotConvert("a tensor view is too big")
    positions = [offset]
    for n, s in zip(shape, stride, strict=True):
        positions = [p + i * s for p in positions for i in range(n)]
    return b"".join(data[p * width : (p + 1) * width] for p in positions)


def convert(source: str | Path, target: str | Path) -> int:
    """Write ``target`` and return how many tensors it has."""
    with open(source, "rb") as f:
        try:
            entries = {e.name: e for e in zip_entries(f, _Ignore())}
            pickle = next(n for n in entries if n.endswith("/data.pkl"))
            with open_entry(f, entries[pickle]) as part:
                trace = Machine(part).run()
        except (Broken, StopIteration):
            raise CannotConvert("this is not a PyTorch zip file") from None
        if trace.error:
            raise CannotConvert(trace.error)
        found = tensors(trace.result)
        if not found:
            raise CannotConvert("there are no tensors in it")
        root = pickle[: -len("data.pkl")]
        header: dict = {}
        plans, at = [], 0
        for name, call in found.items():
            storage, offset, shape, stride = call.args[:4]
            pid = storage.args if isinstance(storage, Call) else None
            if not (isinstance(pid, tuple) and len(pid) >= 3 and isinstance(pid[1], Global)):
                raise CannotConvert(f"{name} has a kind of storage this tool does not know")
            if pid[1].name not in TYPES or name in header:
                raise CannotConvert(f"{name} cannot be stored as safetensors")
            kind, width = TYPES[pid[1].name]
            size = width
            for n in shape:
                size *= n
            header[name] = {"dtype": kind, "shape": list(shape), "data_offsets": [at, at + size]}
            plans.append((f"{root}data/{pid[2]}", width, offset, shape, stride))
            at += size
        text = json.dumps(header).encode()
        text += b" " * (-len(text) % 8)
        with open(target, "wb") as out:
            out.write(struct.pack("<Q", len(text)) + text)
            for entry, width, offset, shape, stride in plans:
                if entry not in entries:
                    raise CannotConvert(f"{entry} is missing")
                with open_entry(f, entries[entry]) as part:
                    out.write(copy_strided(part.read(), width, offset, shape, stride))
    return len(found)


class _Ignore:
    def add(self, *_):
        pass
