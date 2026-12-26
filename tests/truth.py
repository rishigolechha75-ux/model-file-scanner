"""Ground truth: Python's own unpicklers, with every import replaced by a recorder.

Nothing real is ever imported or called, so any bytes are safe to feed in.
"""

import io
import pickle
from _compat_pickle import IMPORT_MAPPING, NAME_MAPPING


class Recorder:
    """Stands in for whatever the pickle imports, and logs how it is used."""

    def __init__(self, log, label):
        self.__dict__.update(log=log, label=label)

    def __call__(self, *args, **kwargs):
        self.log.append(("call", self.label))
        return Recorder(self.log, "result")

    def __setstate__(self, state):
        self.log.append(("setstate", self.label))

    def __setitem__(self, k, v):
        pass

    def append(self, v):
        pass

    def extend(self, v):
        pass

    def add(self, v):
        pass


def modern(module: str, name: str) -> str:
    """Translate Python 2 names, which Python does after the point we record at."""
    if (module, name) in NAME_MAPPING:
        module, name = NAME_MAPPING[module, name]
    return f"{IMPORT_MAPPING.get(module, module)}.{name}"


class Strict(io.BytesIO):
    """Refuses a last line that is cut off, as the C unpickler does.

    The pure-Python one accepts it and drops the last letter of the name.
    """

    def readline(self, size=-1):
        data = super().readline(size)
        if not data.endswith(b"\n"):
            raise EOFError
        return data


def _make(base):
    class Watched(base):
        def __init__(self, data, log):
            super().__init__(Strict(data))
            self.watched = log

        def find_class(self, module, name):
            label = modern(module, name)
            self.watched.append(("import", label))
            return Recorder(self.watched, label)

        def persistent_load(self, pid):
            self.watched.append(("persistent", ""))
            return Recorder(self.watched, "result")

    return Watched


C = _make(pickle.Unpickler)
PURE = _make(pickle._Unpickler)


def record(data: bytes, unpickler=C) -> tuple[list, bool]:
    """What Python would do with ``data``, and whether it got to the end."""
    log: list = []
    try:
        unpickler(data, log).load()
        return log, True
    except Exception:  # noqa: BLE001 - broken input is expected
        return log, False
