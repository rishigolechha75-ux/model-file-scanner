"""Decides whether what a file would do is known to be harmless.

The rule is an allowlist. Anything not on it is reported, because there are far
too many functions in a Python installation that run code in a roundabout way to
list them all. The list of known dangers is only used to give a better
explanation; leaving something off it never makes a file look safe.
"""

from __future__ import annotations

import re

from .values import Call, Global, show

SAFE, UNKNOWN, DANGER = "safe", "unknown", "dangerous"
ORDER = {SAFE: 0, UNKNOWN: 1, DANGER: 2}

_ALLOWED = {
    "builtins": "set frozenset dict list tuple int float complex bytearray bytes str bool "
    "slice range object NoneType",
    "collections": "OrderedDict defaultdict Counter deque",
    "copyreg": "_reconstructor",
    "_codecs": "encode",
    "datetime": "datetime date time timedelta timezone",
    "decimal": "Decimal",
    "fractions": "Fraction",
    "uuid": "UUID",
    "argparse": "Namespace",
    "types": "SimpleNamespace",
    "pathlib": "Path PosixPath WindowsPath PurePath PurePosixPath PureWindowsPath",
    "numpy": "dtype ndarray bool_ bool int8 int16 int32 int64 uint8 uint16 uint32 uint64 float16 "
    "float32 float64 complex64 complex128 str_ bytes_ matrix",
    "numpy.core.multiarray": "_reconstruct scalar",
    "numpy._core.multiarray": "_reconstruct scalar",
    "numpy.core.numeric": "_frombuffer",
    "numpy._core.numeric": "_frombuffer",
    "numpy.random._pickle": "__randomstate_ctor __generator_ctor __bit_generator_ctor",
    "numpy.random.bit_generator": "SeedSequence __pyx_unpickle_SeedSequence",
    "numpy.random._mt19937": "MT19937",
    "numpy.random._pcg64": "PCG64",
    "numpy.random.mtrand": "RandomState",
    "scipy.sparse._csr": "csr_matrix csr_array",
    "scipy.sparse._csc": "csc_matrix csc_array",
    "scipy.sparse.csr": "csr_matrix",
    "scipy.sparse.csc": "csc_matrix",
    "joblib.numpy_pickle": "NumpyArrayWrapper",
    "sklearn.externals.joblib.numpy_pickle": "NumpyArrayWrapper",
    "sklearn.tree._tree": "Tree",
    "sklearn._loss._loss": "CyHalfBinomialLoss CyHalfSquaredError CyAbsoluteError CyPinballLoss "
    "CyHuberLoss CyHalfPoissonLoss CyHalfGammaLoss CyHalfTweedieLoss "
    "CyHalfTweedieLossIdentity CyHalfMultinomialLoss CyExponentialLoss",
    "torch": "Size device Tensor Generator BoolStorage ByteStorage CharStorage ShortStorage "
    "IntStorage LongStorage HalfStorage FloatStorage DoubleStorage BFloat16Storage "
    "ComplexFloatStorage ComplexDoubleStorage QInt8Storage QUInt8Storage QInt32Storage "
    "bool uint8 int8 int16 int32 int64 float16 float32 float64 bfloat16 complex64 complex128 "
    "strided per_tensor_affine per_channel_affine",
    "torch.storage": "_load_from_bytes_not_allowed UntypedStorage TypedStorage",
    "torch._utils": "_rebuild_tensor _rebuild_tensor_v2 _rebuild_tensor_v3 _rebuild_parameter "
    "_rebuild_parameter_with_state _rebuild_qtensor _rebuild_sparse_tensor "
    "_rebuild_device_tensor_from_numpy _rebuild_meta_tensor_no_storage",
    "torch._tensor": "_rebuild_from_type_v2",
    "torch.nn.parameter": "Parameter Buffer",
    "torch.serialization": "_get_layout",
}
ALLOWED = {(m, n) for m, names in _ALLOWED.items() for n in names.split()}
ALLOWED.discard(("torch.storage", "_load_from_bytes_not_allowed"))

# Ordinary classes from these libraries may be created and given their saved
# state, which is what pickling a model does. Calling them with arguments chosen
# by the file is a different matter and is not covered.
CLASS_LIBRARIES = ("sklearn.", "torch.nn.modules.", "torch.optim.", "transformers.",
                   "sentence_transformers.", "tokenizers.")  # fmt: skip
CLASS_NAME = re.compile(r"_?[A-Z][A-Za-z0-9]*")
NOT_CLASSES = re.compile(r"(^|\.)_?(tests?|testing|externals|datasets|utils\._testing)(\.|$)")

DANGERS = {
    "runs a program": "os posix nt subprocess pty commands multiprocessing asyncio.subprocess "
    "distutils.spawn pip setuptools",
    "runs Python code": "runpy code codeop timeit bdb pdb cProfile profile trace doctest types "
    "marshal importlib imp pkgutil zipimport cloudpickle dill idlelib numpy.testing "
    "numpy.f2py lib2to3 ensurepip venv",
    "loads another pickle or model": "pickle _pickle shelve joblib torch.hub torch.jit torch.load "
    "torch.storage torch.serialization torch.package pandas numpy.load",
    "talks to the network": "socket ssl http urllib requests httpx aiohttp ftplib smtplib "
    "webbrowser xmlrpc",
    "reads or writes files": "shutil tempfile io fileinput linecache pathlib logging",
    "calls native code": "ctypes cffi _ctypes",
    "reaches into the interpreter": "sys gc inspect operator _operator atexit signal threading "
    "_thread builtins functools",
}
BUILTIN_DANGERS = {
    "eval": "runs Python code",
    "exec": "runs Python code",
    "compile": "runs Python code",
    "execfile": "runs Python code",
    "__import__": "imports any module",
    "open": "reads or writes files",
    "getattr": "can reach any function by name",
    "setattr": "can replace any function",
    "input": "waits for typing",
    "breakpoint": "starts a debugger",
}


def _danger(g: Global) -> str | None:
    if g.module in ("builtins", "__builtin__"):
        return BUILTIN_DANGERS.get(g.name.split(".")[0])
    full = f"{g.module}.{g.name}"
    for why, modules in DANGERS.items():
        for m in modules.split():
            if full == m or full.startswith(m + "."):
                return why
    # torch.serialization.os.system: a module reached through another module.
    parts = full.split(".")
    if {"os", "subprocess", "sys", "builtins", "__builtins__", "__globals__"} & set(parts[1:]):
        return "reaches a dangerous module through a harmless one"
    return None


def is_library_class(g: Global) -> bool:
    return (
        g.module.startswith(CLASS_LIBRARIES)
        and CLASS_NAME.fullmatch(g.name) is not None
        and not NOT_CLASSES.search(g.module)
    )


def judge(event) -> tuple[str, str] | None:
    """A verdict and reason for one event, or None if it is harmless."""
    target = event.target
    if event.kind == "import":
        if target.module == "?":
            return DANGER, "works out what to import while loading"
        if (target.module, target.name) in ALLOWED or is_library_class(target):
            return None
        why = _danger(target)
        return (DANGER, why) if why else (UNKNOWN, "not on the list of things known to be safe")
    if event.kind == "call" and isinstance(target, Global) and is_library_class(target):
        if (target.module, target.name) not in ALLOWED:
            return UNKNOWN, "calls a library class with arguments chosen by the file"
    if event.kind in ("call", "new") and isinstance(target, Call):
        return DANGER, "calls something that was returned by another call"
    if event.kind == "setstate" and isinstance(target, Global):
        return DANGER, "changes an imported function or class"
    return None


def describe(event) -> str:
    """What the event would do, as Python-like text."""
    if event.kind == "import":
        if event.target.module == "?":
            return f"import {show(event.args)}"
        return f"import {event.target}"
    if event.kind == "setstate":
        return f"set the state of {show(event.target)}"
    return show(Call(event.target, event.args))
