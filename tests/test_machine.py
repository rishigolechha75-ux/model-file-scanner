import io
import pickle

import pytest

from bench.fuzz import program as random_program
from bench.fuzz import shard
from mfs.machine import run
from mfs.values import Call, Global, show


def targets(data):
    return [(e.kind, str(e.target)) for e in run(data).events if isinstance(e.target, Global)]


def test_a_call_is_written_down_and_not_made(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    t = run(b"cos\nmkdir\n(S'FIRED'\ntR.")
    assert not list(tmp_path.iterdir())
    assert isinstance(t.result, Call) and show(t.result) == "os.mkdir('FIRED')"


@pytest.mark.parametrize("value", [
    None, True, 1.5, 1 << 90, -7, "text \u20b9 \ud83d", b"bytes", (1, (2,)), [1, [2]], (),
    "a" * 300,
])  # fmt: skip
@pytest.mark.parametrize("protocol", range(6))
def test_plain_values_come_out_right(value, protocol):
    t = run(pickle.dumps(value, protocol))
    if isinstance(value, bytes) and protocol < 3:
        assert targets(pickle.dumps(value, protocol))[0] == ("import", "_codecs.encode")
    else:
        assert t.result == value and t.finished and not t.events


def test_python_2_names_are_translated():
    assert targets(b"c__builtin__\nexec\n.") == [("import", "builtins.exec")]


def test_what_happens_before_a_break_is_kept():
    t = run(b"cos\nsystem\n(S'x'\ntR\xff")
    assert t.error and len(t.events) == 2


def test_an_import_whose_name_is_computed():
    t = run(b"\x80\x04cbuiltins\nstr\n)R\x8c\x06system\x93.")
    assert t.events[-1].target == Global("?", "?")


def test_instruction_across_a_frame_edge():
    # The same bytes give 7 from memory and an error from a file.
    data = b"\x80\x04\x95\x03" + b"\0" * 7 + b"NX\x03\0\0\0abcK\x07."
    assert pickle.loads(data) == 7
    with pytest.raises(pickle.UnpicklingError):
        pickle.load(io.BytesIO(data))
    assert run(data).crosses_frame
    assert not run(pickle.dumps(list(range(100000)), 5)).crosses_frame


def test_a_huge_claimed_length_costs_nothing():
    for data in (b"B\xff\xff\xff\xffx", b"\x8e" + b"\xff" * 7 + b"\x7fx", b"X\xff\xff\xff\x7fx"):
        assert run(data).error


def test_nothing_is_missed_on_random_programs():
    r = shard((9_000_000, 8000), watch_memory=False)
    assert r["problems"] == [] and r["stats"]["imports or calls something"] > 1000


def test_any_bytes_give_a_report():
    import random

    for seed in range(3000):
        run(random_program(random.Random(seed))[seed % 7 :])
