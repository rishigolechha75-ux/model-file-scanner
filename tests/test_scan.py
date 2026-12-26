import io
import json
import pickle
import struct
import zipfile

import joblib
import numpy as np
import pytest
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from bench import attacks
from mfs.policy import DANGER, SAFE, UNKNOWN
from mfs.scan import scan_path, scan_stream


def scan(data: bytes, name="file"):
    return scan_stream(io.BytesIO(data), name)


@pytest.fixture(scope="module")
def samples(tmp_path_factory):
    folder = tmp_path_factory.mktemp("attacks")
    old, attacks.OUT = attacks.OUT, folder
    index = attacks.build()
    attacks.OUT = old
    return folder, index


def test_every_attack_is_dangerous(samples):
    folder, index = samples
    missed = [n for n in index if scan_path(folder / n).verdict != DANGER]
    assert len(index) == 38 and missed == []


@pytest.mark.parametrize("name", ["os_system.pkl", "submodule.pkl", "joblib_after_array.joblib"])
def test_the_attacks_are_real(samples, name):
    folder, index = samples
    assert attacks.fires(folder / name, index[name][1])


@pytest.mark.parametrize("compress", [0, 3, ("xz", 3), ("bz2", 3)])
@pytest.mark.parametrize("make", [
    lambda: RandomForestClassifier(4), lambda: GradientBoostingClassifier(n_estimators=4),
    lambda: make_pipeline(StandardScaler(), RandomForestClassifier(3)),
])  # fmt: skip
def test_real_scikit_learn_models_are_safe(tmp_path, make, compress):
    x = np.random.default_rng(0).normal(size=(60, 4))
    model = make().fit(x, x[:, 0] > 0)
    joblib.dump(model, tmp_path / "m.joblib", compress=compress)
    (tmp_path / "m.pkl").write_bytes(pickle.dumps(model))
    for p in tmp_path.iterdir():
        r = scan_path(p)
        assert r.verdict == SAFE, r.findings


def test_joblib_arrays_of_every_kind(tmp_path):
    value = {
        "o": np.array(["a", None], dtype=object), "u": np.array(["h\u00e9"]), "b": np.array([b"x"]),
        "s": np.zeros(3, dtype=[("a", "f4"), ("b", "i8", 2)]), "e": np.zeros((0, 3)),
        "so": np.array([(1, "x")], dtype=[("a", "i4"), ("b", "O")]),
        "f": np.ones((3, 4), order="F"),
    }  # fmt: skip
    joblib.dump(value, tmp_path / "a.joblib")
    assert scan_path(tmp_path / "a.joblib").verdict == SAFE


def test_a_library_class_may_be_restored_but_not_called():
    restored = b"\x80\x04csklearn.svm._classes\nSVC\n)\x81}b."
    called = b"\x80\x04csklearn.svm._classes\nSVC\n)R."
    assert scan(restored).verdict == SAFE and scan(called).verdict == UNKNOWN


def test_unlisted_things_are_never_safe():
    assert scan(b"\x80\x04cmy_module\nthing\n.").verdict == UNKNOWN
    assert scan(b"plain text, not a model").verdict == UNKNOWN
    assert scan(b"").verdict == UNKNOWN
    assert scan(b"7z\xbc\xaf\x27\x1c....").verdict == UNKNOWN


def make_zip(files) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for n, d in files:
            z.writestr(n, d)
    return out.getvalue()


def test_zip_tricks():
    good = pickle.dumps({"a": 1})
    assert scan(make_zip([("m/data.pkl", good)])).verdict == SAFE
    two_names = make_zip([("m/data.pkl", good)]).replace(b"m/data.pkl", b"m/evil.pkl", 1)
    assert scan(two_names).verdict == DANGER
    assert scan(make_zip([("../x.pkl", good)])).verdict == DANGER
    with pytest.warns(UserWarning):
        twice = make_zip([("m/data.pkl", good), ("m/data.pkl", good)])
    assert scan(twice).verdict == DANGER
    assert scan(b"junk!" * 9 + make_zip([("m/data.pkl", good)])).verdict != SAFE


def test_keras_lambda():
    def model(layer):
        config = {"config": {"layers": [{"module": "keras.layers", "class_name": layer}]}}
        return make_zip([("config.json", json.dumps(config)), ("metadata.json", "{}")])

    assert scan(model("Dense")).verdict == SAFE and scan(model("Lambda")).verdict == DANGER


def gguf(template: str) -> bytes:
    def text(t):
        return struct.pack("<Q", len(t)) + t.encode()

    return (b"GGUF" + struct.pack("<IQQ", 3, 0, 2)
            + text("sizes") + struct.pack("<IIQ", 9, 4, 3) + b"\0" * 12
            + text("tokenizer.chat_template") + struct.pack("<I", 8) + text(template))  # fmt: skip


def test_gguf_chat_template():
    assert scan(gguf("{% for m in messages %}{{ m.content }}{% endfor %}")).verdict == SAFE
    assert scan(gguf("{{ ''.__class__.__mro__ }}")).verdict == DANGER


def test_safetensors_header():
    def file(end, body=b"\0" * 8):
        h = json.dumps({"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, end]}}).encode()
        return struct.pack("<Q", len(h)) + h + body

    assert scan(file(8)).verdict == SAFE and scan(file(12)).verdict == UNKNOWN
