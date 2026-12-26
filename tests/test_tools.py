import contextlib
import http.server
import io
import json
import threading

import numpy as np
import pytest

from bench.attacks import SYSTEM, torch_zip
from mfs import cli, remote
from mfs.convert import CannotConvert, convert, copy_strided

torch = pytest.importorskip("torch")
load_file = pytest.importorskip("safetensors.torch").load_file


def test_convert_gives_the_same_tensors(tmp_path):
    want = {
        "m": {"w": torch.arange(24.0).view(4, 6), "half": torch.ones(3, dtype=torch.bfloat16)},
        "turned": torch.arange(12).view(3, 4).t(), "part": torch.arange(20)[5:15:3],
        "p": torch.nn.Parameter(torch.randn(2, 2)), "empty": torch.zeros(0, 3),
        "one": torch.tensor(5),
        "flags": torch.tensor([True, False]), "epoch": 3,
    }  # fmt: skip
    torch.save(want, tmp_path / "a.pt")
    assert convert(tmp_path / "a.pt", tmp_path / "a.safetensors") == 8
    got = load_file(tmp_path / "a.safetensors")
    want |= {f"m.{k}": t for k, t in want["m"].items()}
    for name in ("m.w", "m.half", "p", "turned", "part", "empty", "one", "flags"):
        t = want[name]
        assert got[name].dtype == t.dtype and torch.equal(got[name], t.detach()), name


def test_convert_refuses_what_it_cannot_do(tmp_path):
    bad = tmp_path / "bad.pt"
    bad.write_bytes(torch_zip(SYSTEM))
    with pytest.raises(CannotConvert):
        convert(bad, tmp_path / "x")
    with pytest.raises(CannotConvert):
        copy_strided(b"\0" * 16, 4, 2, (4,), (1,))


def test_any_view_is_copied_correctly():
    rng = np.random.default_rng(1)
    data = np.arange(200, dtype="<i4")
    for _ in range(200):
        shape = tuple(int(n) for n in rng.integers(1, 5, 3))
        stride = tuple(int(n) for n in rng.integers(0, 12, 3))
        view = np.lib.stride_tricks.as_strided(data[7:], shape, tuple(4 * s for s in stride))
        assert copy_strided(data.tobytes(), 4, 7, shape, stride) == view.tobytes()


def test_exit_codes_and_json(tmp_path, capsys):
    (tmp_path / "bad.pt").write_bytes(torch_zip(SYSTEM))
    torch.save({"a": torch.ones(2)}, tmp_path / "good.pt")
    assert cli.main(["scan", str(tmp_path / "good.pt")]) == 0
    assert cli.main(["scan", str(tmp_path)]) == 2
    out = capsys.readouterr().out
    assert "os.system('mkdir FIRED')" in out and "runs a program" in out
    cli.main(["scan", "--json", str(tmp_path)])
    assert [r["verdict"] for r in json.loads(capsys.readouterr().out)] == ["dangerous", "safe"]
    assert cli.main(["scan", str(tmp_path / "missing")]) == 3


def test_a_file_cannot_write_to_the_terminal(tmp_path, capsys):
    (tmp_path / "x.pkl").write_bytes(b"\x80\x04X\x05\0\0\0a\x1b[2JX\x01\0\0\0b\x93.")
    cli.main(["scan", str(tmp_path / "x.pkl")])
    assert "\x1b" not in capsys.readouterr().out


@contextlib.contextmanager
def server(data: bytes, ranges=True):
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            a, b = self.headers["Range"][6:].split("-")
            part = data[int(a) : int(b) + 1] if ranges else data
            self.send_response(206 if ranges else 200)
            self.send_header("Content-Range", f"bytes {a}-{b}/{len(data)}")
            self.send_header("Content-Length", str(len(part)))
            self.end_headers()
            self.wfile.write(part)

        def log_message(self, *_):
            pass

    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_port}/m"
    s.shutdown()


class Local(remote.RemoteFile):
    """Allows http, for a server on this machine."""

    schemes = ("http",)


def test_only_a_little_of_a_remote_file_is_read(tmp_path):
    from mfs.scan import scan_stream

    torch.save({"w": torch.zeros(3_000_000)}, tmp_path / "big.pt")
    data = (tmp_path / "big.pt").read_bytes()
    with server(data) as url:
        raw = Local(url)
        r = scan_stream(io.BufferedReader(raw), "big")
    assert r.verdict == "safe" and raw.size == len(data) and raw.fetched < 400_000


def test_remote_addresses():
    assert remote.huggingface_url("hf://a/b/c d.pt").endswith("/a/b/resolve/main/c%20d.pt")
    for bad in ("hf://a", "hf://a/b"):
        with pytest.raises(ValueError):
            remote.huggingface_url(bad)
    with pytest.raises(ValueError):
        remote.RemoteFile("http://example.com/x")
    with server(b"x" * 99, ranges=False) as url, pytest.raises(OSError):
        Local(url)
