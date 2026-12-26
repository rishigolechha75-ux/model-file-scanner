"""Reads parts of a file over HTTP, so a huge model can be checked without downloading it.

Only the zip directory and the pickles inside it are needed, usually well under
a megabyte. The tensors are never fetched.
"""

from __future__ import annotations

import io
import re
import time
import urllib.error
import urllib.parse
import urllib.request

BLOCK = 1 << 16
MAX_BLOCKS = 256  # 16 MB


class RemoteFile(io.RawIOBase):
    """A read-only, seekable view of a URL that fetches 64 KB blocks on demand."""

    schemes = ("https",)

    def __init__(self, url: str, max_seconds: float = 120):
        if urllib.parse.urlsplit(url).scheme not in self.schemes:
            raise ValueError("only https addresses are supported")
        self.url, self.pos, self.fetched = url, 0, 0
        self.give_up_at = time.monotonic() + max_seconds
        self.blocks: dict[int, bytes] = {}
        self.size = 0
        self._block(0)

    def _block(self, i: int) -> bytes:
        if i not in self.blocks:
            if len(self.blocks) >= MAX_BLOCKS:
                raise OSError("too much of the file would have to be downloaded")
            if time.monotonic() > self.give_up_at:
                raise OSError("it is taking too long")
            first = i * BLOCK
            req = urllib.request.Request(
                self.url,
                headers={"Range": f"bytes={first}-{first + BLOCK - 1}", "User-Agent": "mfs/0.1"},
            )
            with urllib.request.urlopen(req, timeout=20) as r:
                if r.status != 206:
                    raise OSError("the server cannot send part of a file")
                self.url = r.url  # go straight to where we were sent next time
                self.size = int(r.headers["Content-Range"].rpartition("/")[2])
                self.blocks[i] = r.read(BLOCK)
            self.fetched += len(self.blocks[i])
        return self.blocks[i]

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
        if self.pos >= self.size:
            return 0
        i, skip = divmod(self.pos, BLOCK)
        data = self._block(i)[skip : skip + len(b)]
        b[: len(data)] = data
        self.pos += len(data)
        return len(data)


def huggingface_url(name: str) -> str:
    """``hf://owner/model/path/to/file`` to an https address."""
    m = re.fullmatch(r"hf://([\w.-]+/[\w.-]+)/(.+)", name)
    if not m:
        raise ValueError("use hf://owner/model/file")
    return f"https://huggingface.co/{m[1]}/resolve/main/{urllib.parse.quote(m[2])}"


def open_url(name: str, max_seconds: float = 120) -> tuple[RemoteFile, io.BufferedReader]:
    raw = RemoteFile(huggingface_url(name) if name.startswith("hf://") else name, max_seconds)
    return raw, io.BufferedReader(raw, 1 << 12)
