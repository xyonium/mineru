"""Read a wheel's METADATA over HTTP range requests (no full download)."""

import io
import struct
import sys
import urllib.request
import zipfile


def ranged(url: str, start: int, end: int) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", "User-Agent": "curl/8"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read()


def total_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "curl/8"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return int(resp.headers["Content-Length"])


class RangeFile(io.RawIOBase):
    """Minimal seekable file object backed by HTTP range requests."""

    def __init__(self, url: str, size: int) -> None:
        self.url = url
        self.size = size
        self.pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            self.pos = offset
        elif whence == 1:
            self.pos += offset
        else:
            self.pos = self.size + offset
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        if n <= 0 or self.pos >= self.size:
            return b""
        end = min(self.pos + n - 1, self.size - 1)
        data = ranged(self.url, self.pos, end)
        self.pos += len(data)
        return data

    def readinto(self, b) -> int:  # pragma: no cover - zipfile uses read()
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


def main(url: str) -> int:
    size = total_size(url)
    print(f"wheel size: {size / 1e6:.1f} MB")
    zf = zipfile.ZipFile(RangeFile(url, size))
    names = zf.namelist()
    print(f"entries: {len(names)}")
    print("top-level:", sorted({n.split('/')[0] for n in names})[:12])
    meta = [n for n in names if n.endswith('.dist-info/METADATA')]
    if not meta:
        print("no METADATA entry")
        return 1
    text = zf.read(meta[0]).decode("utf-8", "replace")
    print("--- METADATA (head) ---")
    for line in text.splitlines()[:60]:
        if line.startswith(("Name:", "Version:", "Requires-Python:", "Requires-Dist:", "Summary:")):
            print(" ", line[:170])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
