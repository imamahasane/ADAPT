
from __future__ import annotations

import argparse
import http.client
import io
import shutil
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = "http://data.nvision2.eecs.yorku.ca/JAAD_dataset/data/JAAD_clips.zip"


def fetch_bytes(request: urllib.request.Request, attempts: int = 6) -> tuple[int, http.client.HTTPMessage, bytes]:
    """Send a request, retrying temporary network failures with increasing pauses. Client errors (4xx) fail at once."""
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=120) as r:
                return r.status, r.headers, r.read()
        except (urllib.error.URLError, http.client.HTTPException, ConnectionError, TimeoutError) as error:
            permanent = isinstance(error, urllib.error.HTTPError) and error.code < 500
            if permanent or attempt == attempts - 1:
                raise
            time.sleep(min(60, 2 ** (attempt + 1)))
    raise AssertionError("unreachable")


class RangeFile(io.RawIOBase):
    """Read-only, seekable view of a remote file."""

    def __init__(self, url: str) -> None:
        self.url, self.pos = url, 0
        _, headers, _ = fetch_bytes(urllib.request.Request(url, method="HEAD"))
        self.size = int(headers["Content-Length"])
        if headers.get("Accept-Ranges") != "bytes":
            raise OSError(f"{url} does not support range requests; download the whole file instead")

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = {0: 0, 1: self.pos, 2: self.size}[whence] + offset
        return self.pos

    def readinto(self, buffer) -> int:
        end = min(self.pos + len(buffer), self.size) - 1
        if end < self.pos:
            return 0
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        status, _, data = fetch_bytes(request)
        if status != 206:
            raise OSError(f"Server ignored the range request (status {status})")
        buffer[: len(data)] = data
        self.pos += len(data)
        return len(data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--videos", type=Path, required=True, help="text file with one video name per line")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--url", default=URL)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    wanted = [v for v in args.videos.read_text().split() if not (args.output / f"{v}.mp4").exists()]

    def fetch(names: list[str]) -> int:
        total = 0
        with zipfile.ZipFile(io.BufferedReader(RangeFile(args.url), buffer_size=4 << 20)) as archive:
            members = {Path(m.filename).stem: m for m in archive.infolist() if m.filename.endswith(".mp4")}
            for name in names:
                if name not in members:
                    raise KeyError(f"{name} is not in the archive")
                target, partial = args.output / f"{name}.mp4", args.output / f"{name}.part"
                # Only the base name is used for the target, so archive paths cannot escape the output folder.
                with archive.open(members[name]) as src, partial.open("wb") as dst:
                    shutil.copyfileobj(src, dst, 4 << 20)  # zipfile verifies the CRC at end of file
                partial.replace(target)
                total += members[name].file_size
        return total

    chunks = [c for c in (wanted[i :: args.workers] for i in range(args.workers)) if c]
    with ThreadPoolExecutor(max(1, len(chunks))) as pool:
        size = sum(pool.map(fetch, chunks))
    print(f"downloaded {len(wanted)} videos, {size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
