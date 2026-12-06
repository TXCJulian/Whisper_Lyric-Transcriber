"""Fetch the license files of the libraries compiled into the uv-managed Python.

uv installs python-build-standalone's "install_only" archive, which carries
CPython's own LICENSE.txt but not the licenses of the libraries linked into the
interpreter (OpenSSL, SQLite, libffi, expat, mpdecimal, ncurses, Tcl/Tk, ...).
The matching "full" archive of the same release ships them in
python/licenses/. This streams that archive (about 110 MB, zstd) and extracts
only those files, using the interpreter's own BUILD file for the release tag.

Run with the uv-managed interpreter itself:  python fetch_python_runtime_licenses.py DESTINATION
"""

from __future__ import annotations

import platform
import sys
import tarfile
import urllib.parse
import urllib.request
from pathlib import Path

RELEASES = "https://github.com/astral-sh/python-build-standalone/releases/download"
TRIPLES = {"x86_64": "x86_64-unknown-linux-gnu", "aarch64": "aarch64-unknown-linux-gnu"}


def main(destination: Path) -> None:
    build_file = Path(sys.base_prefix) / "BUILD"
    if not build_file.is_file():
        raise SystemExit(f"{build_file} not found: not a python-build-standalone interpreter")
    tag = build_file.read_text(encoding="utf-8").strip()
    triple = TRIPLES[platform.machine()]
    asset = f"cpython-{platform.python_version()}+{tag}-{triple}-pgo+lto-full.tar.zst"
    url = f"{RELEASES}/{tag}/{urllib.parse.quote(asset)}"
    print(f"Fetching runtime licenses from {url}")

    destination.mkdir(parents=True, exist_ok=True)
    extracted = 0
    with urllib.request.urlopen(url, timeout=120) as response, tarfile.open(fileobj=response, mode="r|zst") as archive:
        for member in archive:
            if member.isfile() and member.name.startswith("python/licenses/"):
                source = archive.extractfile(member)
                assert source is not None
                (destination / Path(member.name).name).write_bytes(source.read())
                extracted += 1
    if not extracted:
        raise SystemExit(f"no python/licenses/ files in {asset}")
    print(f"Extracted {extracted} license files to {destination}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: fetch_python_runtime_licenses.py DESTINATION")
    main(Path(sys.argv[1]))
