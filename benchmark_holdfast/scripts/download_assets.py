"""Download the assets of the HoldFast benchmark and unpack them in place.

The assets are the reach tables of the robot in the four holds (with the
baggage gripper in every hold, and also with the plate gripper in the A320
and 737-800 holds) and the trained weights of the three learned reference
planners (PCT, GOPT and the hierarchical RL method). They come as one
archive attached to the GitHub release of the benchmark. The script checks
the SHA-256 of the archive (when a checksum is set in the script) and of
every file in it, then unpacks it into benchmark_holdfast/assets/.

    python scripts/download_assets.py
    python scripts/download_assets.py --archive path/to/archive.zip   # a local copy of the archive
    python scripts/download_assets.py --url URL --no-check            # another download address, no archive check

The reach tables can also be rebuilt from the code instead of downloaded:

    python -m holdfast.robot.reach --holds all
    python -m holdfast.robot.reach --holds a320_aft,b737_aft --gripper plate

Each table takes about 10 to 40 CPU minutes. A rebuilt table can differ
from the downloaded one in the last digits of the IK solutions on another
machine, so the downloaded tables are the reference.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # benchmark_holdfast/
URL = "https://github.com/alamgirakash2000/holdfast/releases/download/v1.0.0/{name}"
ARCHIVE = "holdfast-assets-v1.0.0.zip"
SHA256 = "826ffef64d90004d0d59829b7a46a2ff508ab7c63d9b7fd2d7ed00cba3f6884b"


def sha256(path: Path) -> str:
    """SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    """Download url to the file dest."""
    print(f"downloading {url}", flush=True)
    with urllib.request.urlopen(url) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f)


def unpack(archive: Path, root: Path) -> list[str]:
    """Unpack the archive into root and check every file against assets/SHA256SUMS.txt.

    Only paths under assets/ are accepted. Returns the unpacked file names
    and raises ValueError for an unexpected path or a checksum mismatch.
    """
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        for n in names:
            if n.startswith("/") or ".." in Path(n).parts or not n.startswith("assets/"):
                raise ValueError(f"unexpected path {n!r} in {archive.name}")
        z.extractall(root)
    sums = root / "assets" / "SHA256SUMS.txt"
    bad = []
    for line in sums.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        if sha256(root / name.lstrip("*")) != digest:
            bad.append(name)
    if bad:
        raise ValueError(f"checksum mismatch after unpacking: {bad}")
    return [n for n in names if not n.endswith("/")]


def main(argv=None) -> int:
    """Download (or take the local archive), check and unpack the assets. Returns the exit code."""
    ap = argparse.ArgumentParser(description="Download and unpack the benchmark assets.")
    ap.add_argument("--archive", default=None, help="use this local archive instead of downloading it")
    ap.add_argument("--url", default=URL.format(name=ARCHIVE), help="download address of the archive")
    ap.add_argument("--no-check", action="store_true", help="skip the SHA-256 check of the archive itself")
    a = ap.parse_args(argv)
    with tempfile.TemporaryDirectory() as tmp:
        if a.archive:
            path = Path(a.archive)
        else:
            path = Path(tmp) / ARCHIVE
            download(a.url, path)
        if not a.no_check and SHA256 != "TO_BE_FILLED_WHEN_THE_ARCHIVE_IS_BUILT":
            got = sha256(path)
            if got != SHA256:
                print(f"SHA-256 of {path.name} is {got}, expected {SHA256}", file=sys.stderr)
                return 1
        files = unpack(path, ROOT)
    print(f"unpacked {len(files)} files into {ROOT / 'assets'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
