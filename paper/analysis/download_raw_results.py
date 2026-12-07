"""Download the raw outputs of the paper runs and unpack them in place.

The raw outputs are the result file of every load of the paper experiments
(the bag-by-bag record and the load row), the replays of the loads that the
feasibility analysis and the cycle telemetry use, and the plans of the offline
order search. They come as one archive attached to the GitHub release of the
repository. The script checks the SHA-256 of the archive and of every file in
it, then unpacks it into outputs/raw/, one folder per experiment, in the
layout the run.py commands of the experiments write:

    outputs/raw/final_comparison/<test set>/repeat_<r>/exec/
    outputs/raw/repeatability/<part>/exec/
    outputs/raw/components/exec/ and replay/
    outputs/raw/pick_floor/scale_<x>/exec/
    outputs/raw/physics_sensitivity/<setting>/exec/
    outputs/raw/decision_times/plan/

Then the analysis of an experiment runs on them, for example

    python paper/reproduce.py final_comparison --analyze-only --runs outputs/raw/final_comparison

The archive holds no state files of the feasibility analysis and no training
runs. The feasibility analysis and the cycle telemetry run again on
outputs/raw/components.

Usage:

    python paper/reproduce.py download-raw
    python paper/reproduce.py download-raw --archive path/to/holdfast-raw-results-v1.0.0.zip   # a local copy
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

REPO = Path(__file__).resolve().parents[2]  # the repository root
URL = "https://github.com/alamgirakash2000/holdfast/releases/download/v1.0.0/{name}"
ARCHIVE = "holdfast-raw-results-v1.0.0.zip"
SHA256 = "884abffa1f6294f7a4efab541b4102f0c7e6b11750a8f5b95550a1fbeddaf09c"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    print(f"downloading {url}", flush=True)
    with urllib.request.urlopen(url) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f)


def unpack(archive: Path, root: Path) -> int:
    """Unpack the archive into root (outputs/) and check every file against raw/SHA256SUMS.txt."""
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        for n in names:
            if n.startswith("/") or ".." in Path(n).parts or not n.startswith("raw/"):
                raise ValueError(f"unexpected path {n!r} in {archive.name}")
        z.extractall(root)
    bad = []
    for line in (root / "raw" / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            if sha256(root / name.lstrip("*")) != digest:
                bad.append(name)
    if bad:
        raise ValueError(f"checksum mismatch after unpacking: {bad[:5]} and {max(0, len(bad) - 5)} more")
    return sum(not n.endswith("/") for n in names)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Download and unpack the raw outputs of the paper runs.")
    ap.add_argument("--archive", default=None, help="use this local archive instead of downloading it")
    ap.add_argument("--url", default=URL.format(name=ARCHIVE), help="download address of the archive")
    ap.add_argument("--out", default=str(REPO / "outputs"), help="folder that receives raw/")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(a.archive) if a.archive else Path(tmp) / ARCHIVE
        if not a.archive:
            download(a.url, path)
        if SHA256 != "TO_BE_FILLED_WHEN_THE_ARCHIVE_IS_BUILT":
            got = sha256(path)
            if got != SHA256:
                print(f"SHA-256 of {path.name} is {got}, expected {SHA256}", file=sys.stderr)
                return 1
        n = unpack(path, out)
    print(f"unpacked {n} files into {out / 'raw'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
