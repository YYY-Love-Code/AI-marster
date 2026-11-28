"""Re-create the brain-MRI dataset layout expected by the course starter code.

Run from the repository root:

    python code/download_data.py

The repository does not ship the 3264 MRI images (about 97 MB). It ships the
exact source identity instead: repository, branch, commit and SHA-256 of the
archive, recorded in results/download_record.json. This script downloads that
archive, verifies the checksum, and unpacks it into the lowercase
training/testing folders that 05_lrp.py actually reads.

If the upstream archive has been re-packed and its checksum no longer matches,
the script stops instead of silently building a different dataset. Use
--skip-check only if you have verified the new archive yourself, and update
results/download_record.json afterwards.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RECORD = ROOT / "results" / "download_record.json"
DEST = ROOT / "xai-series" / "data" / "brain_mri"
CACHE = ROOT / ".cache"
ARCHIVE = CACHE / "Brain-Tumor-Classification-DataSet-master.zip"
URL = (
    "https://github.com/SartajBhuvaji/Brain-Tumor-Classification-DataSet/"
    "archive/refs/heads/master.zip"
)
CLASSES = (
    "glioma_tumor",
    "meningioma_tumor",
    "no_tumor",
    "pituitary_tumor",
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    if ARCHIVE.exists():
        print(f"using cached archive: {ARCHIVE}")
        return
    print(f"downloading {URL}")
    with urllib.request.urlopen(URL, timeout=120) as resp, ARCHIVE.open("wb") as out:
        total = int(resp.headers.get("Content-Length", 0))
        done = 0
        for chunk in iter(lambda: resp.read(1 << 20), b""):
            out.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()


def unpack() -> dict[str, int]:
    counts: dict[str, int] = {}
    with zipfile.ZipFile(ARCHIVE) as z:
        for info in z.namelist():
            parts = Path(info).parts
            # <repo>-master / Training|Testing / <class> / <file>.jpg
            if len(parts) != 4 or parts[1] not in ("Training", "Testing"):
                continue
            split = "training" if parts[1] == "Training" else "testing"
            cls, name = parts[2], parts[3]
            if cls not in CLASSES or info.endswith("/"):
                continue
            target = DEST / split / cls / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, target.open("wb") as dst:
                dst.write(src.read())
            counts[f"{split}/{cls}"] = counts.get(f"{split}/{cls}", 0) + 1
    return counts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-check", action="store_true",
                    help="skip the SHA-256 comparison (use only after manual verification)")
    args = ap.parse_args()

    download()
    rec = json.loads(RECORD.read_text(encoding="utf-8"))
    actual = sha256(ARCHIVE)
    print(f"archive bytes : {ARCHIVE.stat().st_size:,}  (recorded {rec['archive_bytes']:,})")
    print(f"sha-256       : {actual}")
    print(f"expected      : {rec['archive_sha256']}")
    if actual != rec["archive_sha256"] and not args.skip_check:
        print("\nERROR: checksum mismatch - upstream archive changed. Nothing was unpacked.",
              file=sys.stderr)
        return 1

    counts = unpack()
    print("\nrecreated xai-series/data/brain_mri/:")
    for split in ("training", "testing"):
        total = 0
        for cls in CLASSES:
            n = counts.get(f"{split}/{cls}", 0)
            total += n
            print(f"  {split}/{cls:<20} {n:>5}")
        print(f"  {split} total{'':<14} {total:>5}")
    print(f"\ncommit {rec['commit_sha']}  |  access date {rec['access_date']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
