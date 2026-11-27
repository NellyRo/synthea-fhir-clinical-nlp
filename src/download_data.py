"""Download and extract the Synthea 100-patient FHIR R4 sample data set.

Source (open access, synthetic, no PHI):
    https://synthetichealth.github.io/synthea-sample-data/downloads/latest/synthea_sample_data_fhir_latest.zip
Fallback landing page:
    https://synthea.mitre.org/downloads

The upstream file name says "latest", so its contents can change when
Synthea republishes it. To keep runs reproducible, the archive is verified
against the SHA-256 recorded in ``EXPECTED_SHA256`` (the exact archive behind
the committed results). If upstream has changed, the script stops and prints
the new checksum. Re-run with ``--accept-new-version`` to use it anyway; the
checksum actually used is always written to ``reports/data_manifest.json``.

Usage:
    python src/download_data.py [--out data/raw] [--force] [--accept-new-version]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import requests

PRIMARY_URL = ("https://synthetichealth.github.io/synthea-sample-data/downloads/latest/"
               "synthea_sample_data_fhir_latest.zip")
FALLBACK_PAGE = "https://synthea.mitre.org/downloads"
EXPECTED_SHA256 = "171d47ce7583069da5b86d2b9c9511d02c6c2dd8d368c8caddf91e7c82779c89"

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
ZIP_PATH = DATA_DIR / "synthea_sample_data_fhir_latest.zip"
MANIFEST = REPO_ROOT / "reports" / "data_manifest.json"

log = logging.getLogger("download_data")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, retries: int = 4) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                with tmp.open("wb") as fh:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        fh.write(chunk)
            tmp.replace(dest)
            return
        except requests.RequestException as exc:
            wait = 2 ** attempt
            log.warning("Attempt %d/%d failed (%s); retrying in %ds", attempt, retries, exc, wait)
            time.sleep(wait)
    raise RuntimeError(
        f"Could not download {url}. Download the 'FHIR R4' sample archive manually from "
        f"{FALLBACK_PAGE} and save it as {dest}, then re-run this script.")


def safe_extract(zf: zipfile.ZipFile, out_dir: Path) -> int:
    """Extract only top-level .json members, refusing any path traversal."""
    out_dir.mkdir(parents=True, exist_ok=True)
    root = out_dir.resolve()
    n = 0
    for member in zf.infolist():
        name = Path(member.filename)
        if member.is_dir() or name.suffix.lower() != ".json":
            continue
        target = (out_dir / name.name).resolve()
        if target.parent != root:
            raise ValueError(f"Unsafe path in archive: {member.filename}")
        with zf.open(member) as src, target.open("wb") as dst:
            dst.write(src.read())
        n += 1
    return n


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=RAW_DIR)
    p.add_argument("--force", action="store_true", help="re-download even if a verified archive exists")
    p.add_argument("--accept-new-version", action="store_true",
                   help="accept an upstream archive whose checksum differs from EXPECTED_SHA256")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.force or not ZIP_PATH.exists() or sha256(ZIP_PATH) != EXPECTED_SHA256:
        log.info("Downloading %s", PRIMARY_URL)
        download(PRIMARY_URL, ZIP_PATH)
    digest = sha256(ZIP_PATH)
    if digest != EXPECTED_SHA256:
        msg = (f"Upstream archive changed: expected sha256 {EXPECTED_SHA256}, got {digest}. "
               "Results will differ from the committed reports.")
        if not args.accept_new_version:
            log.error("%s Re-run with --accept-new-version to proceed.", msg)
            return 2
        log.warning(msg)
    else:
        log.info("SHA-256 verified: %s", digest)

    for old in args.out.glob("*.json"):
        old.unlink()
    with zipfile.ZipFile(ZIP_PATH) as zf:
        n = safe_extract(zf, args.out)
    log.info("Extracted %d FHIR bundles to %s", n, args.out)

    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps({
        "source_url": PRIMARY_URL,
        "sha256": digest,
        "matches_pinned_sha256": digest == EXPECTED_SHA256,
        "archive_bytes": ZIP_PATH.stat().st_size,
        "n_json_bundles": n,
        "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
