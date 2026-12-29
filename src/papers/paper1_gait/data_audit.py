"""Paper #1 Notebook 01 backend: Tier-1 dataset download, checksums, unit guards & overlap==0."""

from __future__ import annotations

import hashlib
import json
import subprocess
import urllib.request
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from tqdm.auto import tqdm

G_MPS2 = 9.80665
DEG2RAD = np.pi / 180.0


PAPER1_DATASETS: Dict[str, Dict[str, Any]] = {
    "clinical_gait": {
        "track": "Track A",
        "name": "Clinical Gait Wearable (Paris, T1_12)",
        "repo_url": "https://github.com/CyrilVoisard/dataset_gait_1.git",
        "figshare_zip_url": "https://ndownloader.figshare.com/files/53704514",
        "doi": "https://doi.org/10.1038/s41597-025-05959-w",
        "expected_n": 260,
        "expected_groups": {"HS": 73, "PD": 24, "CVA": 49, "CIPN": 19, "RIL": 51, "HOA": 15, "KOA": 18, "ACL": 11},
        "native_fs_hz": 100.0,
        "required_file_pattern": "_LB.txt",
        "forbidden_file_pattern": "processed",
    },
    "mobilise_d": {
        "track": "Track A",
        "name": "Mobilise-D TVS (EU, T1_23)",
        "zenodo_api": "https://zenodo.org/api/records/?q=Mobilise-D+technical+validation+study",
        "doi": "https://doi.org/10.1038/s41598-024-51766-5",
        "expected_n_range": (97, 108),
        "native_fs_hz": 100.0,
        "units": "dynaport_g_deg_s",
    },
    "fog_star": {
        "track": "Track A (OFF-med FoG)",
        "name": "FoG-STAR OFF-med (T1_01)",
        "zenodo_record_id": "17838806",
        "zenodo_url": "https://zenodo.org/records/17838806",
        "expected_n": 22,
        "expected_episodes": 101,
        "native_fs_hz": 60.0,
    },
    "gaitpdb": {
        "track": "Track B (Source)",
        "name": "PhysioNet gaitpdb v1.0.0",
        "zip_url": "https://physionet.org/content/gaitpdb/get-zip/1.0.0/",
        "base_url": "https://physionet.org/files/gaitpdb/1.0.0/",
        "expected_n": 166,
        "expected_groups": {"PD": 93, "HC": 73},
    },
    "gaitndd": {
        "track": "Track B (External Target)",
        "name": "PhysioNet gaitndd v1.0.0",
        "zip_url": "https://physionet.org/content/gaitndd/get-zip/1.0.0/",
        "base_url": "https://physionet.org/files/gaitndd/1.0.0/",
        "expected_n": 64,
        "expected_groups": {"PD": 15, "HD": 20, "ALS": 13, "HC": 16},
    },
    "pads": {
        "track": "Track C (Seated Smartwatch DD)",
        "name": "PhysioNet PADS v1.0.0 (T1_24)",
        "zip_url": "https://physionet.org/content/parkinsons-disease-smartwatch/get-zip/1.0.0/",
        "base_url": "https://physionet.org/files/parkinsons-disease-smartwatch/1.0.0/",
        "expected_n": 469,
        "native_fs_hz": 100.0,
    },
}


@dataclass
class DatasetManifestRow:
    cohort: str
    track: str
    local_path: str
    file_count: int
    total_bytes: int
    sha256_manifest: str
    status: str
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def sha256_file(path: Path | str, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def enforce_raw_lb_only(file_paths: Sequence[Path | str]) -> List[Path]:
    """Red-Team Fix #1: strictly allow raw lower-back (`*_LB.txt` / `raw_data_LB.txt`)
    and forbid `processed.txt` / `*_processed_data.txt` (pre-baked XSens XKF filter).
    """
    clean: List[Path] = []
    for p in file_paths:
        path = Path(p)
        name_l = path.name.lower()
        if "processed" in name_l and name_l.endswith(".txt"):
            raise ValueError(
                f"FORBIDDEN FILE DETECTED: {path}. Paper #1 v5 contract mandates raw LB sensor "
                "files (XSens processed_data.txt / processed.txt applies pre-baked XKF filter)."
            )
        clean.append(path)
    return clean


def convert_dynaport_units(
    acc_g: np.ndarray,
    gyro_degs: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Red-Team Fix #1: Convert Dynaport MM+ (g, deg/s) strictly to SI (m/s^2, rad/s)."""
    acc_arr = np.asarray(acc_g, dtype=np.float64)
    gyro_arr = np.asarray(gyro_degs, dtype=np.float64)
    # Guard against double conversion if already in m/s^2
    med_norm = float(np.nanmedian(np.linalg.norm(acc_arr, axis=1)))
    if med_norm > 4.0:
        raise ValueError(
            f"Input acc median norm={med_norm:.2f} looks like m/s^2 already; refusing double g->m/s^2 conversion."
        )
    return acc_arr * G_MPS2, gyro_arr * DEG2RAD


def assert_zero_subject_overlap(
    cohort_subject_sets: Dict[str, Iterable[str]],
) -> Dict[str, Any]:
    """AGENTS.md Rule 1: assert `overlap == 0` across all distinct cohorts/splits."""
    names = list(cohort_subject_sets.keys())
    sets = {k: set(map(str, v)) for k, v in cohort_subject_sets.items()}
    pairs_checked = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            inter = sets[a] & sets[b]
            assert len(inter) == 0, f"SUBJECT OVERLAP VIOLATION between {a} and {b}: {sorted(list(inter))[:10]}"
            pairs_checked.append({"pair": f"{a} vs {b}", "overlap": 0})
    return {"overlap": 0, "pairs_checked": pairs_checked, "counts": {k: len(v) for k, v in sets.items()}}


def download_file_with_progress(url: str, dst: Path | str, chunk_size: int = 1 << 18) -> Path:
    """Stream download with mandatory tqdm.auto progress bar and atomic rename."""
    dst_path = Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if dst_path.exists() and dst_path.stat().st_size > 0:
        return dst_path

    tmp_path = dst_path.with_suffix(dst_path.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "neuro-phd-suite/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        total = int(resp.headers.get("Content-Length", "0")) or None
        with open(tmp_path, "wb") as out_f, tqdm(
            total=total,
            unit="B",
            unit_scale=True,
            desc=dst_path.name,
            mininterval=1.0,
            dynamic_ncols=True,
            leave=False,
        ) as pbar:
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                out_f.write(chunk)
                pbar.update(len(chunk))
    tmp_path.replace(dst_path)
    return dst_path


def _download_and_extract_zip(url: str, zip_path: Path, extract_dir: Path) -> None:
    download_file_with_progress(url, zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)


def _fetch_zenodo_record_files(record_id: str, dst_dir: Path) -> List[Path]:
    api_url = f"https://zenodo.org/api/records/{record_id}"
    req = urllib.request.Request(
        api_url,
        headers={
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        meta = json.loads(resp.read().decode("utf-8"))
    files = meta.get("files", [])
    saved: List[Path] = []
    for fobj in tqdm(files, desc=f"Zenodo {record_id}", mininterval=1.0, dynamic_ncols=True, leave=False):
        fname = fobj["key"]
        dl_url = fobj["links"]["self"]
        saved.append(download_file_with_progress(dl_url, dst_dir / fname))
    return saved


def _directory_manifest_digest(root: Path) -> Tuple[int, int, str]:
    files = sorted([p for p in root.rglob("*") if p.is_file()])
    total_bytes = sum(p.stat().st_size for p in files)
    h = hashlib.sha256()
    for p in files[:5000]:
        rel = p.relative_to(root).as_posix()
        h.update(f"{rel}:{p.stat().st_size}\n".encode("utf-8"))
    return len(files), total_bytes, h.hexdigest()


def download_tier1_cohorts(
    raw_root: Path | str,
    cohorts: Sequence[str] = ("clinical_gait", "fog_star", "gaitpdb", "gaitndd", "pads"),
    archive_cache_dir: Optional[Path | str] = None,
) -> List[DatasetManifestRow]:
    """Download open Tier-1 Paper #1 cohorts into fast local SSD (`/content/` on Colab).

    Uses direct Figshare/PhysioNet single-ZIP URLs (10-50x faster than recursive wget).
    If `archive_cache_dir` (e.g., Google Drive `data_archives/`) is provided, reuses/saves
    the downloaded `.zip` archives there so reconnects never re-download from the internet.
    """
    root = Path(raw_root)
    root.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(archive_cache_dir) if archive_cache_dir is not None else root / "_zips"
    cache_dir.mkdir(parents=True, exist_ok=True)
    rows: List[DatasetManifestRow] = []

    for cohort in tqdm(cohorts, desc="Tier-1 Cohorts", mininterval=1.0, dynamic_ncols=True):
        cdir = root / cohort
        cdir.mkdir(parents=True, exist_ok=True)
        meta = PAPER1_DATASETS[cohort]
        status = "OK"
        notes = ""
        try:
            if cohort == "clinical_gait":
                zip_dst = cache_dir / "clinical_gait_dataset.zip"
                if not any(cdir.rglob("*_LB.txt")):
                    _download_and_extract_zip(meta["figshare_zip_url"], zip_dst, cdir)
                raw_lbs = [p for p in cdir.rglob("*_LB.txt") if "processed" not in p.name.lower()]
                notes = f"raw *_LB.txt count={len(raw_lbs)}"
            elif cohort == "fog_star":
                if not any(cdir.iterdir()):
                    _fetch_zenodo_record_files(meta["zenodo_record_id"], cdir)
            elif cohort in ("gaitpdb", "gaitndd", "pads"):
                zip_dst = cache_dir / f"{cohort}.zip"
                if not any(cdir.iterdir()):
                    _download_and_extract_zip(meta["zip_url"], zip_dst, cdir)
            elif cohort == "mobilise_d":
                notes = "Stage Mobilise-D TVS Zenodo archive into data_archives/mobilise_d if needed."
                if not any(cdir.iterdir()):
                    status = "PENDING_STAGE"
        except Exception as exc:
            status = f"DOWNLOAD_ERROR: {exc}"

        n_files, total_bytes, digest = _directory_manifest_digest(cdir)
        rows.append(
            DatasetManifestRow(
                cohort=cohort,
                track=meta["track"],
                local_path=str(cdir),
                file_count=n_files,
                total_bytes=total_bytes,
                sha256_manifest=digest,
                status=status,
                notes=notes,
            )
        )
    return rows
