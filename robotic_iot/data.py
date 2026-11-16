"""Loading the Pilot-Real-Calibrated Indoor Robotic IoT Benchmark (Zenodo 20346694, CC BY 4.0)."""

from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

ZENODO_RECORD = "20346694"
ZIP_NAME = "robotic_iot_pilot_real_calibrated_with_jetson.zip"
ZIP_URL = f"https://zenodo.org/api/records/{ZENODO_RECORD}/files/{ZIP_NAME}/content"
ZIP_MD5 = "6b1c29f3c5e930117c63ecc854b1579a"
CSV_IN_ZIP = (
    "robotic_iot_pilot_real_calibrated_with_jetson/data/calibrated/"
    "merged_dataset_pilot_real_calibrated_with_jetson.csv"
)
DEFAULT_ROOT = Path("data_raw/robotic_iot")
DEFAULT_CSV = DEFAULT_ROOT / "extracted" / CSV_IN_ZIP


def download(root: Path = DEFAULT_ROOT) -> Path:
    """Download the Zenodo archive once, check its MD5 and extract it under root/extracted."""
    root = Path(root)
    csv = root / "extracted" / CSV_IN_ZIP
    if csv.exists():
        return csv
    root.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(ZIP_URL) as r:
        blob = r.read()
    md5 = hashlib.md5(blob).hexdigest()
    if md5 != ZIP_MD5:
        raise RuntimeError(f"MD5 mismatch for {ZIP_NAME}: got {md5}, expected {ZIP_MD5}")
    (root / ZIP_NAME).write_bytes(blob)
    zipfile.ZipFile(io.BytesIO(blob)).extractall(root / "extracted")
    return csv


def load(csv: Path | str = DEFAULT_CSV) -> pd.DataFrame:
    """Read the merged 120,000-row table and check its documented shape.

    low_memory=False is required: column calibration_reference is 90 % empty and pandas
    would otherwise infer mixed dtypes chunk by chunk.
    """
    df = pd.read_csv(csv, low_memory=False)
    if df.shape != (120_000, 38):
        raise ValueError(f"unexpected shape {df.shape}, expected (120000, 38)")
    if df.groupby("run_id").size().std() != 0:
        raise ValueError("runs do not all have the same number of rows")
    return df
