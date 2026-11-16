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
# The same 120,000 rows before the nominal scenario was calibrated to the pilot recordings,
# shipped in the same archive. Only the 11 columns in provenance.CALIBRATED of the
# normal_navigation rows differ between the two files.
UNCALIBRATED_IN_ZIP = (
    "robotic_iot_pilot_real_calibrated_with_jetson/data/processed/merged_dataset.csv"
)
UNCALIBRATED_CSV = DEFAULT_ROOT / "extracted" / UNCALIBRATED_IN_ZIP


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


def load_uncalibrated(csv: Path | str = UNCALIBRATED_CSV,
                      like: pd.DataFrame | None = None) -> pd.DataFrame:
    """Read the uncalibrated table (35 columns, no provenance columns).

    With ``like`` (the calibrated table), check that both files hold the same rows in
    the same order, so that folds computed on one apply to the other.
    """
    df = pd.read_csv(csv, low_memory=False)
    if df.shape != (120_000, 35):
        raise ValueError(f"unexpected shape {df.shape}, expected (120000, 35)")
    if like is not None:
        key = ["run_id", "robot_id", "timestamp", "scenario_name", "anomaly_label", "anomaly_severity"]
        if not (df[key].to_numpy() == like[key].to_numpy()).all():
            raise ValueError("the two files do not hold the same rows in the same order")
    return df
