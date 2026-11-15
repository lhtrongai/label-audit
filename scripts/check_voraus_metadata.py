"""Candidate check of voraus-AD (Brockmann et al., T-RO 2023), metadata columns only.

The 100 Hz file is about 1.1 GB; this script reads only its footer and seven metadata
columns with HTTP range requests (about 15 MB). Dataset licence: CC BY-NC-SA 4.0.
Usage: python scripts/check_voraus_metadata.py [URL]
"""
import io
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from label_audit import label_mixed_groups, oracle_f1_sweep  # noqa: E402

URL = "https://media.vorausrobotik.com/voraus-ad-dataset-100hz.parquet"
META = ["time", "sample", "anomaly", "category", "setting", "action", "active"]


class RangeFile(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos = url, 0
        head = urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60)
        self.size = int(head.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.pos + n, self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        b = urllib.request.urlopen(req, timeout=300).read()
        self.pos += len(b)
        return b

    def readinto(self, buf):
        b = self.read(len(buf))
        buf[: len(b)] = b
        return len(b)


def main(url=URL):
    pf = pq.ParquetFile(RangeFile(url))
    d = pf.read(columns=META).to_pandas()
    s = d.groupby("sample").agg(anomaly=("anomaly", "first"), category=("category", "first"),
                                setting=("setting", "first"), rows=("time", "size"))
    purity = label_mixed_groups(d["anomaly"].astype(int), d["sample"])
    cat = s["category"].values
    out = {
        "dataset": "voraus-AD 100 Hz",
        "n_rows": int(len(d)),
        "n_columns": len(pf.schema_arrow.names),
        "n_samples": int(len(s)),
        "n_anomalous_samples": int(s["anomaly"].sum()),
        "label_by_sample": purity.to_dict(include_tables=False),
        "category_blocks_along_sample_id": int((np.diff(cat) != 0).sum() + 1),
        "n_categories": int(s["category"].nunique()),
        "setting_oracle_f1": oracle_f1_sweep(s["anomaly"].astype(int), s["setting"]).best_f1,
        "rows_per_sample": s["rows"].describe().round(1).to_dict(),
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "voraus_metadata.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "label_by_sample"}, indent=1))
    print(f"label by sample: {purity.n_pure} pure / {purity.n_mixed} mixed")
    return out


if __name__ == "__main__":
    main(*sys.argv[1:2])
