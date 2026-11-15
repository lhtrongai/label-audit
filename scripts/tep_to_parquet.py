"""Convert the four Rieth et al. (2017) TEP RData files to compact parquet files.

Usage: python scripts/tep_to_parquet.py RDATA_DIR OUT_DIR
Design columns (faultNumber, simulationRun, sample) are stored as int16 and the 52
process variables as float32.
"""
import sys, time
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rdata_columns import read_dataframe_columns

FILES = ["TEP_FaultFree_Training", "TEP_FaultFree_Testing",
         "TEP_Faulty_Training", "TEP_Faulty_Testing"]

def main(src, dst):
    Path(dst).mkdir(parents=True, exist_ok=True)
    keep = {i: ("int16" if i < 3 else "float32") for i in range(55)}
    for name in FILES:
        t = time.time()
        cols = read_dataframe_columns(str(Path(src) / f"{name}.RData"), keep)
        df = pd.DataFrame(cols)
        df.to_parquet(Path(dst) / f"{name}.parquet", index=False)
        print(f"{name}: {df.shape} in {time.time() - t:.0f}s", flush=True)
        del df, cols

if __name__ == "__main__":
    main(*sys.argv[1:3])
