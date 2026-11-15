"""Audit of the Tennessee Eastman Process data of Rieth et al. (2017).

Source: Harvard Dataverse, doi:10.7910/DVN/6C3JR1 (public-domain dedication).
Usage:
    python scripts/tep_to_parquet.py RDATA_DIR PARQUET_DIR   # once
    python scripts/audit_tep.py PARQUET_DIR

What is checked, per split (training: 500 samples per run, fault introduced after
sample 20; testing: 960 samples, fault after sample 160, as stated by the data
description):

1. label_mixed_groups: is the label (faultNumber) constant within each simulation run?
2. Onset check without a model: at every sample index t, compare the 500 runs of each
   fault with the 500 fault-free runs, variable by variable (z statistic of the mean
   difference and of the log variance ratio), and test whether each faulty row is
   bit-identical to the fault-free row with the same simulationRun and sample. A fault
   counts as shifted when some |z| after the onset exceeds the expected maximum of
   |N(0,1)| over that many tests.
2b. Exact duplicates: rows with bit-identical process variables but different labels,
   found by fingerprinting rows and passing the fingerprint to label_mixed_groups.
3. Ceilings from the design: rows of a faulty run before the onset are in the same
   physical state as fault-free rows, so an oracle that knows the physical state
   ("fault-free" or "fault f active") is the best any row-level model can do.
   - 21-class accuracy ceiling = group-majority accuracy over physical-state cells
   - binary fault-vs-normal F1 ceiling = oracle_f1_sweep over the same cells
   - per-fault recall ceiling = share of post-onset rows in a faulty run
   These bounds hold for any model that sees only rows up to the current sample.
   A second number merges faults with no single-variable mean or variance shift into
   the fault-free state; it is a per-sample estimate, not a bound, because temporal
   statistics (e.g. CUSUM) can still detect such faults.
eta squared does not apply: the benchmark has no continuous target.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from label_audit import (  # noqa: E402
    label_mixed_groups,
    oracle_f1_sweep,
    update_fingerprint,
)

SPLITS = {
    "training": {"files": ("TEP_FaultFree_Training", "TEP_Faulty_Training"), "onset": 20},
    "testing": {"files": ("TEP_FaultFree_Testing", "TEP_Faulty_Testing"), "onset": 160},
}
DESIGN = ["faultNumber", "simulationRun", "sample"]


def design_frame(path: Path) -> pd.DataFrame:
    return pq.read_table(path, columns=DESIGN).to_pandas().astype("int32")


def cube_index(d: pd.DataFrame, n_fault: int, n_run: int, n_t: int) -> np.ndarray:
    """Row positions that reshape a column into (fault, run, sample)."""
    order = np.lexsort((d["sample"].values, d["simulationRun"].values, d["faultNumber"].values))
    srt = d.iloc[order]
    assert (srt["sample"].values.reshape(n_fault, n_run, n_t) == np.arange(1, n_t + 1)).all()
    return order


def onset_check(dirpath: Path, name_free: str, name_fault: str, onset: int) -> dict:
    d0 = design_frame(dirpath / f"{name_free}.parquet")
    d1 = design_frame(dirpath / f"{name_fault}.parquet")
    n_run, n_t = d0["simulationRun"].nunique(), int(d0["sample"].max())
    faults = np.sort(d1["faultNumber"].unique())
    o0 = cube_index(d0, 1, n_run, n_t)
    o1 = cube_index(d1, len(faults), n_run, n_t)
    variables = [c for c in pq.read_schema(dirpath / f"{name_fault}.parquet").names
                 if c not in DESIGN]
    zmean = np.zeros((len(faults), n_t, len(variables)), dtype=np.float32)
    zvar = np.zeros_like(zmean)
    same = np.ones((len(faults), n_run, n_t), dtype=bool)  # row equal to fault-free row
    f0 = pq.ParquetFile(dirpath / f"{name_free}.parquet")
    f1 = pq.ParquetFile(dirpath / f"{name_fault}.parquet")
    for j, v in enumerate(variables):
        x0 = f0.read(columns=[v]).column(0).to_numpy()[o0].astype(np.float64)
        x0 = x0.reshape(n_run, n_t)
        x1 = f1.read(columns=[v]).column(0).to_numpy()[o1].astype(np.float64)
        x1 = x1.reshape(len(faults), n_run, n_t)
        same &= x1 == x0[None]
        m0, s0 = x0.mean(0), x0.var(0, ddof=1)
        m1, s1 = x1.mean(1), x1.var(1, ddof=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            zmean[:, :, j] = (m1 - m0) / np.sqrt(s1 / n_run + s0 / n_run)
            # log variance ratio has SD about sqrt(2/(n-1) + 2/(n-1))
            zvar[:, :, j] = np.log(s1 / s0) / np.sqrt(4.0 / (n_run - 1))
    zmean = np.nan_to_num(np.abs(zmean), nan=0.0, posinf=0.0)
    zvar = np.nan_to_num(np.abs(zvar), nan=0.0, posinf=0.0)
    pre = slice(0, onset)          # samples 1..onset
    post = slice(onset, n_t)       # samples onset+1..n_t
    n_tests_pre = int(zmean[:, pre].size)
    # Before the onset the faulty runs turn out to be exact copies of the fault-free
    # runs with the same simulationRun index, so the pre-onset |z| is 0 and gives no
    # null range. The reference is the expected maximum of |N(0,1)| over the number of
    # post-onset tests of one fault and one statistic.
    n_tests_post = int(zmean[0, post].size)
    thr = float(np.sqrt(2 * np.log(2 * n_tests_post)))
    per_fault = []
    for i, f in enumerate(faults):
        exceed = (zmean[i, post].max(1) > thr) | (zvar[i, post].max(1) > thr)
        changed = ~same[i, :, post].all(0)
        first = int(np.argmax(exceed)) + onset + 1 if exceed.any() else None
        per_fault.append({
            "fault": int(f),
            "max_abs_z_mean_pre_onset": float(zmean[i, pre].max()),
            "max_abs_z_mean_post_onset": float(zmean[i, post].max()),
            "max_abs_z_logvar_post_onset": float(zvar[i, post].max()),
            "first_sample_beyond_threshold": first,
            "first_sample_any_run_differs_from_fault_free": (
                int(np.argmax(changed)) + onset + 1 if changed.any() else None),
            "share_post_onset_samples_beyond_threshold": float(exceed.mean()),
            "shift_detected": bool(exceed.any()),
        })
    return {
        "n_runs_per_fault": int(n_run),
        "n_samples": int(n_t),
        "onset_sample_documented": onset,
        "n_variables": len(variables),
        "max_abs_z_mean_pre_onset_all_faults": float(zmean[:, pre].max()),
        "max_abs_z_logvar_pre_onset_all_faults": float(zvar[:, pre].max()),
        "share_pre_onset_faulty_rows_identical_to_fault_free_row": float(same[:, :, pre].mean()),
        "share_post_onset_faulty_rows_identical_to_fault_free_row": float(same[:, :, post].mean()),
        "n_tests_pre_onset_per_statistic": n_tests_pre,
        "n_tests_post_onset_per_fault_per_statistic": n_tests_post,
        "detection_threshold_abs_z": thr,
        "per_fault": per_fault,
    }


def duplicate_contradictions(dirpath: Path, name_free: str, name_fault: str,
                             d: pd.DataFrame, onset: int) -> dict:
    """Rows with bit-identical process variables but different labels."""
    f0 = pq.ParquetFile(dirpath / f"{name_free}.parquet")
    f1 = pq.ParquetFile(dirpath / f"{name_fault}.parquet")
    variables = [c for c in f1.schema_arrow.names if c not in DESIGN]
    h = None
    for v in variables:
        col = np.concatenate([f0.read(columns=[v]).column(0).to_numpy(),
                              f1.read(columns=[v]).column(0).to_numpy()])
        h = update_fingerprint(h, col)
    dup = label_mixed_groups(d["faultNumber"], h)
    mixed_keys = dup.table.loc[dup.table["mixed"], "group"]
    in_mixed = pd.Series(h).isin(set(mixed_keys)).values
    sizes = dup.table.loc[dup.table["mixed"], "n_rows"]
    return {
        "n_distinct_inputs": dup.n_groups,
        "n_inputs_with_conflicting_labels": dup.n_mixed,
        "row_share_in_conflicting_inputs": dup.row_share_in_mixed,
        "conflicting_input_group_size": sizes.value_counts().to_dict(),
        "all_conflicting_rows_are_pre_onset": bool((d.loc[in_mixed, "sample"] <= onset).all()),
        "accuracy_ceiling_from_duplicates_alone": dup.group_majority_accuracy,
    }


def ceilings(d: pd.DataFrame, onset: int, merged_faults=()) -> dict:
    active = (d["faultNumber"] > 0) & (d["sample"] > onset) & ~d["faultNumber"].isin(merged_faults)
    cell = np.where(active, "fault_" + d["faultNumber"].astype(str), "fault_free_state")
    cells = label_mixed_groups(d["faultNumber"], cell)
    binary = oracle_f1_sweep((d["faultNumber"] > 0).astype(int), cell)
    flag_all_f1 = 2 * (d["faultNumber"] > 0).mean() / (1 + (d["faultNumber"] > 0).mean())
    return {
        "merged_into_fault_free_state": list(map(int, merged_faults)),
        "multiclass_accuracy_ceiling": cells.group_majority_accuracy,
        "binary_f1_ceiling": binary.best_f1,
        "binary_f1_ceiling_flags_fault_free_state": "fault_free_state" in binary.flagged_levels,
        "binary_f1_flag_every_row": float(flag_all_f1),
        "row_share_label_faulty_but_state_fault_free": float(
            ((d["faultNumber"] > 0) & ~active).mean()),
    }


def main(dirpath: str) -> dict:
    dirpath = Path(dirpath)
    out = {"dataset": "Tennessee Eastman Process, Rieth et al. 2017 (doi:10.7910/DVN/6C3JR1)",
           "splits": {}}
    for split, cfg in SPLITS.items():
        free, fault = cfg["files"]
        onset = cfg["onset"]
        d = pd.concat([design_frame(dirpath / f"{free}.parquet"),
                       design_frame(dirpath / f"{fault}.parquet")], ignore_index=True)
        run_id = d["faultNumber"].astype(str) + "_" + d["simulationRun"].astype(str)
        purity = label_mixed_groups(d["faultNumber"], run_id)
        chk = onset_check(dirpath, free, fault, onset)
        dup = duplicate_contradictions(dirpath, free, fault, d, onset)
        undetected = [p["fault"] for p in chk["per_fault"] if not p["shift_detected"]]
        n_t = chk["n_samples"]
        res = {
            "n_rows": int(len(d)),
            "label_by_run": purity.to_dict(include_tables=False),
            "onset_check": chk,
            "exact_duplicates": dup,
            "ceiling_design_only": ceilings(d, onset),
            "per_sample_estimate_merging_faults_without_marginal_shift": ceilings(d, onset, undetected),
            "per_fault_recall_ceiling": (n_t - onset) / n_t,
        }
        out["splits"][split] = res

        c = res["ceiling_design_only"]
        c2 = res["per_sample_estimate_merging_faults_without_marginal_shift"]
        print(f"== {split}: {len(d)} rows, {purity.n_groups} runs, "
              f"{purity.n_pure} pure / {purity.n_mixed} mixed")
        print(f"   pre-onset: max |z| mean {chk['max_abs_z_mean_pre_onset_all_faults']:.2f}, "
              f"log-variance {chk['max_abs_z_logvar_pre_onset_all_faults']:.2f}; "
              f"share of pre-onset faulty rows identical to the fault-free row "
              f"{chk['share_pre_onset_faulty_rows_identical_to_fault_free_row']:.4f} "
              f"(post-onset {chk['share_post_onset_faulty_rows_identical_to_fault_free_row']:.4f})")
        print(f"   exact duplicates: {dup['n_inputs_with_conflicting_labels']} distinct inputs "
              f"carry conflicting labels, {dup['row_share_in_conflicting_inputs']:.4f} of rows, "
              f"group sizes {dup['conflicting_input_group_size']}, all pre-onset: "
              f"{dup['all_conflicting_rows_are_pre_onset']}; row-level accuracy ceiling "
              f"from duplicates alone {dup['accuracy_ceiling_from_duplicates_alone']:.4f}")
        print(f"   detection threshold |z| > {chk['detection_threshold_abs_z']:.2f} "
              f"({chk['n_tests_post_onset_per_fault_per_statistic']} tests per fault)")
        for p in chk["per_fault"]:
            print(f"   fault {p['fault']:2d}: first differing sample "
                  f"{p['first_sample_any_run_differs_from_fault_free']}, first beyond "
                  f"threshold {p['first_sample_beyond_threshold']}, post-onset max |z| mean "
                  f"{p['max_abs_z_mean_post_onset']:.1f}, log-var "
                  f"{p['max_abs_z_logvar_post_onset']:.1f}")
        print(f"   faults with no mean or variance shift beyond the threshold: {undetected}")
        print(f"   rows labelled faulty but in fault-free state: "
              f"{c['row_share_label_faulty_but_state_fault_free']:.4f}")
        print(f"   21-class accuracy ceiling (design only): {c['multiclass_accuracy_ceiling']:.4f}")
        print(f"   per-sample estimate if faults {undetected} are merged into the fault-free "
              f"state: {c2['multiclass_accuracy_ceiling']:.4f} (not a ceiling: temporal "
              f"monitoring such as CUSUM can detect them)")
        print(f"   binary F1 ceiling: design only {c['binary_f1_ceiling']:.4f} "
              f"(flag-everything detector {c['binary_f1_flag_every_row']:.4f})")
        print(f"   per-fault recall ceiling {res['per_fault_recall_ceiling']:.4f}")

    res_dir = ROOT / "results"
    res_dir.mkdir(exist_ok=True)
    (res_dir / "tep.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
