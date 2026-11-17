"""SKAB: inference for the elapsed-time rule that respects the experiment families.

Usage: python -I scripts/skab_family.py SKAB_DIR

The 34 experiments come in three families (valve1: 16 files, valve2: 4, other: 14), and
the valve1 files are near-replicates of one set-up, so resampling experiments as if
independent overstates the information. Three checks of the rule's pooled F1 (10 s bins,
test rows):
  1. stratified bootstrap: experiments resampled within each family;
  2. cluster bootstrap: the 16 valve1 files form one cluster, every other experiment its
     own (19 clusters), clusters resampled;
  3. leave one family out: the flagged bins are chosen on the other two families and
     applied to the held-out family; pooled F1 over the three held-out families, and per
     family.

Writes results/skab_family.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_skab import load  # noqa: E402
from label_audit import oracle_f1_sweep  # noqa: E402

BIN_S = 10
N_BOOT = 10_000


def f1_counts(tp, n_pred, n_pos):
    return 2 * tp / (n_pred + n_pos)


def main(skab: str) -> dict:
    per = json.loads((ROOT / "results" / "skab_paired_test.json").read_text())["per_experiment"]
    fam = np.array([p["experiment"].split("/")[0] for p in per])
    tp, npred, npos = (np.array([p[k] for p in per], dtype=float) for k in ("tp", "n_pred", "n_pos"))
    pooled = f1_counts(tp.sum(), npred.sum(), npos.sum())
    rng = np.random.default_rng(0)
    out = {"pooled_f1": pooled, "families": {f: int((fam == f).sum()) for f in np.unique(fam)}, "n_boot": N_BOOT}

    # 1. stratified by family
    idx_by = {f: np.flatnonzero(fam == f) for f in np.unique(fam)}
    boot = np.empty(N_BOOT)
    for i in range(N_BOOT):
        pick = np.concatenate([rng.choice(ix, len(ix)) for ix in idx_by.values()])
        boot[i] = f1_counts(tp[pick].sum(), npred[pick].sum(), npos[pick].sum())
    out["stratified_bootstrap_95"] = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]

    # 2. valve1 as one cluster
    clusters = [np.flatnonzero(fam == "valve1")] + [np.array([i]) for i in np.flatnonzero(fam != "valve1")]
    for i in range(N_BOOT):
        pick = np.concatenate([clusters[j] for j in rng.integers(0, len(clusters), len(clusters))])
        boot[i] = f1_counts(tp[pick].sum(), npred[pick].sum(), npos[pick].sum())
    out["cluster_bootstrap_95"] = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
    out["clusters"] = len(clusters)

    # 3. leave one family out
    d = load(Path(skab) / "data")
    sub = d[d["test_part"]].reset_index(drop=True)
    y = sub["anomaly"].to_numpy().astype(int)
    bins = (sub["elapsed_s"] // BIN_S).astype(int).astype(str)
    sfam = sub["experiment"].str.split("/").str[0].to_numpy()
    pred = np.zeros(len(y), dtype=int)
    for f in np.unique(sfam):
        tr = sfam != f
        chosen = oracle_f1_sweep(y[tr], bins[tr]).flagged_levels
        pred[~tr] = bins[~tr].isin(chosen).to_numpy().astype(int)
    lofo = {f: float(2 * (y[sfam == f] & pred[sfam == f]).sum() / (y[sfam == f].sum() + pred[sfam == f].sum()))
            for f in np.unique(sfam)}
    out["leave_one_family_out"] = {"pooled_f1": float(2 * (y & pred).sum() / (y.sum() + pred.sum())), "per_family": lofo,
                                   "flag_all_per_family": {f: float(2 * y[sfam == f].sum() / (y[sfam == f].sum() + (sfam == f).sum()))
                                                           for f in np.unique(sfam)}}
    (ROOT / "results" / "skab_family.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    print(json.dumps(main(sys.argv[1]), indent=1))
