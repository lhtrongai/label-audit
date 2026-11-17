"""Every model, hyperparameter, split and threshold used in the confirmation steps.

Usage: python -I scripts/model_table.py

The settings are read from the objects the scripts build (get_params of a fresh model),
not typed here, so the table cannot drift from the code. Only parameters that differ
from the library default are listed, with random seeds.

Writes results/model_table.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def changed(est) -> dict:
    """Parameters that differ from a default instance of the same class (nested estimators flattened)."""
    if hasattr(est, "steps"):
        return {name: changed(step) for name, step in est.steps}
    default = type(est)().get_params(deep=False)
    keep = {}
    for k, v in est.get_params(deep=False).items():
        if k in ("n_jobs", "verbose", "verbosity"):
            continue
        if default.get(k, object()) != v:
            keep[k] = v if isinstance(v, (int, float, str, bool, type(None))) else str(v)
    return {"class": type(est).__name__, **keep}


def main() -> dict:
    from label_audit.event_free import _default_model
    from robotic_iot import models
    import iot_severity_residual
    import skab_sensor_clock
    import skab_supervised_tuned
    import tep_startup
    from lightgbm import LGBMClassifier

    rows = [
        {"step": "event-free-row test (robotic IoT, SHAD, CWRU path)", "model": changed(_default_model()),
         "split": "5 folds of whole groups, class-balanced, rebuilt for every draw",
         "decision": "none (ROC AUC of out-of-fold probabilities)", "null": "whole groups swapped between classes"},
        {"step": "residual check, severity (robotic IoT)",
         "model": {k: changed(v()) for k, v in iot_severity_residual.residual_models().items()},
         "split": "the 5 folds of the robotic IoT tables (GroupKFold by run, two runs of every scenario per fold); with history features, LightGBM on one split grouped by run (80 training and 20 test runs)", "decision": "none (out-of-run R2)", "null": "-"},
        {"step": "classifiers of the robotic IoT tables", "model": {k: changed(v()) for k, v in models.classifiers().items()},
         "split": "stratified GroupKFold by run, 5 folds", "decision": "predict (probability 0.5)", "null": "-"},
        {"step": "SKAB untuned per-row classifier", "model": changed(skab_sensor_clock.model("clf")),
         "split": "leave one experiment out, test rows", "decision": "probability >= 0.5", "null": "-"},
        {"step": "SKAB tuned classifiers", "model": {k: [changed(skab_supervised_tuned.make(k, g)) for g in grid]
                                                     for k, grid in skab_supervised_tuned.GRID.items()},
         "split": "leave one experiment out; grid and threshold chosen by 3-fold GroupKFold on the 33 training experiments",
         "decision": f"threshold from {skab_supervised_tuned.THRESHOLDS[0]} to {skab_supervised_tuned.THRESHOLDS[-1]} in steps of 0.05",
         "null": "-"},
        {"step": "Tennessee Eastman start-up score and detector",
         "model": changed(LGBMClassifier(n_estimators=100, random_state=42)),
         "split": "GroupKFold by simulationRun, 5 folds, no shuffling, fault-free runs of the partition",
         "decision": "one threshold on the score, exact sweep on the scored partition (also chosen on the other half of the runs)",
         "null": f"block of the same length shifted to a random offset per run, {tep_startup.N_NULL} draws"},
    ]
    out = {"rows": rows}
    (ROOT / "results" / "model_table.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    return out


if __name__ == "__main__":
    print(json.dumps(main(), indent=1, default=str))
