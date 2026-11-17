"""Compare the reproduced pipeline results with the numbers printed in an earlier draft of the paper.

    python scripts/check_earlier_draft.py

A value matches when it rounds to the printed value at the printed number of decimals
(|reproduced - printed| <= half a unit in the last printed place). Entries with a
"known_difference" field carry an explained difference and their own tolerance; they are
reported as "explained" (and as "mismatch" if they leave that tolerance). Writes
results/iot_pipeline/check_against_earlier_draft.csv and returns 1 if any number is a mismatch.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _lookup(entry: dict, out: Path, summary: dict):
    if "json" in entry:
        v = summary
        for k in entry["json"].split("."):
            v = v[k]
        if entry.get("reduce") == "min":
            v = min(v)
        elif entry.get("reduce") == "max":
            v = max(v)
        return float(v)
    t = pd.read_csv(out / entry["file"])
    if entry.get("count_rows"):
        return float(len(t))
    for k, val in entry["row"].items():
        t = t[t[k] == val]
    if len(t) != 1:
        raise KeyError(f"{entry['file']} {entry['row']}: {len(t)} rows")
    return float(t[entry["col"]].iloc[0])


def check(out: Path, expected: Path) -> int:
    summary = json.loads((out / "summary.json").read_text())
    rows = []
    for e in json.loads(expected.read_text())["entries"]:
        try:
            v = _lookup(e, out, summary) * e.get("scale", 1)
            exact = abs(v - e["paper"]) <= 0.5 * 10 ** (-e["decimals"]) + 1e-9
            if exact:
                status = "match"
            elif "known_difference" in e and ("tolerance" not in e or abs(v - e["paper"]) <= e["tolerance"]):
                status = "explained"
            else:
                status = "mismatch"
        except (KeyError, FileNotFoundError) as err:
            v, status = float("nan"), "mismatch"
            e = {**e, "note": f"missing: {err}"}
        rows.append({"check": e["label"], "paper": e["paper"], "reproduced": round(v, e["decimals"] + 2),
                     "status": status, "note": e.get("known_difference", e.get("note", ""))})
    t = pd.DataFrame(rows)
    t.to_csv(out / "check_against_earlier_draft.csv", index=False)
    n = t.status.value_counts()
    print(f"{n.get('match', 0)} of {len(t)} numbers match the paper, {n.get('explained', 0)} differ "
          f"for an explained reason, {n.get('mismatch', 0)} mismatch")
    shown = t[t.status != "match"]
    if len(shown):
        with pd.option_context("display.width", 250, "display.max_colwidth", 90):
            print(shown.to_string(index=False))
    return int((t.status == "mismatch").any())


if __name__ == "__main__":
    sys.exit(check(ROOT / "results" / "iot_pipeline", ROOT / "scripts" / "earlier_draft_numbers.json"))
