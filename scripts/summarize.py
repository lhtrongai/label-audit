"""Write results/summary.md and the generated parts of README.md.

Every number is taken from the macros that paper/scripts/make_numbers.py computes from
results/, so the README, the summary and the paper print the same values with the same
rounding; nothing is typed by hand. A few structural counts that the paper does not print
(pure and mixed groups per benchmark) are read from results/*.json directly.

Usage: python scripts/summarize.py
"""

import importlib.util
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
PAPER = ROOT / "paper"


def paper_macros():
    spec = importlib.util.spec_from_file_location("make_numbers", PAPER / "scripts" / "make_numbers.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    m, _ = mod.compute(str(ROOT), str(PAPER / "generated" / "skab_schedule.json"))
    return m


def plain(s):
    """LaTeX macro value to plain text: 2{,}122 -> 2,122; 16.0\\% -> 16.0%; \\ensuremath{1/51} -> 1/51."""
    s = s.replace("{,}", ",").replace("\\%", "%")
    s = re.sub(r"\\ensuremath\{(.*)\}", r"\1", s)
    assert "\\" not in s and "$" not in s, s
    return s


class Plain(dict):
    """Macros as plain text, converted when read (some macros hold math and are never read here)."""

    def __getitem__(self, k):
        return plain(dict.__getitem__(self, k))


def load(name):
    return json.loads((RES / f"{name}.json").read_text())


def build(m):
    n = Plain(m)
    t, c, v = load("tep")["splits"]["testing"], load("cwru"), load("voraus_metadata")
    sk = load("skab")
    sh = pd.read_csv(RES / "iot_pipeline" / "check_against_earlier_draft.csv")
    counts = sh["status"].value_counts()

    findings = [
        f"- **SKAB v0.9: the label is predicted by the protocol clock.** {n['skabOnsetNearMark']} of "
        f"{n['skabExperiments']} anomalies start within {n['skabTol']} s of {n['skabClockMark']} s after "
        f"the recording starts. A rule read off the documented schedule (minutes {n['skabScheduleStartMin']} to "
        f"{n['skabScheduleEndMin']} of every recording), with no labels and no sensors, scores F1 "
        f"{n['skabScheduleFone']} on the test rows and metric of the repository leaderboard, above every entry "
        f"(best {n['skabBestPublished']}); a rule that learns the span from the labels of the other experiments "
        f"scores {n['skabNestedFone']}, and the best classifier we tuned on the sensors with labels reaches "
        f"{n['skabTunedSensorsBest']}. The schedule is documented; what is new is its measured consequence.",
        f"- **Robotic IoT benchmark (Zenodo 20346694): a per-run label plus calibration of the nominal "
        f"scenario alone produce the published F1 of {n['iotBaselineBinaryFone']}.** Under cross-validation "
        f"grouped by run, all {n['iotModels']} classifiers reach F1 = {n['iotGroupedFone']}, as does the "
        f"published Random Forest. The per-run label also covers the {n['iotInactiveShare']} of fault rows on "
        f"which, by the generator script, no fault acts, and only the nominal scenario is calibrated to real "
        f"recordings: the middleware topic rate is {n['iotRateNominal']} Hz in every nominal row and at most "
        f"{n['iotRateFaultMax']} Hz in every fault row, so one threshold on it gives the same F1. On the rows "
        f"before calibration the same classifiers reach {n['iotRelabelUncalRunMin']} to "
        f"{n['iotRelabelUncalRunMax']} with the per-run label (flagging every row: {n['iotFlagAllAnomalyFone']}), "
        f"and {n['iotRelabelUncalRowMin']} to {n['iotRelabelUncalRowMax']} with labels set per row from the "
        f"generator's fault windows. The calibration lifts the other targets too: before it, the same models "
        f"score scenario macro-F1 {n['iotUncScenMin']} to {n['iotUncScenMax']} and severity R2 "
        f"{n['iotUncSevMin']} to {n['iotUncSevMax']}. Severity is drawn as a scenario constant plus noise after "
        f"the features, so no model of the features can exceed R2 = {n['iotSevEtaSq']} (best model "
        f"{n['iotSevBest']}).",
        f"- **Consistency check on two benchmarks with reported flaws.** The audit re-finds the CWRU "
        f"structure (each of {n['cwruClasses']} classes backed by one physical bearing) and the Tennessee "
        f"Eastman pre-onset copies, which bound the {n['teConditions']}-class test accuracy of every causal "
        f"model at {n['teCausalAccTest']} and the binary F1 of every deterministic per-sample detector at "
        f"{n['teFingerprintBinaryTest']} (flagging every row: {n['teFlagAllFone']}).",
    ]

    rows = [
        ("SKAB v0.9",
         f"anomaly by experiment: {sk['label_by_experiment']['n_pure']} pure / "
         f"{sk['label_by_experiment']['n_mixed']} mixed (row-level label, right unit)",
         "n/a (no continuous target)",
         f"rule read off the documented schedule, no labels or sensors: {n['skabScheduleFone']}; "
         f"elapsed-time rule, bins chosen on other experiments: {n['skabNestedFone']}; leaderboard best "
         f"{n['skabBestPublished']}; flag-every-row {n['skabFlagAllFone']}; best tuned classifier on the "
         f"sensors {n['skabTunedSensorsBest']}, on the sensors plus elapsed time {n['skabTunedTimeBest']}",
         f"Label predicted by the protocol clock: {n['skabOnsetNearMark']} of {n['skabExperiments']} anomalies "
         f"start within {n['skabTol']} s of {n['skabClockMark']} s. Schedule documented; consequence new."),
        ("Robotic IoT (Zenodo 20346694)",
         f"anomaly label by run: {n['iotPureRuns']} pure / {n['iotMixedRuns']} mixed; "
         f"{n['iotInactiveShare']} of fault rows have no active fault",
         f"severity by scenario: {n['iotSevEtaSq']} (ceiling, exact by the generator)",
         f"danger (severity > {n['iotDangerThreshold']}) by scenario: {n['iotDangerOracle']}; "
         f"anomaly 1 only through the calibration",
         "Per-run label plus calibration of the nominal scenario only; one calibrated channel gives the "
         "published F1. Cues documented; effect new."),
        ("Tennessee Eastman, Rieth et al. 2017",
         f"faultNumber by run: {t['label_by_run']['n_pure']:,} pure / {t['label_by_run']['n_mixed']} mixed; "
         f"{n['teConflictShare']} of test rows in identical inputs with conflicting labels",
         "n/a (no continuous target)",
         f"{n['teConditions']}-class accuracy, causal models: {n['teCausalAccTest']} test / "
         f"{n['teCausalAccTrain']} train ({n['teAccCeilTest']} from the pre-onset copies alone); binary F1, "
         f"deterministic per-sample detectors: {n['teFingerprintBinaryTest']}, flag-every-row {n['teFlagAllFone']}",
         "Run-level label also on the pre-onset rows, which copy fault-free rows. Reported; causal bound new."),
        ("CWRU bearing, 12k drive end",
         f"label by recording: {c['label_by_recording']['n_pure']} pure / {c['label_by_recording']['n_mixed']} "
         f"mixed; classes backed by one bearing: {len(c['label_by_bearing']['labels_with_single_group'])} of "
         f"{n['cwruClasses']}",
         f"window RMS by recording: {n['cwruTwelveRmsEtaSq']} (normal recordings resampled to 12 kHz; not a ceiling)",
         f"fault-vs-normal by bearing: {n['cwruOracleFone']}",
         "Label is the identity of the physical bearing; no split tests an unseen bearing. Known."),
    ]
    table = ["| Benchmark | Label-mixed groups | Eta squared | Oracle ceiling | Verdict |",
             "|---|---|---|---|---|"] + ["| " + " | ".join(r) + " |" for r in rows]
    notes = [
        "",
        f"Two more benchmarks, examined in the appendix of the paper. voraus-AD ({n['vorausSamples']} samples, "
        f"label by sample {v['label_by_sample']['n_pure']:,} pure / {v['label_by_sample']['n_mixed']} mixed, the "
        f"unit it is scored at): the configuration column `setting` alone separates the classes (sorted-sweep "
        f"F1 {n['vorausSettingOracle']}), and among the {n['vorausNormalSamples']} normal samples the measured "
        f"channels identify the setting with balanced accuracy {n['vorausSetMeasBalAcc']} (chance "
        f"{n['vorausChance']}, p ≤ {n['vorausPFloorFrac']}); the settings lie in {n['vorausSettingBlocks']} "
        f"contiguous blocks of sample ids, so setting and recording session cannot be told apart. SHAD "
        f"({n['shadSeries']} series): two label cues confirmed but small (chosen on other series, elapsed time "
        f"scores F1 {n['shadTimeOut']} and scenario with elapsed time {n['shadBothOut']}, against "
        f"{n['shadFlagAll']} for flagging every row; gains {n['shadTimeGain']} and {n['shadBothGain']}, "
        f"corrected resampled t-test with Holm's correction), and on the first "
        f"{n['shadEfMinutes']} minutes, before any failure, the event-free-row test separates the failure "
        f"(test) series from the nominal (training) series with AUC {n['shadEfAuc']} "
        f"(p ≤ {n['shadEfPFloorFrac']}).",
    ]
    check = (f"The check writes `results/iot_pipeline/check_against_earlier_draft.csv`: {counts.get('match', 0)} "
             f"of {len(sh)} numbers match to the printed decimal, and each of the other "
             f"{len(sh) - counts.get('match', 0)} carries the reason it differs (library numerics of at most "
             f"0.0003, rounding inside the draft, or an error in the draft).")
    return findings, table + notes, check


def fill(txt, tag, body):
    start, end = f"<!-- {tag}:start -->", f"<!-- {tag}:end -->"
    assert start in txt and end in txt, tag
    head, rest = txt.split(start, 1)
    return head + start + "\n" + body + "\n" + end + rest.split(end, 1)[1]


def main():
    findings, table, check = build(paper_macros())
    lines = ["# Audit summary", "", "Generated by scripts/summarize.py; every number is a macro of paper/numbers.tex.",
             "", "## Main findings", "", *findings, "", "## Results by benchmark", "", *table]
    (RES / "summary.md").write_text("\n".join(lines) + "\n")
    readme = ROOT / "README.md"
    txt = readme.read_text()
    txt = fill(txt, "findings", "\n".join(findings))
    txt = fill(txt, "summary", "\n".join(table))
    txt = fill(txt, "check", check)
    readme.write_text(txt)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
