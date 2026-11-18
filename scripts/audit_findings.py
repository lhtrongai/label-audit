"""One record per audit finding, for every benchmark audited, from the committed results.

Usage: python -I scripts/audit_findings.py

Each record (label_audit.Finding) names the step that flagged the finding, what the
auditor chose to do about it, the model or rule that confirmed it, and the outcome. The
numbers in each record are read from results/ here; nothing is typed by hand.

Writes results/audit_findings.json and results/audit_findings.csv.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from label_audit import Finding, findings_table  # noqa: E402


WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}


def up(x: float, d: int = 4) -> str:
    """A ceiling rounded up, so that 'cannot exceed x' stays true after rounding."""
    return f"{math.ceil(x * 10 ** d - 1e-9) / 10 ** d:.{d}f}"


def p_text(p: float, n: int, d: int = 3) -> str:
    """A permutation p-value for the record; at the floor 1/(n+1) it is a bound, rounded up."""
    if abs(p - 1 / (n + 1)) < 1e-12:
        return "p <= " + up(p, d)
    return "p {:.{}f}".format(p, d)


def load(name: str) -> dict:
    return json.loads((ROOT / "results" / name).read_text())


def main() -> list[Finding]:
    ri, pv, sr = load("robotic_iot.json"), load("iot_provenance/summary.json"), load("iot_severity_residual/summary.json")
    ef, ga = load("iot_event_free.json"), load("iot_generator_audit.json")
    sk, sp, sc = load("skab.json"), load("skab_paired_test.json"), load("skab_sensor_clock.json")
    sch = json.loads((ROOT / "paper" / "generated" / "skab_schedule.json").read_text())
    tp, ts, td = load("tep.json")["splits"]["testing"], load("tep_startup.json"), load("tep_details.json")
    cw, cd, cp = load("cwru.json"), load("cwru_details.json"), load("cwru_path.json")
    vm, vs = load("voraus_metadata.json"), load("voraus_setting.json")
    sh = load("shad_audit.json")
    ar, st = load("iot_activity_rule.json"), load("skab_supervised_tuned.json")
    sr_, pf_ = load("skab_schedule_rule.json"), load("perm_floor_1000.json")

    out = []
    # ---------------------------------------------------------------- robotic IoT
    cal, unc = ef["calibrated"]["before_window"], ef["uncalibrated"]["before_window"]
    zs = sorted(int(z) for z in ar["data_rule_by_threshold"])
    whole_ok = sum(ar["whole_run_match_every_threshold"].values())
    out.append(Finding(
        benchmark="Robotic IoT", finding="anomaly label set per run, also on rows where no fault acts",
        flagged_by="label granularity ({} of {} runs carry one label)".format(
            ri["per_run_anomaly_label_by_run"]["n_pure"], ri["per_run_anomaly_label_by_run"]["n_groups"]),
        auditor_choice="read the generator for when each fault acts and compare with the label",
        confirmed_by="generator script: {:.1%} of fault rows labelled while no fault acts; a data rule recovers both "
                     "windows but only {} of the {} always-active faults".format(
                         pv["inactive_fault_rows"] / pv["n_fault_rows"],
                         WORDS[whole_ok], WORDS[len(ar["whole_run_match_every_threshold"])]),
        outcome="design artifact",
        evidence={"inactive_fault_rows": pv["inactive_fault_rows"], "n_fault_rows": pv["n_fault_rows"],
                  "whole_run_faults_marked_at_every_threshold": whole_ok}))
    out.append(Finding(
        benchmark="Robotic IoT", finding="only the nominal scenario is calibrated, so calibrated channels separate it from "
                                         "every fault row",
        flagged_by="documented calibration status (a default candidate cue)",
        auditor_choice="compare with the rows before calibration; test rows before any window",
        confirmed_by="event-free-row test: AUC {:.3f} ({}) on the calibrated file, {:.3f} ({}) on the "
                     "uncalibrated file".format(cal["auc"], p_text(cal["p_value"], cal["n_permutations"]),
                                                unc["auc"], p_text(unc["p_value"], unc["n_permutations"])),
        outcome="design artifact",
        evidence={"auc_calibrated": cal["auc"], "p_calibrated": cal["p_value"], "auc_uncalibrated": unc["auc"],
                  "p_uncalibrated": unc["p_value"], "flag_all_f1": pv["flag_all_f1_per_run"]}))
    out.append(Finding(
        benchmark="Robotic IoT", finding="severity is the scenario default plus noise drawn after the features",
        flagged_by="variance share of the scenario {:.4f}".format(ri["severity_eta_squared_by_scenario"]["eta_squared"]),
        auditor_choice="report the ceiling and read the generator line that draws severity",
        confirmed_by="best residual R2 of LightGBM, random forest and kNN {:.4f}; severity drawn after the features in generator line {}".format(
            sr["residual_r2_max_over_models_and_folds"], ga["severity_draw"]["line"]),
        outcome="design artifact",
        evidence={"eta_squared": ri["severity_eta_squared_by_scenario"]["eta_squared"],
                  "residual_r2_max": sr["residual_r2_max_over_models_and_folds"]}))
    out.append(Finding(
        benchmark="Robotic IoT", finding="danger, a target built for this study, thresholds a per-row draw that no feature reads",
        flagged_by="oracle sweep over scenarios, F1 {}".format(up(ri["danger_oracle_by_scenario"]["best_f1"])),
        auditor_choice="report the ceiling",
        confirmed_by="within-scenario classifier no better than chance; out-of-run oracle {}".format(up(ri["danger_oracle_by_scenario_out_of_run"]["f1"])),
        outcome="worked example",
        evidence={"oracle_f1": ri["danger_oracle_by_scenario"]["best_f1"],
                  "oracle_f1_out_of_run": ri["danger_oracle_by_scenario_out_of_run"]["f1"]}))
    # ---------------------------------------------------------------- SKAB
    cr = sc["published_common_rows"]
    out.append(Finding(
        benchmark="SKAB", finding="anomaly windows placed by the protocol clock",
        flagged_by="oracle sweep over elapsed-time bins ({} of {} onsets within {:.0f} s of {:.0f} s)".format(
            sch["onset_near_mark"], sch["experiments"], sch["tolerance_s"], sch["clock_mark_s"]),
        auditor_choice="score a rule read off the documented schedule beside every leaderboard prediction set",
        confirmed_by="schedule rule, no labels or sensors: F1 {:.4f} on all test rows, {:.4f} on the common rows (best "
                     "leaderboard entry {:.4f}); best tuned sensor classifier {:.4f}".format(
            sr_["schedule_rule_pooled_f1"], sr_["schedule_rule_common_rows_f1"], max(cr["pooled_f1"].values()),
            max(v["pooled_f1"] for k, v in st["results"].items() if k.startswith("sensors_windowed|"))),
        outcome="design artifact",
        evidence={"schedule_rule_f1": sr_["schedule_rule_pooled_f1"], "clock_rule_f1": sp["pooled_f1_clock_loeo"],
                  "clock_rule_f1_common_rows": cr["clock_rule_pooled_f1"],
                  "best_published_common_rows": max(cr["pooled_f1"].values())}))
    t2 = sc["t2_anomaly_free"]["600-1020s"]["alarm_rate"]
    out.append(Finding(
        benchmark="SKAB", finding="two temperature channels encode elapsed time through drift",
        flagged_by="elapsed time regressed on the standardized channels, R2 {:.2f}".format(
            sc["elapsed_from_sensors_normal_rows"]["standardized_on_first_400_rows"]["elapsed_r2"]),
        auditor_choice="fit the leaderboard's detector on the anomaly-free recording",
        confirmed_by="T2 alarm rate {:.1%} inside the scheduled window with no anomaly".format(t2),
        outcome="observation",
        evidence={"elapsed_r2": sc["elapsed_from_sensors_normal_rows"]["standardized_on_first_400_rows"]["elapsed_r2"],
                  "anomaly_free_t2_window_alarm_rate": t2}))
    # ---------------------------------------------------------------- Tennessee Eastman
    ex = tp["exact_duplicates"]
    out.append(Finding(
        benchmark="Tennessee Eastman", finding="pre-onset rows of faulty runs are exact copies of fault-free rows",
        flagged_by="row fingerprints ({:.4f} of test rows in inputs with conflicting labels)".format(
            ex["row_share_in_conflicting_inputs"]),
        auditor_choice="report the per-sample bound and construct the best detector",
        confirmed_by="binary F1 bound for deterministic per-sample detectors {}; best constructed detector "
                     "(threshold in sample) {:.5f} against flag-every-row {:.5f}".format(
            up(td["testing"]["fingerprint_binary_bound"]["binary_f1_bound_any_per_sample_function"]),
            ts["testing"]["detector_with_this_score"]["binary_f1"], tp["ceiling_design_only"]["binary_f1_flag_every_row"]),
        outcome="design artifact",
        evidence={"conflicting_share": ex["row_share_in_conflicting_inputs"],
                  "startup_auc": ts["testing"]["auc_after_startup_vs_after_onset"]}))
    # ---------------------------------------------------------------- CWRU
    nn = cd["normal_resampled_to_12k"]["nearest_neighbours"]["share_nearest_same_recording"]
    nn = int(nn * 1000) / 1000  # rounded down, as the macro in the text
    out.append(Finding(
        benchmark="CWRU", finding="each class is one physical bearing, so the label is the bearing's identity",
        flagged_by="label granularity ({} of {} classes backed by one bearing)".format(
            len(cw["label_by_bearing"]["labels_with_single_group"]), len(cw["windows_per_class"])),
        auditor_choice="check whether each window lies closest to its own recording",
        confirmed_by="nearest window from the same recording for {:.1%} of windows".format(nn),
        outcome="documented", evidence={"nearest_same_recording": nn}))
    rs, nat = cp["resampled_to_12k"]["log_band_power"], cp["native_rate"]["log_band_power"]
    out.append(Finding(
        benchmark="CWRU", finding="normal recordings come through the 48 kHz acquisition path",
        flagged_by="documented sampling rate of the normal recordings (48 kHz)",
        auditor_choice="hold the fault fixed and compare the two acquisition paths, then score the normal recordings",
        confirmed_by="path AUC on fault recordings {:.3f} after resampling; normal windows placed on the 48 kHz side: "
                     "{:.1%} after resampling, {:.1%} at the stored rate".format(
                         rs["path_auc_fault_recordings"], rs["normal_windows_scored_48k_share"],
                         nat["normal_windows_scored_48k_share"]),
        outcome=("partial" if nat["normal_windows_scored_48k_share"] > 0.5 > rs["normal_windows_scored_48k_share"]
                 else "design artifact" if rs["normal_windows_scored_48k_share"] > 0.5 else "no artifact found"),
        evidence={"path_auc": rs["path_auc_fault_recordings"], "normal_48k_share_resampled": rs["normal_windows_scored_48k_share"],
                  "normal_48k_share_native": nat["normal_windows_scored_48k_share"]}))
    # ---------------------------------------------------------------- voraus-AD
    a = vs["measured_channels"]
    out.append(Finding(
        benchmark="voraus-AD", finding="the setting value alone separates anomalous from normal samples",
        flagged_by="oracle sweep over setting values, F1 {:.4f}".format(vm["setting_oracle_f1"]),
        auditor_choice="test whether the channels identify the setting among normal samples",
        confirmed_by="balanced accuracy {:.3f} on measured channels (chance {:.3f}, null max {:.3f}, {}); the {} "
                     "settings lie in {} blocks of sample ids, so setting and session cannot be told apart".format(
            a["balanced_accuracy"], vs["chance_balanced_accuracy"], a["null_balanced_accuracy_max"],
            p_text(a["p_balanced_accuracy"], vs["n_permutations"]),
            WORDS[len(vs["samples_per_setting"])], WORDS[vs["setting_blocks_along_sample_id"]]),
        outcome="partial" if a["p_balanced_accuracy"] < 0.05 else "no artifact found",
        evidence={"balanced_accuracy": a["balanced_accuracy"], "p": a["p_balanced_accuracy"],
                  "setting_blocks_along_sample_id": vs["setting_blocks_along_sample_id"]}))
    # ---------------------------------------------------------------- SHAD
    sw, fd = sh["oracle_sweep"], sh["first_diagnostic"]
    # confirmation tests of the label rules (scripts/shad_paired_test.py)
    spt = load("shad_paired_test.json")
    rr = spt["rules"]
    assert rr["scenario_x_elapsed_time"]["p_holm"] < 1e-3
    out.append(Finding(
        benchmark="SHAD", finding="elapsed time and scenario predict the label a little; onsets spread over the series",
        flagged_by="out-of-group sweep: F1 {:.3f} (elapsed time), {:.3f} (scenario), {:.3f} (both), flag-every-row "
                   "{:.3f}".format(
            sw["elapsed_time"]["out_of_group_f1"], sw["scenario"]["out_of_group_f1"],
            sw["scenario_x_elapsed_time"]["out_of_group_f1"], sw["flag_every_row_f1"]),
        auditor_choice="corrected t-test of each cue rule against flag-every-row ({} x {}-fold by series, "
                       "Holm)".format(WORDS[spt["n_repeats"]], WORDS[spt["n_splits"]]),
        confirmed_by="gain {:.3f} for elapsed time (Holm p {:.3f}) and {:.3f} for both (p < 0.001), confirmed; "
                     "scenario {:.3f} (p {:.2f}), not; rules stay at F1 {:.3f} or below".format(
            rr["elapsed_time"]["corrected_t"]["mean_diff"], rr["elapsed_time"]["p_holm"],
            rr["scenario_x_elapsed_time"]["corrected_t"]["mean_diff"], rr["scenario"]["corrected_t"]["mean_diff"],
            rr["scenario"]["p_holm"], sw["scenario_x_elapsed_time"]["out_of_group_f1"]),
        outcome="partial" if rr["elapsed_time"]["confirmed"] or rr["scenario_x_elapsed_time"]["confirmed"]
        else "none confirmed",
        evidence={"elapsed_time_gain": rr["elapsed_time"]["corrected_t"]["mean_diff"],
                  "elapsed_time_p_holm": rr["elapsed_time"]["p_holm"],
                  "both_gain": rr["scenario_x_elapsed_time"]["corrected_t"]["mean_diff"],
                  "both_p_holm": rr["scenario_x_elapsed_time"]["p_holm"], "flag_all_f1": sw["flag_every_row_f1"]}))
    e = sh["event_free"]
    ss = sh["sessions"]
    out.append(Finding(
        benchmark="SHAD", finding="nominal (training) series differ from failure (test) series before any failure starts",
        flagged_by="default candidate cue: the recording session (the protocol trains on nominal series and tests on "
                   "failure series)",
        auditor_choice="event-free-row test on the first {} minutes; recording dates; repeat within "
                       "March-April".format(e["minutes"][1] + 1),
        confirmed_by="AUC {:.3f} ({}); {} of {} nominal series recorded after every failure series; within "
                     "March-April AUC {:.3f} ({}), not with a linear model ({})".format(
            e["auc"], p_text(e["p_value"], e["n_permutations"]), ss["nominal_series_after_may"], sh["nominal_series"],
            sh["event_free_march_april"]["auc"],
            p_text(sh["event_free_march_april"]["p_value"], sh["event_free_march_april"]["n_permutations"]),
            p_text(pf_["shad_first_30_minutes_march_april"]["p_value"],
                   pf_["shad_first_30_minutes_march_april"]["n_permutations"])),
        outcome="partial",
        evidence={"auc": e["auc"], "auc_march_april": sh["event_free_march_april"]["auc"]}))
    return out


if __name__ == "__main__":
    fs = main()
    (ROOT / "results" / "audit_findings.json").write_text(json.dumps([f.to_dict() for f in fs], indent=1) + "\n")
    findings_table(fs).drop(columns=["evidence"]).to_csv(ROOT / "results" / "audit_findings.csv", index=False)
    for f in fs:
        print(f"{f.benchmark}: {f.outcome} - {f.confirmed_by}")
