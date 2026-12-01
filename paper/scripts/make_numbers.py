"""Write numbers.tex and the tables in generated/ from the committed results.

Every number in the paper comes from a macro in numbers.tex. Numbers computed by this paper
are read from label-audit/results; numbers quoted from other work (the SKAB leaderboard, the
descriptor, Kapoor and Narayanan, Huang and Yang, Wheat et al.) are in CITED below, each with its source.

Usage (from the paper folder):
    python -I scripts/make_numbers.py <label-audit repository folder> generated/skab_schedule.json

Output: numbers.tex, generated/*.tex
"""
import json
import os
import sys

import pandas as pd

WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven",
         8: "eight", 9: "nine", 10: "ten"}

# Quoted numbers, not computed by this paper. Each source is noted beside it.
CITED = {
    # Kapoor and Narayanan 2023, Patterns: number of leakage types and of questions in the model info sheet
    "kapoorTypes": "eight",
    "kapoorQuestions": "21",
    # Huang and Yang 2026, arXiv 2609.02140: number of benchmark entries and range of balanced-accuracy ceilings
    "huangEntries": "14",
    "huangCeilLow": "0.56",
    "huangCeilHigh": "0.76",
    # Aggul 2026, Data 11(7):165: dataset design and published baseline
    "iotColumns": "38",
    "iotRateHz": "2",
    "iotScenarios": "ten",
    "iotRunsPerScenario": "ten",
    "iotRunSeconds": "300",
    "iotWarmupSeconds": "30",
    "iotBaselineRsq": "0.8406",
    "iotBaselineMacroFone": "0.9267",
    # Aggul 2026, baseline section: Random Forest, the last two runs of each scenario held out as
    # the test set (96,000 training rows, 24,000 test rows); binary anomaly: every metric 1.000
    "iotBaselineBinaryFone": "1.000",
    "iotBaselineHeldOutRuns": "two",
    "iotBaselineTrainRows": "96{,}000",
    "iotBaselineTestRows": "24{,}000",
    "iotBaselineAccuracy": "0.9286",
    "iotBaselineMAE": "0.0531",
    "iotBaselineMSE": "0.0081",
    # Schmidt 2026, README of the repository patrickresearch/anomaly_detection_sensor (commit 6b3ba9c): F1 of
    # an always-on alarm on SKAB
    "schmidtFlagAll": "0.70",
    # Wheat et al. 2024, IEEE Access 12:169879-169895, abstract: earlier works that use the Paderborn bearing
    # dataset, those identified as likely affected by leakage between training and test data, and those
    # that properly address it
    "wheatWorks": "55",
    "wheatAffected": "10",
    "wheatAddressed": "six",
}
# SKAB outlier-detection leaderboard (README of the repository waico/SKAB, test set), read 16/11/2026
SKAB_LEADERBOARD = {
    "ConvAE": 0.78, "MSET": 0.78, "TsqQ": 0.76, "LSTMAE": 0.74, "Tsq": 0.66,
    "LSTMVAE": 0.56, "VanillaLSTM": 0.54, "VanillaAE": 0.39, "MSCRED": 0.36, "IForest": 0.29,
}

MODEL_NAMES = {
    "LogisticRegression": "Logistic regression", "LinearRegression": "Linear regression",
    "Ridge": "Ridge regression", "RandomForest": "Random forest", "XGBoost": "XGBoost",
    "LightGBM": "LightGBM", "KNN": "$k$-nearest neighbours",
}


def f(x, d=4):
    return f"{x:.{d}f}"


def up(x, d=4):
    """Round up: for ceilings, so that 'does not exceed x' stays true after rounding."""
    import math
    return f"{math.ceil(x * 10 ** d - 1e-9) / 10 ** d:.{d}f}"


def down_pct(x, d=1):
    """Round down, as a percentage: for sentences 'at least x%'."""
    import math
    return f"{math.floor(100 * x * 10 ** d + 1e-9) / 10 ** d:.{d}f}\\%"


def signed(x, d=4):
    return f"{x:+.{d}f}".replace("-", "$-$").replace("+", "$+$")


def pct(x, d=2):
    return f"{100 * x:.{d}f}\\%"


def thousands(x):
    return f"{int(round(x)):,}".replace(",", "{,}")


def word(n):
    return WORDS.get(int(n), str(int(n)))


def pval(p):
    if p < 1e-3:
        m, e = f"{p:.1e}".split("e")
        return f"\\ensuremath{{{m}\\times 10^{{{int(e)}}}}}"
    if p < 0.01:
        return f"{p:.4f}"
    return f"{p:.3f}"


def p_bound(p, up):
    """Round p for a sentence 'p <= x' (up=True, round up) or 'p >= x' (up=False, round down),
    to 2 significant digits, so that the sentence stays true after rounding."""
    import math
    e = math.floor(math.log10(p))
    step = 10 ** (e - 1)
    v = (math.ceil(p / step - 1e-12) if up else math.floor(p / step + 1e-12)) * step
    d = max(0, -(e - 1))
    return f"{v:.{d}f}"


def compute(audit, schedule_path):
    """Return (macros, tables); writes no file. scripts/summarize.py of the repository calls it too."""
    res = os.path.join(audit, "results")
    load = lambda name: json.load(open(os.path.join(res, name)))
    m = {}
    tables = {}

    # ------------------------------------------------------------------ Tennessee Eastman
    tep = load("tep.json")["splits"]
    te, tr = tep["testing"], tep["training"]
    labels = te["label_by_run"]["groups_per_label"]
    n_cond = len(labels)
    runs = labels["0"]
    n_test, n_train = te["onset_check"]["n_samples"], tr["onset_check"]["n_samples"]
    on_test, on_train = te["onset_check"]["onset_sample_documented"], tr["onset_check"]["onset_sample_documented"]
    m.update(
        teFaults=str(n_cond - 1), teConditions=str(n_cond), teRuns=str(runs),
        teTrainSamples=str(n_train), teTestSamples=str(n_test),
        teTrainOnset=str(on_train), teTestOnset=str(on_test),
        teTestRows=thousands(te["n_rows"]), teTrainRows=thousands(tr["n_rows"]),
        tePreOnsetFaultyRows=thousands((n_cond - 1) * runs * on_test),
        teFaultFreeRows=thousands(runs * n_test),
        tePreOnsetCopyShare=pct(n_cond * runs * on_test / te["n_rows"]),
        teConflictShare=pct(te["exact_duplicates"]["row_share_in_conflicting_inputs"]),
        teConflictShareTrain=pct(tr["exact_duplicates"]["row_share_in_conflicting_inputs"]),
        teAccCeilExact=up(te["exact_duplicates"]["accuracy_ceiling_from_duplicates_alone"]),
        teAccCeilExactTrain=up(tr["exact_duplicates"]["accuracy_ceiling_from_duplicates_alone"]),
        teAccCeilTest=up(te["ceiling_design_only"]["multiclass_accuracy_ceiling"]),
        teAccCeilTrain=up(tr["ceiling_design_only"]["multiclass_accuracy_ceiling"]),
        teFlagAllFone=f(te["ceiling_design_only"]["binary_f1_flag_every_row"]),
        teBinaryCeilTest=f(te["ceiling_design_only"]["binary_f1_ceiling"]),
        teBinaryCeilTrain=f(tr["ceiling_design_only"]["binary_f1_ceiling"]),
        tePostOnsetIdentShare=pct(te["onset_check"]["share_post_onset_faulty_rows_identical_to_fault_free_row"]),
        tePostOnsetIdentShareTrain=pct(tr["onset_check"]["share_post_onset_faulty_rows_identical_to_fault_free_row"]),
        tePreOnsetToFaultFreeRatio=f((n_cond - 1) * on_test / n_test, 1),
        teVariables=str(te["onset_check"]["n_variables"]),
    )
    # More detail (scripts/tep_details.py): conflicts after onset, binary fingerprint ceiling, start-up transient
    td = load("tep_details.json")
    tdt, tdr = td["testing"], td["training"]
    assert abs(tdt["post_onset_conflicts"]["share_post_onset_identical"]
               - te["onset_check"]["share_post_onset_faulty_rows_identical_to_fault_free_row"]) < 1e-12
    kt = pd.DataFrame(tdt["post_onset_conflicts"]["by_samples_since_onset"]).set_index("samples_since_onset").identical_share
    kr = pd.DataFrame(tdr["post_onset_conflicts"]["by_samples_since_onset"]).set_index("samples_since_onset").identical_share
    pf = pd.DataFrame(tdt["post_onset_conflicts"]["per_fault"]).set_index("fault")
    pf = pf[pf.identical_rows > 0]
    m.update(
        tePostOnsetFaultsWithCopies=word(tdt["post_onset_conflicts"]["faults_with_identical_rows"]),
        tePostOnsetFaultList=", ".join(str(i) for i in pf.index[:-1]) + " and " + str(pf.index[-1]),
        tePostOnsetFirstShare=pct(kt.loc[1], 1), tePostOnsetTenthShare=pct(kt.loc[10], 1),
        tePostOnsetFirstShareTrain=pct(kr.loc[1], 1),
        tePostOnsetLatest=str(tdt["post_onset_conflicts"]["max_samples_since_onset_identical"]),
        tePostOnsetLatestTrain=str(tdr["post_onset_conflicts"]["max_samples_since_onset_identical"]),
        tePostOnsetStretchShare=down_pct(tdt["post_onset_conflicts"]["share_identical_rows_in_stretch_after_onset"], 2),
        tePostOnsetTopFault=str(pf.identical_share.idxmax()), tePostOnsetTopShare=pct(pf.identical_share.max(), 2),
        tePostOnsetTopStretch=f"{pf.loc[pf.identical_share.idxmax(), 'stretch_median']:.0f}",
        teFingerprintBinaryTest=up(tdt["fingerprint_binary_bound"]["binary_f1_bound_any_per_sample_function"]),
        teFingerprintBinaryTrain=up(tdr["fingerprint_binary_bound"]["binary_f1_bound_any_per_sample_function"]),
        teTransientAucTest=f(tdt["transient"]["auc_early_vs_late"], 3),
        teTransientAucTrain=f(tdr["transient"]["auc_early_vs_late"], 3),
        teTransientFirstTenAucTest=f(tdt["transient"]["auc_first_10_vs_late"], 3),
        teTransientFirstTenAucTrain=f(tdr["transient"]["auc_first_10_vs_late"], 3),
        teTransientDetTest=f(tdt["transient_detector"]["binary_f1"], 5),
        teTwoStateTest=f(tdt["transient_detector"]["two_state_value"], 5),
        teTransientDetTrain=f(tdr["transient_detector"]["binary_f1"]),
        teTwoStateTrain=f(tdr["transient_detector"]["two_state_value"]),
        teTransientFirstN=str(tdt["transient"]["first_samples"]),
        teCausalAccTest=up(tdt["causal_bound"]["accuracy_bound_causal"]),
        teTightenGap=f(te["ceiling_design_only"]["multiclass_accuracy_ceiling"] - tdt["causal_bound"]["accuracy_bound_causal"]),
        teCausalAccTrain=up(tdr["causal_bound"]["accuracy_bound_causal"]),
        teStoredDigits=word(max(v["max_significant_digits"] for v in td["stored_precision"].values())),
    )
    # Table 7 note: the causal ceiling exceeds the row-local one by less than 1e-5 before rounding
    for _sp, _det in ((te, tdt), (tr, tdr)):
        _gap = _det["causal_bound"]["accuracy_bound_causal"] - _sp["exact_duplicates"]["accuracy_ceiling_from_duplicates_alone"]
        assert 0 <= _gap < 1e-5, _gap
    assert abs(tdt["transient_detector"]["two_state_value"] - te["ceiling_design_only"]["binary_f1_ceiling"]) < 1e-12
    assert abs(tdr["transient_detector"]["two_state_value"] - tr["ceiling_design_only"]["binary_f1_ceiling"]) < 1e-12
    no_shift = [str(r["fault"]) for r in te["onset_check"]["per_fault"] if not r["shift_detected"]]
    m["teNoShiftFaults"] = " and ".join(no_shift)
    # Values of Coelho et al. (2026), recomputed from the same design; the paper cites them
    m.update(
        coelhoRecallNum=str(n_test - on_test), coelhoRecallDen=str(n_test),
        coelhoRecallTest=f(te["per_fault_recall_ceiling"]),
        coelhoRecallDevNum=str(n_train - on_train), coelhoRecallDevDen=str(n_train),
        coelhoRecallDev=f(tr["per_fault_recall_ceiling"], 2),
        coelhoGainBound=f(te["ceiling_design_only"]["row_share_label_faulty_but_state_fault_free"]),
    )
    rows = []
    for name, part, det in (("Training", tr, tdr), ("Test", te, tdt)):
        oc, ed, cd = part["onset_check"], part["exact_duplicates"], part["ceiling_design_only"]
        rows.append(f"{name} & {thousands(part['n_rows'])} & {oc['n_samples']} & {oc['onset_sample_documented']} & "
                    f"{pct(ed['row_share_in_conflicting_inputs'])} & {up(ed['accuracy_ceiling_from_duplicates_alone'])} & "
                    f"{up(cd['multiclass_accuracy_ceiling'])} & {f(cd['binary_f1_ceiling'])} & "
                    f"{up(det['fingerprint_binary_bound']['binary_f1_bound_any_per_sample_function'])} & "
                    f"{f(cd['binary_f1_flag_every_row'])} \\\\")
    tables["tep_details"] = "\n".join([
        "\\begin{tabular}{lrrrrrrrrr}", "\\toprule",
        "Partition & Rows & \\shortstack{Samples\\\\per run} & \\shortstack{Onset\\\\after} & \\shortstack{Rows in\\\\conflicting sets} & "
        "\\shortstack{Fingerprint\\\\bound} & \\shortstack{Onset\\\\bound} & \\shortstack{Two-state\\\\binary F1} & "
        "\\shortstack{Fingerprint\\\\binary bound} & \\shortstack{Flag\\\\all} \\\\",
        "\\midrule", *rows, "\\bottomrule", "\\end{tabular}"])

    # ------------------------------------------------------------------ SKAB
    sk = load("skab.json")
    sp = load("skab_paired_test.json")
    sch = json.load(open(schedule_path))
    assert sk["anomaly_onset_s"]["n_experiments_onset_within_2s_of_600"] == sch["onset_near_mark"]
    assert abs(sk["f1_flag_every_test_row"] - sch["flag_all_f1"]) < 1e-9
    loeo = [r["leave_one_experiment_out_f1"] for r in sk["clock_oracle_test_rows"]]
    widths = [r["bin_width_s"] for r in sk["clock_oracle_test_rows"]]
    m.update(
        skabExperiments=str(sk["n_experiments"]), skabExperimentsMinusOne=str(sk["n_experiments"] - 1),
        skabSensors=word(sch["n_sensors"]), skabTrainRows=str(sch["train_rows"]),
        skabOnsetNearMark=str(sch["onset_near_mark"]), skabClockMark=f"{sch['clock_mark_s']:.0f}",
        skabTol=f"{sch['tolerance_s']:.0f}", skabEndMode=thousands(sch["end_mode_s"]),
        skabEndNearMode=str(sch["end_near_mode"]), skabEarlyOnsetRow=str(sch["onset_inside_train_rows"][0]),
        skabFlagAllFone=f(sk["f1_flag_every_test_row"]),
        skabClockRuleFone=f(sp["pooled_f1_clock_loeo"]), skabClockBin=str(sp["bin_width_s"]),
        skabClockBinMin=str(min(widths)), skabClockBinMax=str(max(widths)),
        skabClockBinsTested=", ".join(str(w) for w in widths[:-1]) + f" and {widths[-1]}",
        skabTestAnomalyShare=pct(sk["test_anomaly_share"], 0),
        skabClockRuleMin=f(min(loeo)), skabClockRuleMax=f(max(loeo)),
        skabPairedDiff=f(sp["clock_vs_flag_every_row_corrected_t"]["mean_diff"], 3),
        skabPairedLow=f(sp["clock_vs_flag_every_row_corrected_t"]["ci95_low"], 3),
        skabPairedHigh=f(sp["clock_vs_flag_every_row_corrected_t"]["ci95_high"], 3),
        skabPairedP=pval(sp["clock_vs_flag_every_row_corrected_t"]["p"]),
        # the corrected t-test is approximate: report only p < 0.001, no further digits
        pSmall="0.001",
        skabBootLow=f(sp["pooled_f1_clock_bootstrap_95"][0], 3),
        skabBootHigh=f(sp["pooled_f1_clock_bootstrap_95"][1], 3),
    )
    assert sp["clock_vs_flag_every_row_corrected_t"]["p"] < 1e-3
    # Sweep over all bin widths and paired comparison with the published predictions (scripts/skab_published_predictions.py)
    pp = load("skab_published_predictions.json")
    bw = pp["bin_width_sweep"]
    assert abs(pp["clock_rule_f1_10s"] - sp["pooled_f1_clock_loeo"]) < 1e-12
    m.update(skabSweepMin=f(bw["min_f1"]), skabSweepMinWidth=str(bw["min_width_s"]),
             skabSweepMax=f(bw["max_f1"]), skabSweepMaxWidth=str(bw["max_width_s"]),
             skabSweepMedian=f(bw["median_f1"], 3), skabSweepWidthsBelowBest=str(bw["widths_below_leaderboard_best"]))
    pub = pp["published_predictions"]
    m.update(skabPredConvAE=f(pub["Conv_AE"]["pooled_f1"]), skabPredMSET=f(pub["MSET"]["pooled_f1"]),
             skabPredMSCREDRows=thousands(pub["MSCRED"]["rows_predicted"]),
             skabPredVanillaLSTMRows=thousands(pub["Vanilla_LSTM"]["rows_predicted"]),
             skabPredSets=word(len(pub)), skabTestRows=thousands(pp["test_rows"]))
    for key, name in (("ConvAE", "Conv-AE"), ("MSET", "MSET")):
        t = pp["paired_with_published"][name]
        m.update({f"skabVs{key}Diff": f(t["mean_diff"], 3), f"skabVs{key}Low": f(t["ci95_low"], 3),
                  f"skabVs{key}High": f(t["ci95_high"], 3), f"skabVs{key}P": pval(t["p"]),
                  f"skabVs{key}WilcoxonP": pval(t["wilcoxon_p"]), f"skabVs{key}Wins": str(t["rule_wins"])})
    fa = pp["paired_with_published"]["flag every row"]
    assert abs(fa["p"] - sp["clock_vs_flag_every_row_corrected_t"]["p"]) < 1e-15
    m.update(skabPredOnLeaderboard=word(pp["leaderboard_entries_with_predictions"]),
             skabVsFlagAllWilcoxonP=pval(fa["wilcoxon_p"]), skabVsFlagAllWins=str(fa["rule_wins"]))
    dr = pp["drift_alarm_rate_normal_rows"]
    m.update(skabDriftNormalInside=str(dr["MSET"]["normal_rows_inside"]),
             skabDriftMSETIn=pct(dr["MSET"]["alarm_rate_inside"], 1), skabDriftMSETOut=pct(dr["MSET"]["alarm_rate_outside"], 1),
             skabDriftConvAEIn=pct(dr["Conv_AE"]["alarm_rate_inside"], 1), skabDriftConvAEOut=pct(dr["Conv_AE"]["alarm_rate_outside"], 1))

    best = max(SKAB_LEADERBOARD.values())
    assert abs(best - sk["leaderboard_best_f1"]) < 1e-9
    m.update(skabEntries=str(len(SKAB_LEADERBOARD)), skabBestPublished=f"{best:.2f}",
             skabBelowFlagAll=word(sum(v < sk["f1_flag_every_test_row"] for v in SKAB_LEADERBOARD.values())))
    # The LSTM-VAE entry is from the earlier leaderboard (scored training and test rows), not under the same protocol
    comparable = {k: v for k, v in SKAB_LEADERBOARD.items() if k != "LSTMVAE"}
    assert len(comparable) == len(SKAB_LEADERBOARD) - 1
    m.update(skabEntriesComparable=word(len(comparable)),
             skabBelowFlagAllComparable=word(sum(v < sk["f1_flag_every_test_row"] for v in comparable.values())))
    m.update({f"skabLb{k}": f"{v:.2f}" for k, v in SKAB_LEADERBOARD.items()})

    # Sensor channels that carry the clock, false alarms by segment, rescoring on the common rows (scripts/skab_sensor_clock.py)
    sc = load("skab_sensor_clock.json")
    rho, rho_af = sc["spearman_with_elapsed_normal_rows"], sc["spearman_with_elapsed_anomaly_free"]
    el = sc["elapsed_from_sensors_normal_rows"]
    m.update(skabClockExperiments=str(sc["n_experiments"]),
             skabRhoThermoMedian=signed(rho["Thermocouple"]["median"], 2),
             skabRhoThermoExps=str(rho["Thermocouple"]["experiments_abs_above_0.5"]),
             skabRhoTempExps=str(rho["Temperature"]["experiments_abs_above_0.5"]),
             skabRhoOtherExpsMax=str(max(v["experiments_abs_above_0.5"] for k, v in rho.items()
                                         if k not in ("Thermocouple", "Temperature"))),
             skabRhoThermoFree=signed(rho_af["Thermocouple"], 3), skabRhoTempFree=signed(rho_af["Temperature"], 2),
             skabElapsedRtwo=f(el["standardized_on_first_400_rows"]["elapsed_r2"], 2),
             skabElapsedRtwoThermo=f(el["thermocouple_standardized"]["elapsed_r2"], 2),
             skabElapsedRtwoNoTemp=f(el["without_temperatures_standardized"]["elapsed_r2"], 3),
             skabElapsedRtwoRaw=signed(el["raw"]["elapsed_r2"], 2),
             skabWindowAucStd=f(el["standardized_on_first_400_rows"]["inside_window_auc"], 2),
             skabWindowAucRaw=f(el["raw"]["inside_window_auc"], 2),
             skabWindowAucNoTemp=f(el["without_temperatures_standardized"]["inside_window_auc"], 2),
             skabNormalRows=thousands(el["normal_rows"]), skabNormalRowsInside=str(el["normal_rows_inside_window"]))
    names = {"0-400s": "Early", "400-600s": "Pre", "600-1020s": "Window", "1020-1200s": "Post", "1200-ends": "Late"}
    for seg, key in names.items():
        a, e = sc["t2_anomaly_free"][seg], sc["t2_experiments_normal_rows"][seg]
        m.update({f"skabFreeTtwo{key}": pct(a["alarm_rate"], 1), f"skabExpTtwo{key}": pct(e["alarm_rate"], 1),
                  f"skabExpTtwo{key}Rows": thousands(e["rows"])})
    sup = sc["supervised_sensors_loeo_test_rows"]
    m.update(skabSupRaw=f(sup["raw"]["pooled_f1"]), skabSupStd=f(sup["standardized_on_first_400_rows"]["pooled_f1"]),
             skabSupNoTemp=f(sup["without_temperatures_standardized"]["pooled_f1"]),
             skabSupMax=f(max(v["pooled_f1"] for v in sup.values())))
    seg_key = {"before_600s": "Before", "inside_600_1020s": "Inside", "after_1020s": "After"}
    for name, key in (("MSET", "MSET"), ("Conv_AE", "ConvAE")):
        fa = sc["published_false_alarms_normal_test_rows"][name]
        for seg, sk_ in seg_key.items():
            m.update({f"skabFa{key}{sk_}": thousands(fa[seg]["false_alarms"]),
                      f"skabFa{key}{sk_}Rows": thousands(fa[seg]["normal_rows"]),
                      f"skabFa{key}{sk_}Rate": pct(fa[seg]["false_alarms"] / fa[seg]["normal_rows"], 0)})
        bins = fa["after_label_end_by_seconds"]
        m.update({f"skabFa{key}EndFirst": pct(bins["(0, 10]"]["alarm_rate"], 0),
                  f"skabFa{key}EndLast": pct(bins["(120, 400]"]["alarm_rate"], 0)})
    m.update(skabFaConvAEEndSixty=pct(sc["published_false_alarms_normal_test_rows"]["Conv_AE"]
                                      ["after_label_end_by_seconds"]["(30, 60]"]["alarm_rate"], 0),
             skabConvAETailRows=str(sc["conv_ae_unflagged_tail_rows"]["min"]))
    assert sc["conv_ae_unflagged_tail_rows"]["min"] == sc["conv_ae_unflagged_tail_rows"]["median"]
    cr = sc["published_common_rows"]
    m.update(skabCommonRows=thousands(cr["rows"]), skabCommonClock=f(cr["clock_rule_pooled_f1"]),
             skabCommonSupRaw=f(cr["supervised_sensors_raw_pooled_f1"]),
             skabCommonBest=f(max(cr["pooled_f1"].values())))
    label = {"ConvAE": "Conv-AE", "MSET": "MSET", "TsqQ": "T$^2$ + Q", "LSTMAE": "LSTM-AE", "Tsq": "T$^2$",
             "VanillaLSTM": "Vanilla LSTM", "VanillaAE": "Vanilla AE", "MSCRED": "MSCRED", "IForest": "Isolation Forest"}
    # Table 2: the leaderboard protocol (all test rows) and the rows that every published prediction set covers
    sup_all = sc["supervised_sensors_loeo_test_rows"]["raw"]["pooled_f1"]
    _nc = load("skab_nested_controls.json")
    # Table 2 uses the classifiers tuned inside each fold (scripts/skab_supervised_tuned.py); the untuned one is in the appendix
    _tr = load("skab_supervised_tuned.json")["results"]
    _tuned_sens = max(v["pooled_f1"] for k, v in _tr.items() if k.startswith("sensors_windowed|"))
    _tuned_time = max(v["pooled_f1"] for k, v in _tr.items() if k.startswith("sensors_windowed_plus_time|"))
    # Rule read off the documented schedule: no labels, no sensors, no fit (scripts/skab_schedule_rule.py)
    sr_ = load("skab_schedule_rule.json")
    assert sr_["common_rows"] == cr["rows"] and sr_["test_rows"] == pp["test_rows"]
    assert abs(sr_["flag_every_row_pooled_f1"] - sk["f1_flag_every_test_row"]) < 1e-12
    assert abs(sr_["nested_rule_pooled_f1"] - _nc["nested"]["pooled_f1"]) < 1e-12
    s_lo, s_hi = (v / 60 for v in sr_["schedule_window_s"])
    assert s_lo == int(s_lo) and s_hi == int(s_hi)
    m.update(skabScheduleStartMin=f"{s_lo:.0f}", skabScheduleEndMin=f"{s_hi:.0f}",
             skabScheduleFone=f(sr_["schedule_rule_pooled_f1"]),
             skabScheduleCommonFone=f(sr_["schedule_rule_common_rows_f1"]))
    entries = [(f"Documented-schedule rule, minutes {s_lo:.0f} to {s_hi:.0f} (ours)", "no", "no",
                sr_["schedule_rule_pooled_f1"], f(sr_["schedule_rule_pooled_f1"]), f(sr_["schedule_rule_common_rows_f1"])),
               ("Elapsed-time rule, width chosen in each fold (ours)", "no", "yes",
                _nc["nested"]["pooled_f1"], f(_nc["nested"]["pooled_f1"]), "--"),
               ("Elapsed-time rule, 10 s bins (ours)", "no", "yes",
                sp["pooled_f1_clock_loeo"], f(sp["pooled_f1_clock_loeo"]), f(cr["clock_rule_pooled_f1"])),
               ("Tuned classifier on the sensors and elapsed time (ours)", "yes", "yes",
                _tuned_time, f(_tuned_time), "--"),
               ("Tuned classifier on the sensors (ours)", "yes", "yes",
                _tuned_sens, f(_tuned_sens), "--"),
               ("Flag every test row", "no", "no",
                sk["f1_flag_every_test_row"], f(sk["f1_flag_every_test_row"]), "--")]
    label["LSTMVAE"] = "LSTM-VAE"
    for k, v in SKAB_LEADERBOARD.items():
        entries.append((label[k], "yes", "no", v, f"{v:.2f}",
                        f(cr["pooled_f1"][k]) if k in cr["pooled_f1"] else "--"))
    assert set(cr["pooled_f1"]) == set(SKAB_LEADERBOARD) - {"LSTMVAE"}
    entries.sort(key=lambda e: (-e[3], -(float(e[5]) if e[5] != "--" else 0)))
    ct = ["\\begin{tabular}{lcccc}", "\\toprule",
          "Rule or detector & Sensors & Labels & All test rows & Common rows \\\\", "\\midrule"]
    ct += [f"{e[0]} & {e[1]} & {e[2]} & {e[4]} & {e[5]} \\\\" for e in entries]
    tables["skab_common_rows"] = "\n".join(ct + ["\\bottomrule", "\\end{tabular}"])

    # TEP: after start-up, can samples before onset still be told from those after onset (scripts/tep_startup.py)
    ts = load("tep_startup.json")
    for split, key in (("training", "Train"), ("testing", "Test")):
        r = ts[split]
        m.update({f"tepStartup{key}Auc": f(r["auc_after_startup_vs_after_onset"], 3),
                  f"tepStartup{key}NullMax": f(r["null_auc"]["max"], 3),
                  f"tepStartup{key}NullMean": f(r["null_auc"]["mean"], 3),
                  f"tepStartup{key}P": f(r["null_auc"]["p"], 3),
                  f"tepStartup{key}DetFone": f(r["detector_with_this_score"]["binary_f1"], 5),
                  f"tepStartup{key}TwoState": f(r["detector_with_this_score"]["two_state_value"], 5),
                  f"tepStartup{key}Gain": f(r["detector_with_this_score"]["binary_f1"]
                                            - r["detector_with_this_score"]["two_state_value"], 5),
                  f"tepStartup{key}PreCells": thousands(r["cells"]["pre_onset_cells"]),
                  f"tepStartup{key}PostCells": thousands(r["cells"]["post_onset_normal_cells"]),
                  f"tepStartup{key}FaultyRows": thousands(r["cells"]["faulty_post_onset_rows_in_one_cell"]),
                  f"tepStartup{key}LastEarly": str(r["onset"])})
        assert r["null_auc"]["p"] == 1 / (1 + ts["null_draws"])
    m.update(tepStartupFirst=str(ts["first_samples_left_out"]), tepStartupFirstPlusOne=str(ts["first_samples_left_out"] + 1),
             tepStartupNullDraws=str(ts["null_draws"]), tepStartupRowsPerCell=str(ts["testing"]["cells"]["rows_per_pre_onset_cell"]))

    # ------------------------------------------------------------------ CWRU
    cw = load("cwru.json")
    wpc = cw["windows_per_class"]
    faults = [v for k, v in wpc.items() if k != "normal"]
    m.update(
        cwruClasses=str(len(wpc)), cwruRecordings=str(cw["n_recordings"]), cwruWindows=thousands(cw["n_windows"]),
        cwruWindowLen=thousands(cw["window"]), cwruLoads=word(cw["label_by_load"]["n_groups"]),
        cwruRecordingsPerClass=word(cw["n_recordings"] // len(wpc)),
        cwruOracleFone=f(cw["fault_vs_normal_oracle_by_bearing"]["best_f1"], 1),
        cwruRmsEtaSq=f(cw["eta_squared_window_statistics"]["rms"]["by_recording"]),
        cwruRmsEtaSqLoad=f(cw["eta_squared_window_statistics"]["rms"]["by_load"]),
        cwruNormalWindows=str(wpc["normal"]), cwruFaultWindowsMin=str(min(faults)), cwruFaultWindowsMax=str(max(faults)),
    )
    assert cw["label_by_bearing"]["n_groups"] == len(wpc) == len(cw["label_by_bearing"]["labels_with_single_group"])
    # Sampling rate of the normal files, audit at 12 kHz and nearest neighbours (scripts/cwru_details.py)
    cd = load("cwru_details.json")
    ratios = cd["lengths"]["normal_to_fault_length_ratio"]
    full = [v for v in ratios.values() if v > 3]
    r12, st = cd["normal_resampled_to_12k"], cd["as_stored"]
    assert st["n_windows"] == cw["n_windows"] and abs(st["eta_squared"]["rms"]["by_recording"] - cw["eta_squared_window_statistics"]["rms"]["by_recording"]) < 1e-12
    m.update(cwruNormalRatioMin=f(min(full), 2), cwruNormalRatioMax=f(max(full), 2),
             cwruNormalShortRatio=f(min(ratios.values()), 2), cwruNormalFullFiles=word(len(full)),
             cwruFaultSeconds=f(cd["lengths"]["fault_median"] / 12000, 1),
             cwruTwelveWindows=thousands(r12["n_windows"]), cwruTwelveNormalWindows=str(r12["windows_per_class"]["normal"]),
             cwruTwelveRmsEtaSq=f(r12["eta_squared"]["rms"]["by_recording"]),
             cwruTwelveRmsEtaSqLoad=f(r12["eta_squared"]["rms"]["by_load"]),
             cwruTwelveOracleFone=f(r12["fault_vs_normal_oracle_by_bearing"], 1),
             cwruNNSameRecording=down_pct(r12["nearest_neighbours"]["share_nearest_same_recording"]),
             cwruNNSameRecordingStored=down_pct(st["nearest_neighbours"]["share_nearest_same_recording"]),
             cwruNNOtherClass=pct(r12["nearest_neighbours"]["share_nearest_other_class"], 0),
             cwruNNRatioMedian=f(r12["nearest_neighbours"]["median_ratio_same_to_other_recording"], 2),
             cwruNNBands=str(int(r12["nearest_neighbours"]["features"].split()[3])))

    # ------------------------------------------------------------------ voraus-AD
    vo = load("voraus_metadata.json")
    m.update(vorausSamples=thousands(vo["n_samples"]), vorausAnomalous=thousands(vo["n_anomalous_samples"]),
             vorausCategories=str(vo["n_categories"]), vorausSettingOracle=f(vo["setting_oracle_f1"], 1))

    # ------------------------------------------------------------------ Robotic IoT
    ri = load("robotic_iot.json")
    cs = load(os.path.join("iot_pipeline", "summary.json"))
    ts = load(os.path.join("temporal", "summary.json"))
    sev = pd.DataFrame(ri["severity_eta_squared_by_scenario"]["table"]).set_index("level")
    fault_sev = sev.drop(index="normal_navigation")
    m.update(
        iotRows=thousands(ri["n_rows"]), iotRuns=str(ri["n_runs"]),
        iotPureRuns=str(ri["per_run_anomaly_label_by_run"]["n_pure"]),
        iotMixedRuns=str(ri["per_run_anomaly_label_by_run"]["n_mixed"]),
        iotSevEtaSq=up(ri["severity_eta_squared_by_scenario"]["eta_squared"]),
        iotSevEtaSqPct=pct(ri["severity_eta_squared_by_scenario"]["eta_squared"]),
        iotSevWithinSD=f(ri["severity_eta_squared_by_scenario"]["pooled_within_sd"]),
        iotDangerThreshold=f"{ri['danger_threshold']:.1f}",
        iotDangerOracle=up(ri["danger_oracle_by_scenario"]["best_f1"]),
        iotDangerOracleOut=up(ri["danger_oracle_by_scenario_out_of_run"]["f1"]),
        iotDangerK=word(ri["danger_oracle_by_scenario"]["best_k"]),
        iotFeatures=str(cs["n_features"]), iotDangerShare=pct(cs["positive_rate_danger"]),
        iotDangerMixedRuns=str(cs["purity"]["severity_high"]["mixed_runs"]),
        iotDangerTransitions=f"{cs['transitions_mixed_runs_median']:.0f}",
        iotSevMin=f"{fault_sev['mean'].min():.2f}", iotSevMax=f"{fault_sev['mean'].max():.2f}",
        iotSevNominal=f"{sev.loc['normal_navigation', 'mean']:.3f}",
        iotSevFaultSD=f"{fault_sev['sd'].mean():.3f}",
        iotSevGapStopObstacle=f"{sev.loc['emergency_stop', 'mean'] - sev.loc['obstacle_near', 'mean']:.2f}",
        iotClosedFormMAE=f(cs["closed_form_mae_pp"], 3),
        iotDangerMIGlobal=f(cs["mutual_information"]["global_sum_MI"]),
        iotDangerMIWithin=f(cs["mutual_information"]["conditioned_mean_sum_MI"]),
        iotDangerMIRatio=f(cs["mutual_information"]["ratio"], 3),
        iotResidRsq=f(cs["holdout"]["residual_R2"]),
        iotResidRsqHistory=f(ts["residual_R2_holdout_lightgbm"]["window_all"]),
        iotHoldoutTrainRuns=str(cs["holdout"]["train_runs"]), iotHoldoutTestRuns=str(cs["holdout"]["test_runs"]),
        iotModels=word(len(pd.read_csv(os.path.join(res, "iot_pipeline", "cv_summary_anomaly_per_run.csv")))),
    )
    lb = pd.read_csv(os.path.join(res, "iot_pipeline", "sql", "audit_5_no_signal_within.csv"))
    lb = lb[lb.scenario_name == "low_battery"].set_index("severity_high")
    m.update(iotLowBatSafe=thousands(lb.loc[0, "n"]), iotLowBatDanger=thousands(lb.loc[1, "n"]),
             iotLowBatVoltSafe=f"{lb.loc[0, 'battery']:.3f}", iotLowBatVoltDanger=f"{lb.loc[1, 'battery']:.3f}")

    # Cross-validation table of each task
    cv = {k: pd.read_csv(os.path.join(res, "iot_pipeline", f"cv_summary_{k}.csv")).set_index("model")
          for k in ("anomaly_per_run", "danger_per_timestamp", "scenario", "severity")}
    an = cv["anomaly_per_run"]
    assert (an.F1_mean == 1).all() and (an.F1_sd == 0).all()
    m["iotGroupedFone"] = "1.0"
    dg, sc, sv = cv["danger_per_timestamp"], cv["scenario"], cv["severity"]
    m.update(iotDangerBest=f(dg.F1_mean.max()), iotDangerBestModel=MODEL_NAMES[dg.F1_mean.idxmax()],
             iotDangerBestSD=f(dg.loc[dg.F1_mean.idxmax(), "F1_sd"]),
             iotScenarioBest=f(sc.F1_mean.max()), iotScenarioBestModel=MODEL_NAMES[sc.F1_mean.idxmax()],
             iotScenarioBestSD=f(sc.loc[sc.F1_mean.idxmax(), "F1_sd"]),
             iotSevBest=f(sv.R2_mean.max()), iotSevBestModel=MODEL_NAMES[sv.R2_mean.idxmax()],
             iotSevBestSD=f(sv.loc[sv.R2_mean.idxmax(), "R2_sd"]),
             iotDangerLow=f(dg.F1_mean.min()), iotSevLinear=f(sv.loc["LinearRegression", "R2_mean"]))
    order = [("LogisticRegression", "LinearRegression", "Linear (logistic or least squares)"),
             ("RandomForest", "RandomForest", "Random forest"), ("XGBoost", "XGBoost", "XGBoost"),
             ("LightGBM", "LightGBM", "LightGBM"), ("KNN", None, "$k$-nearest neighbours")]
    # Same models, same folds, on the rows before calibration (scripts/iot_uncalibrated_tasks.py)
    ucv = {k: pd.read_csv(os.path.join(res, "iot_uncalibrated", f"cv_summary_{k}.csv")).set_index("model")
           for k in ("danger_per_timestamp", "scenario", "severity")}
    udg, usc, usv = ucv["danger_per_timestamp"], ucv["scenario"], ucv["severity"]
    assert set(udg.index) == set(dg.index) and set(usc.index) == set(sc.index) and set(usv.index) == set(sv.index)
    m.update(iotUncDangerMin=f(udg.F1_mean.min()), iotUncDangerMax=f(udg.F1_mean.max()),
             iotUncScenMin=f(usc.F1_mean.min()), iotUncScenMax=f(usc.F1_mean.max()),
             iotUncSevMin=f(usv.R2_mean.min()), iotUncSevMax=f(usv.R2_mean.max()))
    body = []
    for cl, rg, name in order:
        r2 = f"{f(sv.loc[rg, 'R2_mean'])} & {f(usv.loc[rg, 'R2_mean'])}" if rg else "n/a & n/a"
        body.append(f"{name} & {f(an.loc[cl, 'F1_mean'])} & {f(dg.loc[cl, 'F1_mean'])} & {f(udg.loc[cl, 'F1_mean'])} & "
                    f"{f(sc.loc[cl, 'F1_mean'])} & {f(usc.loc[cl, 'F1_mean'])} & {r2} \\\\")
    two = lambda x: f"\\multicolumn{{2}}{{c}}{{{x}}}"
    tables["iot_main"] = "\n".join([
        "\\begin{tabular}{lccccccc}", "\\toprule",
        " & Anomaly F1 & \\multicolumn{2}{c}{Danger F1$^{\\dagger}$} & \\multicolumn{2}{c}{Scenario macro-F1} & "
        "\\multicolumn{2}{c}{Severity $R^2$} \\\\",
        "\\cmidrule(lr){2-2}\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}",
        "Model & Cal. & Cal. & Uncal. & Cal. & Uncal. & Cal. & Uncal. \\\\", "\\midrule", *body, "\\midrule",
        f"Ceiling & 1 (trivial) & {two(m['iotDangerOracle'])} & {two('1 (trivial)')} & {two(m['iotSevEtaSq'])} \\\\",
        f"Published baseline & {CITED['iotBaselineBinaryFone']} & n/a & n/a & {CITED['iotBaselineMacroFone']} & n/a & "
        f"{CITED['iotBaselineRsq']} & n/a \\\\",
        "\\bottomrule", "\\end{tabular}"])

    def full_cls(df):
        out = ["\\begin{tabular}{lcccc}", "\\toprule", "Model & Accuracy & Precision & Recall & F1 \\\\", "\\midrule"]
        for model, r in df.iterrows():
            out.append(f"{MODEL_NAMES[model]} & {f(r.Accuracy_mean)} $\\pm$ {f(r.Accuracy_sd)} & {f(r.Precision_mean)} $\\pm$ {f(r.Precision_sd)} & "
                       f"{f(r.Recall_mean)} $\\pm$ {f(r.Recall_sd)} & {f(r.F1_mean)} $\\pm$ {f(r.F1_sd)} \\\\")
        return "\n".join(out + ["\\bottomrule", "\\end{tabular}"])
    tables["iot_full_anomaly"] = full_cls(an)
    tables["iot_full_danger"] = full_cls(dg)
    tables["iot_full_scenario"] = full_cls(sc)
    reg = ["\\begin{tabular}{lccc}", "\\toprule", "Model & MAE & RMSE & $R^2$ \\\\", "\\midrule"]
    for model, r in sv.iterrows():
        reg.append(f"{MODEL_NAMES[model]} & {f(r.MAE_mean)} $\\pm$ {f(r.MAE_sd)} & {f(r.RMSE_mean)} $\\pm$ {f(r.RMSE_sd)} & {f(r.R2_mean)} $\\pm$ {f(r.R2_sd)} \\\\")
    tables["iot_full_severity"] = "\n".join(reg + ["\\bottomrule", "\\end{tabular}"])

    gen = pd.read_csv(os.path.join(res, "iot_pipeline", "severity_generator.csv"))
    m["iotClosedFormMaxErr"] = f(gen.abs_error_pp.max(), 2)
    g = ["\\begin{tabular}{lcccc}", "\\toprule", "Scenario & $\\mu$ & $\\sigma$ & Danger \\% (closed form) & Danger \\% (observed) \\\\", "\\midrule"]
    for _, r in gen.iterrows():
        g.append(f"{r.scenario_name.replace('_', ' ')} & {r.mu:.3f} & {r.sigma:.3f} & {r.danger_pct_theory:.3f} & {r.danger_pct_observed:.3f} \\\\")
    tables["iot_severity_generator"] = "\n".join(g + ["\\bottomrule", "\\end{tabular}"])
    o = ["\\begin{tabular}{rlccc}", "\\toprule", "$k$ & Scenario added & Precision & Recall & F1 \\\\", "\\midrule"]
    for r in ri["danger_oracle_by_scenario"]["curve"]:
        o.append(f"{r['k']} & {r['level_added'].replace('_', ' ')} & {f(r['precision'])} & {f(r['recall'])} & {f(r['f1'])} \\\\")
    tables["iot_oracle_sweep"] = "\n".join(o + ["\\bottomrule", "\\end{tabular}"])

    # When each fault acts (onset profile)
    on = pd.DataFrame(ts["onset"]).set_index("scenario")
    m.update(
        iotStreamsPerRun=word(ts["streams_per_run"]), iotStreamRows=str(ts["rows_per_stream"]),
        iotFaultsFromStart=word(int(((on.first_active_step == 0) & (on.active_share == 1)).sum())),
        iotMultiRobotFirst=str(int(on.loc["multi_robot_interference", "first_active_step"])),
        iotStopInactiveShare=pct(1 - on.loc["emergency_stop", "active_share"], 1),
        iotStopFirst=str(int(on.loc["emergency_stop", "first_active_step"])),
        iotStopLast=str(int(on.loc["emergency_stop", "last_active_step"])),
        iotStopShare=pct(on.loc["emergency_stop", "active_share"], 1),
        iotObstacleFirst=str(int(on.loc["obstacle_near", "first_active_step"])),
        iotObstacleLast=str(int(on.loc["obstacle_near", "last_active_step"])),
        iotObstacleShare=pct(on.loc["obstacle_near", "active_share"], 1),
    )
    pc = pd.read_csv(os.path.join(res, "temporal", "pair_confusion_by_phase.csv"))
    act = pc[(pc.features == "single") & pc.phase.str.endswith(":active")]
    oth = pc[(pc.features == "single") & (pc.phase == "other")]
    m.update(iotPairActiveAccMin=down_pct(act.accuracy.min()), iotOtherAccMin=down_pct(oth.accuracy.min()))
    sep = ts["pair_separability_xgboost"]
    ina, bef = sep["inactive (before or after)"], sep["before onset"]
    m.update(iotPairInactiveSingle=f(ina["accuracy_single"], 2), iotPairInactiveChance=f(ina["chance_accuracy"], 2),
             iotPairInactiveHistory=f(ina["accuracy_window_all"], 2),
             iotPairBeforeHistory=f(bef["accuracy_window_all"], 2), iotPairBeforeChance=f(bef["chance_accuracy"], 2))
    pool = ts["ceilings_with_pair_pooled"]
    m.update(iotPooledSevSingle=f(pool["inactive (before or after)"]["severity_eta_squared"], 3),
             iotPooledDangerSingle=f(pool["inactive (before or after)"]["F1"], 3),
             iotPooledSevHistory=f(pool["before onset"]["severity_eta_squared"], 3),
             iotPooledDangerHistory=f(pool["before onset"]["F1"], 3))

    # Temporal window
    tt = pd.read_csv(os.path.join(res, "temporal", "summary.csv"))
    feats = tt.groupby("features").n_features.first()
    m.update(iotFeatWindow=str(feats["window"]), iotFeatWindowAll=str(feats["window_all"]))
    # Window sizes (rows) read statically from robotic_iot/temporal.py; at 2 Hz one row is 0.5 s
    import re as _re
    wins = _re.search(r"^WINDOWS = \(([\d, ]+)\)", open(os.path.join(audit, "robotic_iot", "temporal.py")).read(), _re.M)
    # Threshold on |z| for counting a step as fault-active (onset_profile in robotic_iot/temporal.py)
    zdef = _re.search(r"def onset_profile\(df: pd.DataFrame, z: float = ([\d.]+)", open(os.path.join(audit, "robotic_iot", "temporal.py")).read())
    m["iotActiveZ"] = word(int(float(zdef.group(1))))
    w = [int(x) for x in wins.group(1).split(",")]
    m.update(iotWinA=str(w[0]), iotWinB=str(w[1]), iotWinC=str(w[2]),
             iotWinASec=f"{w[0] / int(CITED['iotRateHz']):.1f}", iotWinCSec=f"{w[2] / int(CITED['iotRateHz']):.0f}")
    task_rows = [("scenario", "Scenario macro-F1", "1 (trivial)"), ("severity", "Severity $R^2$", m["iotSevEtaSq"]),
                 ("danger_per_timestamp", "Danger F1", m["iotDangerOracle"])]
    tb = ["\\begin{tabular}{lcccc}", "\\toprule",
          "Task & Single row & Fixed windows & Whole past & Ceiling \\\\", "\\midrule"]
    best_hist = {}
    for task, label, ceil in task_rows:
        cells = []
        for fs in ("single", "window", "window_all"):
            sub = tt[(tt.task == task) & (tt.features == fs)].set_index("model")
            cells.append(f"{f(sub.loc['XGBoost', 'mean'], 3)} / {f(sub.loc['LightGBM', 'mean'], 3)}")
        best_hist[task] = tt[(tt.task == task) & (tt.features == "window_all")]["mean"].max()
        tb.append(f"{label} & {' & '.join(cells)} & {ceil} \\\\")
    tables["iot_temporal"] = "\n".join(tb + ["\\bottomrule", "\\end{tabular}"])
    single_best = {t: tt[(tt.task == t) & (tt.features == "single")]["mean"].max() for t, _, _ in task_rows}
    m.update(iotHistScenario=f(best_hist["scenario"], 3), iotHistSeverity=f(best_hist["severity"], 3),
             iotHistDanger=f(best_hist["danger_per_timestamp"], 3),
             iotSingleScenario=f(single_best["scenario"], 3), iotSingleSeverity=f(single_best["severity"], 3),
             iotSingleDanger=f(single_best["danger_per_timestamp"], 3))

    # Where F1 = 1.0 comes from (scripts/iot_provenance.py): only the nominal scenario is calibrated
    # to the pilot recordings, so a calibrated channel separates nominal rows from every fault row
    pv = load(os.path.join("iot_provenance", "summary.json"))
    sf = pd.read_csv(os.path.join(res, "iot_provenance", "single_feature_sweep.csv"))
    sfc = sf[sf.file == "calibrated"].set_index("feature")
    sfu = sf[sf.file == "uncalibrated"].set_index("feature")
    perfect_raw = [c for c in pv["single_feature"]["features_with_threshold_f1_one"]
                   if c in pv["calibrated_columns"]]
    assert set(perfect_raw) == {"ros_topic_rate_hz", "lidar_distance_std_m"}, perfect_raw
    import math
    floor2 = lambda x: f"{math.floor(x * 100 + 1e-9) / 100:.2f}"
    m.update(
        iotCalibratedColumns=str(pv["n_calibrated_columns"]),
        iotInactiveRows=thousands(pv["inactive_fault_rows"]),
        iotInactiveShare=pct(pv["inactive_fault_rows"] / pv["n_fault_rows"], 1),
        iotInactiveStopRows=thousands(pv["inactive_rows_by_scenario"]["emergency_stop"]),
        iotInactiveObstacleRows=thousands(pv["inactive_rows_by_scenario"]["obstacle_near"]),
        iotPerRowPositives=thousands(pv["per_row_positive_rows"]),
        iotFlagAllAnomalyFone=f(pv["flag_all_f1_per_run"]),
        iotPerfectSingleFeatures=word(len(perfect_raw)),
        iotRateNominal=f"{sfc.loc['ros_topic_rate_hz', 'nominal_min']:.2f}",
        iotRateFaultMax=up(sfc.loc["ros_topic_rate_hz", "fault_max"], 2),
        iotLidarStdNominalMin=floor2(sfc.loc["lidar_distance_std_m", "nominal_min"]),
        iotLidarStdFaultMax=up(sfc.loc["lidar_distance_std_m", "fault_max"], 2),
        iotMinLidarBinnedFone=f(sfc.loc["min_lidar_distance_m", "f1_binned_out_of_run"]),
        iotEdgeBinnedFone=f(sfc.loc["edge_processing_time_ms", "f1_binned_out_of_run"]),
        iotRamBinnedFone=f(sfc.loc["ram_usage_percent", "f1_binned_out_of_run"]),
        iotBestSingleUncal=f(sfu.f1_threshold_in_sample.max()),
        iotBestBinnedUncal=f(sfu.f1_binned_out_of_run.max()),
    )
    assert abs(sfu.f1_threshold_in_sample.max() - pv["flag_all_f1_per_run"]) < 5e-5
    ina = pd.read_csv(os.path.join(res, "iot_provenance", "inactive_vs_nominal.csv"))
    ia = lambda s, fl, fs: ina[(ina.scenario == s) & (ina.file == fl) & (ina.features == fs)].iloc[0]
    for s, key in (("emergency_stop", "Stop"), ("obstacle_near", "Obstacle")):
        a = ia(s, "calibrated", "signature-free channels")
        c = ia(s, "calibrated", "signature-free, calibrated only")
        u = ia(s, "calibrated", "signature-free, uncalibrated only")
        uf = ia(s, "uncalibrated", "signature-free channels")
        m.update({f"iotInactive{key}Acc": f(a.accuracy), f"iotInactive{key}Auc": f(a.auc),
                  f"iotInactive{key}P": pval(a.p_permutation), f"iotInactive{key}NullMax": f(a.null_max),
                  f"iotInactive{key}AccCalOnly": f(c.accuracy),
                  f"iotInactive{key}AccUncalCh": f(u.accuracy), f"iotInactive{key}PUncalCh": pval(u.p_permutation),
                  f"iotInactive{key}AccUncalFile": f(uf.accuracy), f"iotInactive{key}PUncalFile": pval(uf.p_permutation)})
    m.update(iotInactivePerm=str(int(ina.n_perm.iloc[0])),
             iotInactiveFeatSigFree=str(int(ia("emergency_stop", "calibrated", "signature-free channels").n_features)),
             iotInactiveFeatUncal=str(int(ia("emergency_stop", "calibrated", "signature-free, uncalibrated only").n_features)))
    rl = pd.read_csv(os.path.join(res, "iot_provenance", "relabel_summary.csv"))
    cell = lambda fl, lb: rl[(rl.file == fl) & (rl.label == lb)].set_index("model")
    cr, ur, cw, uw = cell("calibrated", "per run"), cell("uncalibrated", "per run"), cell("calibrated", "per row"), cell("uncalibrated", "per row")
    assert (cr.F1_mean == 1).all()
    m.update(iotRelabelCalRunFone="1.0",
             iotRelabelUncalRunMin=f(ur.F1_mean.min()), iotRelabelUncalRunMax=f(ur.F1_mean.max()),
             iotRelabelCalRowMin=f(cw.F1_mean.min()), iotRelabelCalRowMax=f(cw.F1_mean.max()),
             iotRelabelUncalRowMin=f(uw.F1_mean.min()), iotRelabelUncalRowMax=f(uw.F1_mean.max()),
             iotRelabelCalRowBest=f(cw.F1_mean.max()), iotRelabelCalRowBestModel=MODEL_NAMES[cw.F1_mean.idxmax()],
             iotRunModelsOnRowTruth=f(cr.F1_against_per_row_mean.mean()),
             iotUncalRunNominalFlagMin=pct(ur.flagged_share_nominal_mean.min(), 1),
             iotUncalRunNominalFlagMax=pct(ur.flagged_share_nominal_mean.max(), 1),
             iotUncalRunInactiveFlagMin=pct(ur.flagged_share_inactive_mean.min(), 1),
             iotUncalRunInactiveFlagMax=pct(ur.flagged_share_inactive_mean.max(), 1))
    assert cr.F1_against_per_row_mean.max() - cr.F1_against_per_row_mean.min() < 1e-9
    zr = pv["zenodo_reports_random_row_split"]
    m.update(iotZenodoRfFone=f(zr["binary_random_forest"]["f1"]),
             iotZenodoRfBalAcc=f(zr["binary_random_forest"]["balanced_accuracy"]),
             iotZenodoMacroFone=f(zr["multiclass_macro_f1"]))
    pb = ["\\begin{tabular}{lcccc}", "\\toprule",
          " & \\multicolumn{2}{c}{Per-run label} & \\multicolumn{2}{c}{Per-row label} \\\\",
          "Model & Calibrated & Uncalibrated & Calibrated & Uncalibrated \\\\", "\\midrule"]
    for model in cr.index:
        pb.append(f"{MODEL_NAMES[model]} & {f(cr.loc[model, 'F1_mean'])} & {f(ur.loc[model, 'F1_mean'])} & "
                  f"{f(cw.loc[model, 'F1_mean'])} & {f(uw.loc[model, 'F1_mean'])} \\\\")
    pb += ["\\midrule", f"Flag every row & {m['iotFlagAllAnomalyFone']} & {m['iotFlagAllAnomalyFone']} & "
           f"{f(2 * pv['per_row_positive_rows'] / (pv['n_rows'] + pv['per_row_positive_rows']))} & "
           f"{f(2 * pv['per_row_positive_rows'] / (pv['n_rows'] + pv['per_row_positive_rows']))} \\\\",
           "\\bottomrule", "\\end{tabular}"]
    tables["iot_provenance"] = "\n".join(pb)

    # Residual check of severity on every fold (scripts/iot_severity_residual.py)
    sr = load(os.path.join("iot_severity_residual", "summary.json"))
    rr = sr["residual_r2"]
    m.update(iotResidLgbMean=signed(rr["LightGBM"]["mean"]), iotResidRfMean=signed(rr["RandomForest"]["mean"]),
             iotResidKnnMean=signed(rr["KNN"]["mean"], 3),
             iotResidMaxAll=signed(sr["residual_r2_max_over_models_and_folds"]),
             iotSevOracleOOF=f(sr["oracle_out_of_fold_r2_pooled"]),
             iotSevEtaSqRun=f(sr["eta_squared_run"]),
             iotSevRunShareResid=pct(sr["run_within_scenario_share_of_residual"], 2),
             iotSevRunF=f(sr["run_within_scenario_F"], 2), iotSevRunP=f(sr["run_within_scenario_p"], 2),
             iotSevRunDfA=str(sr["run_within_scenario_df"][0]), iotSevRunDfB=thousands(sr["run_within_scenario_df"][1]))
    assert abs(sr["eta_squared_scenario"] - ri["severity_eta_squared_by_scenario"]["eta_squared"]) < 1e-12

    # Danger label (scripts/iot_danger.py): test within each scenario and threshold sweep
    dz = load(os.path.join("iot_danger", "summary.json"))
    wd = pd.read_csv(os.path.join(res, "iot_danger", "within_scenario.csv")).set_index("scenario")
    ts_d = pd.read_csv(os.path.join(res, "iot_danger", "threshold_sweep.csv")).set_index("threshold")
    m.update(iotDangerWithinModel=MODEL_NAMES[dz["model_within"]], iotDangerWithinPerm=str(dz["n_perm"]),
             iotDangerWithinAucMin=f(dz["within_auc_range"][0], 3), iotDangerWithinAucMax=f(dz["within_auc_range"][1], 3),
             iotDangerWithinPMin=p_bound(dz["within_min_p"], up=False))
    for scen, key in (("wheel_slip", "Slip"), ("low_battery", "Battery"), ("cpu_stress", "Cpu"), ("packet_loss", "Loss")):
        m[f"iotDangerWithinAuc{key}"] = f(wd.loc[scen, "auc"], 3)
        m[f"iotDangerWithinP{key}"] = f(wd.loc[scen, "p_two_sided"], 2)
    m.update(iotDangerSweepLow=f(min(ts_d.index), 2), iotDangerSweepHigh=f(max(ts_d.index), 2),
             iotDangerSweepGapMin=f(dz["min_gap_over_model_thresholds"], 3),
             iotDangerSweepGapMax=f(dz["max_gap_over_model_thresholds"], 3),
             iotDangerSweepPooledGapMin=f(dz["gap_to_pooled_range"][0], 3),
             iotDangerSweepPooledGapMax=f(dz["gap_to_pooled_range"][1], 3))
    assert dz["best_below_ceiling_everywhere"]
    sw = ["\\begin{tabular}{lcccccc}", "\\toprule",
          "Threshold & Danger share & Flag all & Ceiling & Ceiling, pair pooled & Best model & Best F1 \\\\", "\\midrule"]
    for t, r in ts_d.iterrows():
        sw.append(f"{t:.2f} & {pct(r.positive_rate, 1)} & {f(r.flag_all_f1)} & {up(r.ceiling_f1)} & "
                  f"{f(r.ceiling_f1_pair_inactive_pooled)} & {MODEL_NAMES[r.best_model]} & {f(r.best_f1)} \\\\")
    tables["iot_danger_thresholds"] = "\n".join(sw + ["\\bottomrule", "\\end{tabular}"])

    # Negative control (scripts/negative_control.py): the audit on labels that are right
    nc = load(os.path.join("negative_control", "summary.json"))
    ni, ns = nc["iot"], nc["skab"]
    assert ni["all_runs_pure"] and ni["always_active_share_labelled_rows_fault_acts"] == 1.0
    m.update(
        ncAlwaysActive=word(int(pd.read_csv(os.path.join(res, "negative_control", "iot_confirmation.csv")).always_active.sum())),
        ncSubsetRuns=str(ni["subset_runs"]),
        ncStepsDepartMin=down_pct(ni["always_active_min_share_steps_departing"]),
        ncStopActShare=pct(ni["windowed_share_labelled_rows_fault_acts"]["emergency_stop"], 1),
        ncObstacleActShare=pct(ni["windowed_share_labelled_rows_fault_acts"]["obstacle_near"], 1),
        ncSubsetFlagAll=f(ni["subset_flag_all_f1"]),
        ncSubsetUncalMin=f(ni["subset_f1_range"]["uncalibrated"][0]),
        ncSubsetUncalMax=f(ni["subset_f1_range"]["uncalibrated"][1]),
        ncSkabDraws=str(ns["draws"]),
        ncSkabClockLow=f(ns["shifted_clock_f1_q025_median_q975"][0], 3),
        ncSkabClockMedian=f(ns["shifted_clock_f1_q025_median_q975"][1], 3),
        ncSkabClockHigh=f(ns["shifted_clock_f1_q025_median_q975"][2], 3),
        ncSkabDiffLow=signed(ns["shifted_mean_diff_q025_median_q975"][0], 3),
        ncSkabDiffHigh=signed(ns["shifted_mean_diff_q025_median_q975"][2], 3),
        ncSkabOnsetsMax=str(ns["shifted_onsets_near_mark_max"]),
        ncSkabFlagShare=pct(ns["share_draws_audit_flags_clock"], 0),
    )
    assert abs(ns["observed"]["clock_f1"] - sp["pooled_f1_clock_loeo"]) < 1e-12
    assert abs(ns["shifted_flag_all_f1_q025_median_q975"][1] - sk["f1_flag_every_test_row"]) < 1e-12

    # Published baseline reproduced on the descriptor's split (scripts/iot_published_baseline.py)
    pb_s = load(os.path.join("iot_published_baseline", "summary.json"))
    pbsc = pd.read_csv(os.path.join(res, "iot_published_baseline", "scores.csv"))
    cfg = pb_s["closest_config"]
    row_ = lambda c, t: pbsc[(pbsc.config == c) & (pbsc.task == t)].iloc[0]
    rb = row_(cfg, "binary")
    assert all(rb[k] == 1.0 for k in ("accuracy", "precision", "recall", "f1", "roc_auc", "balanced_accuracy"))
    rs, rv = row_(cfg, "scenario"), row_(cfg, "severity")
    ps_, pv_ = pb_s["paired_on_descriptor_split"]["scenario_macro_f1_pipeline_xgboost_minus_forest"], \
        pb_s["paired_on_descriptor_split"]["severity_r2_pipeline_lightgbm_minus_forest"]
    m.update(
        iotRepColumns=str(int(rb.n_columns)), iotRepBinary="1.000",
        iotRepAccuracy=f(rs.accuracy), iotRepMacroFone=f(rs.macro_f1),
        iotRepRsq=f(rv.r2), iotRepMAE=f(rv.mae), iotRepMSE=f(rv.mse),
        iotRepScriptMacroFone=f(row_("archive_baseline_script", "scenario").macro_f1),
        iotRepPipelineRfMacroFone=f(row_("pipeline", "scenario").macro_f1), iotRepPipelineRfRsq=f(row_("pipeline", "severity").r2),
        iotRepXgbMacroFone=f(row_("pipeline XGBoost", "scenario").macro_f1),
        iotRepLgbRsq=f(row_("pipeline LightGBM", "severity").r2),
        iotRepScenDiff=signed(ps_["diff"], 3), iotRepScenLow=signed(ps_["boot_ci95"][0], 3),
        iotRepScenHigh=signed(ps_["boot_ci95"][1], 3), iotRepScenP=pval(ps_["p_permutation"]),
        iotRepSevDiff=signed(pv_["diff"], 3), iotRepSevLow=signed(pv_["boot_ci95"][0], 3),
        iotRepSevHigh=signed(pv_["boot_ci95"][1], 3), iotRepSevP=pval(pv_["p_permutation"]),
        iotRepBoot=thousands(pb_s["n_boot"]), iotRepPerm=thousands(pb_s["n_perm"]),
        iotRepTestRuns=str(len(pb_s["test_runs"])),
    )

    # Paired tests (Nadeau-Bengio, Holm within each task)
    pt = pd.read_csv(os.path.join(res, "paired", "tests.csv"))

    def row(task, a, b):
        r = pt[(pt.task == task) & (pt.a == a) & (pt.b == b)]
        assert len(r) == 1, (task, a, b)
        return r.iloc[0]
    m.update(iotTestResamples=str(int(pt.n_resamples.iloc[0])), iotTestFolds="five",
             iotTestRepeats=word(int(pt.n_resamples.iloc[0]) // 5))
    r = row("severity", "LightGBM", "constant 0.8406")
    m.update(iotTestSevBaseDiff=signed(r.mean_diff), iotTestSevBaseP=pval(r.p))
    r = row("scenario", "XGBoost", "constant 0.9267")
    m.update(iotTestScenBaseDiff=signed(r.mean_diff), iotTestScenBaseP=pval(r.p), iotTestScenBasePHolm=pval(r.p_holm))
    # Gap to the ceiling with its confidence interval (no test of the hypothesis "no gap left")
    for task, model, ceil, key in (("severity", "LightGBM", ri["severity_eta_squared_by_scenario"]["eta_squared"], "Sev"),
                                   ("danger_per_timestamp", "XGBoost", ri["danger_oracle_by_scenario"]["best_f1"], "Danger")):
        r = row(task, model, f"constant {ceil!r}")
        assert r.ci95_high < 0
        m.update({f"iotTest{key}CeilGap": f(-r.mean_diff, 3), f"iotTest{key}CeilLow": f(-r.ci95_high, 3),
                  f"iotTest{key}CeilHigh": f(-r.ci95_low, 3)})
    r = row("severity", "LightGBM", "LinearRegression")
    m.update(iotTestSevLinDiff=signed(r.mean_diff), iotTestSevLinP=pval(r.p_holm))
    top = pt[(pt.task == "danger_per_timestamp") & (pt.comparison == "best model vs another model") &
             pt.b.isin(["RandomForest", "LightGBM"])]
    m.update(iotTestDangerTopPMin=f(top.p_holm.min(), 2))
    hist = pt[pt.comparison == "history vs single timestamp"]
    hist = hist[hist.a.str.endswith("window_all")]
    for task, key in (("severity", "Sev"), ("scenario", "Scen"), ("danger_per_timestamp", "Danger")):
        h = hist[hist.task == task]
        m[f"iotTestHist{key}PMax"] = p_bound(h.p_holm.max(), up=True)
    fixed = pt[(pt.task == "danger_per_timestamp") & (pt.comparison == "history vs single timestamp") &
               pt.a.str.endswith("+ window")]
    m["iotTestDangerWindowPMin"] = p_bound(fixed.p_holm.min(), up=False)
    r = row("danger_per_timestamp", "scenario classifier + lookup", "XGBoost")
    m.update(iotTestLookupDiff=signed(r.mean_diff), iotTestLookupP=pval(r.p_holm))

    # Generator lines for severity, danger and the fault windows; which ceilings hold by construction (scripts/iot_generator_audit.py)
    ga = load("iot_generator_audit.json")
    win = ga["fault_windows"]
    bd = ga["anomaly_bounds_uncalibrated"]
    m.update(iotGenSevLine=str(ga["severity_draw"]["line"]), iotGenFeatLines=f"{ga['make_arrays_lines'][0]}--{ga['make_arrays_lines'][1]}",
             iotGenCallLine=str(ga["make_arrays_call"]["line"]), iotGenNoiseSD=f"{ga['severity_noise_sd']:.3f}",
             iotGenCalListedCols=str(ga["calibration"]["maps_columns"]), iotGenIntegratedLine=str(ga["integrated_states"]["line"]),
             iotGenWholeRunFaults=word(len(ga["whole_run_fault_branches"])),
             iotGenObstacleLine=str(win["obstacle_near"]["line"]), iotGenEstopLine=str(win["emergency_stop"]["line"]),
             iotGenObstacleBefore=str(win["obstacle_near"]["rows_per_run"]["before"]),
             iotGenObstacleAfter=str(win["obstacle_near"]["rows_per_run"]["after"]),
             iotGenEstopBefore=str(win["emergency_stop"]["rows_per_run"]["before"]),
             iotGenEstopAfter=str(win["emergency_stop"]["rows_per_run"]["after"]),
             iotGenFlagAll=f(bd["flag_every_row"]), iotGenCeilBefore=up(bd["ceiling_if_only_before_rows_exchangeable"]),
             iotGenCeilAll=up(bd["ceiling_if_all_fault_free_rows_exchangeable"]))
    # Verbatim lines of the data-generation and calibration scripts (appendix), with the release version
    rec, ex = ga["record"], ga["excerpt"]
    m.update(iotRecordVersion=rec["version"], iotRecordDate=rec["publication_date"],
             iotGenWholeRunLines=", ".join(str(b["line"]) for b in ga["whole_run_fault_branches"][:-1])
             + " and " + str(ga["whole_run_fault_branches"][-1]["line"]),
             iotGenSetupLines="{}--{}".format(ex["generator"]["spans"][0]["first"],
                                              ex["generator"]["spans"][0]["first"] + len(ex["generator"]["spans"][0]["lines"]) - 1),
             iotGenBaselineLines=", ".join(
                 "{}--{}".format(sp["first"], sp["first"] + len(sp["lines"]) - 1) if len(sp["lines"]) > 1 else str(sp["first"])
                 for sp in ex["generator"]["spans"][4:]),
             iotCalColumnsLines="{}--{}".format(ex["calibration"]["spans"][0]["first"],
                                                ex["calibration"]["spans"][0]["first"] + len(ex["calibration"]["spans"][0]["lines"]) - 1))
    mk_span = ex["generator"]["spans"][1]
    x_line = mk_span["first"] + next(i for i, t in enumerate(mk_span["lines"]) if t.lstrip().startswith("x=np.cumsum(odom"))
    assert x_line == ga["integrated_states"]["line"] + 1
    m["iotGenIntegratedLines"] = f"{ga['integrated_states']['line']}--{x_line}"
    xl = []
    for part in ("generator", "calibration"):
        xl.append("\\noindent\\texttt{" + ex[part]["file"].replace("_", "\\_") + "}")
        for sp in ex[part]["spans"]:
            assert all(ord(ch) < 128 for t in sp["lines"] for ch in t), "non-ASCII line in the excerpt"
            xl += ["\\begin{lstlisting}[firstnumber=%d]" % sp["first"], *sp["lines"], "\\end{lstlisting}"]
    tables["iot_generator_excerpt"] = "\n".join(xl)
    assert abs(bd["flag_every_row"] - pv["flag_all_f1_per_run"]) < 1e-12

    # Event-free-row test of the label_audit package on both files (scripts/iot_event_free.py)
    ef = load("iot_event_free.json")
    vkey = {"before_window": "Before", "after_window": "After", "outside_window": "Outside",
            "after_window_without_integrated_states": "AfterNoInt"}
    for fname, fk in (("calibrated", "Cal"), ("uncalibrated", "Unc")):
        for v, vk in vkey.items():
            if v not in ef[fname]:
                continue
            r = ef[fname][v]
            m.update({f"iotEf{fk}{vk}Auc": f(r["auc"], 3), f"iotEf{fk}{vk}NullQ": f(r["null_q95"], 3),
                      f"iotEf{fk}{vk}P": f(r["p_value"], 3), f"iotEf{fk}{vk}Rows": thousands(r["n_rows"])})
    m.update(iotEfPerms=str(ef["n_permutations"]), iotEfPFloor=f(1 / (1 + ef["n_permutations"]), 3),
             iotEfRunsNominal=str(ef["calibrated"]["before_window"]["groups_per_class"]["0"]),
             iotEfRunsFault=str(ef["calibrated"]["before_window"]["groups_per_class"]["1"]))

    # CWRU: the 48 kHz acquisition path, with the fault held fixed (scripts/cwru_path.py)
    cp = load("cwru_path.json")
    for rate, rk in (("resampled_to_12k", "Res"), ("native_rate", "Nat")):
        for feat, fk in (("log_band_power", "Pow"), ("spectral_shape", "Shape")):
            r = cp[rate][feat]
            m.update({f"cwruPath{rk}{fk}Auc": f(r["path_auc_fault_recordings"], 3),
                      f"cwruPath{rk}{fk}NullQ": f(r["null_q95"], 3), f"cwruPath{rk}{fk}P": f(r["p"], 3),
                      f"cwruPath{rk}{fk}Normal": pct(r["normal_windows_scored_48k_share"], 1)})
    m.update(cwruPathRecTwelve=str(cp["recordings_12k_fault"]), cwruPathRecFortyEight=str(cp["recordings_48k_fault"]),
             cwruPathPerms=str(cp["n_permutations"]), cwruPathSkipped=word(len(cp["skipped_48k"])))

    # voraus-AD: the setting from the sensor channels of normal samples (scripts/voraus_setting.py)
    vs = load("voraus_setting.json")
    m.update(vorausNormalSamples=thousands(vs["n_normal_samples"]), vorausSettings=word(len(vs["samples_per_setting"])),
             vorausSettingBlocks=word(vs["setting_blocks_along_sample_id"]), vorausPerms=str(vs["n_permutations"]),
             vorausChance=f(vs["chance_balanced_accuracy"], 3))
    for name, k in (("all_channels", "All"), ("measured_channels", "Meas")):
        r = vs[name]
        m.update({f"vorausSet{k}BalAcc": f(r["balanced_accuracy"], 3), f"vorausSet{k}MacroFone": f(r["macro_f1"], 3),
                  f"vorausSet{k}NullMax": f(r["null_balanced_accuracy_max"], 3), f"vorausSet{k}P": f(r["p_balanced_accuracy"], 3),
                  f"vorausSet{k}Features": str(r["n_features"])})

    # Table of every audited benchmark and its findings (scripts/audit_findings.py)
    af = load("audit_findings.json")
    esc = lambda x: x.replace("%", "\\%").replace("_", "\\_").replace("<=", "$\\le$")
    col = lambda w: ">{\\raggedright\\arraybackslash}p{" + w + "}"
    rows = ["\\renewcommand{\\arraystretch}{1.0}%",
            "\\begin{tabular}{" + "".join(col(w) for w in ("1.4cm", "2.9cm", "2.6cm", "2.6cm", "3.9cm", "1.6cm")) + "}",
            "\\toprule",
            "Benchmark & Finding & Flagged by & Auditor's choice & Confirmed by & Outcome \\\\", "\\midrule"]
    prev = None
    for r in af:
        # the benchmark name only on the first row of its group, groups separated by a small gap
        if prev is not None and r["benchmark"] != prev:
            rows.append("\\addlinespace[2pt]")
        cells = [esc(r[k]) for k in ("benchmark", "finding", "flagged_by", "auditor_choice", "confirmed_by", "outcome")]
        if r["benchmark"] == prev:
            cells[0] = ""
        rows.append(" & ".join(cells) + " \\\\")
        prev = r["benchmark"]
    tables["audited_benchmarks"] = "\n".join(rows + ["\\bottomrule", "\\end{tabular}"])
    m.update(auditBenchmarks=word(len({r["benchmark"] for r in af})), auditFindings=word(len(af)))
    m["auditAlpha"] = f(load("shad_audit.json")["event_free"]["alpha"], 2)

    # SKAB: bin width chosen inside each fold, and the controls (scripts/skab_nested_controls.py)
    nc = load("skab_nested_controls.json")
    ne = nc["nested"]
    assert ne["pooled_f1"] > max(SKAB_LEADERBOARD.values()) and ne["pooled_f1"] > nc["sensors_pooled_f1"]
    assert abs(ne["fixed_10s_pooled_f1"] - ne["sweep_max_f1"]) < 1e-12
    m.update(skabNestedFone=f(ne["pooled_f1"]), skabNestedFixedFone=f(ne["fixed_10s_pooled_f1"]),
             skabNestedSweepMin=f(ne["sweep_min_f1"]), skabNestedSweepMax=f(ne["sweep_max_f1"]),
             skabNestedWidthMin=str(ne["chosen_width_min"]), skabNestedWidthMax=str(ne["chosen_width_max"]),
             skabNestedTenCount=str(ne["chosen_width_counts"]["10"]),
             skabNestedWidthsTried=f"{nc['widths_s'][0]}--{nc['widths_s'][1]}",
             skabSensorsPlusTimeFone=f(nc["sensors_plus_time_pooled_f1"]), skabSensorsOnlyFone=f(nc["sensors_pooled_f1"]))
    bs = nc["by_schedule"]
    m.update(skabOnSchedule=word(bs["on_schedule_experiments"]), skabOffSchedule=word(bs["off_schedule_experiments"]),
             skabOnRows=thousands(bs["common_rows_on"]), skabOffRows=thousands(bs["common_rows_off"]))
    sched_key = {"elapsed_time_rule_nested": "RuleNested", "elapsed_time_rule_10s": "Rule", "sensors_only": "Sensors",
                 "sensors_plus_time": "SensorsTime"}
    for name, g in bs["pooled_f1"].items():
        k = sched_key.get(name, name)
        m.update({f"skabOn{k}": f(g["on_schedule"]), f"skabOff{k}": f(g["off_schedule"])})
    lb = [k for k in SKAB_LEADERBOARD if k in bs["pooled_f1"]]
    m.update(skabOffBestPublished=f(max(bs["pooled_f1"][k]["off_schedule"] for k in lb)),
             skabOnBestPublished=f(max(bs["pooled_f1"][k]["on_schedule"] for k in lb)),
             skabOffDropAll=word(sum(bs["pooled_f1"][k]["off_schedule"] < bs["pooled_f1"][k]["on_schedule"] for k in lb)),
             skabPublishedScored=word(len(lb)))
    sch_tex = json.load(open(schedule_path))
    assert bs["on_schedule_experiments"] == sch_tex["onset_near_mark"]

    # Robotic IoT: per-row labels from the generator's windows; data rule by threshold (scripts/iot_activity_rule.py)
    ar = load("iot_activity_rule.json")
    assert ar["inactive_fault_rows"] == ar["inactive_fault_rows_from_windows"] == pv["inactive_fault_rows"]
    zs = sorted(int(z) for z in ar["data_rule_by_threshold"])
    win_ok = {s: [z for z in zs if ar["data_rule_by_threshold"][str(z)][s]["matches_generator"]]
              for s in ar["generator_active_steps"]}
    assert win_ok["emergency_stop"] == zs and win_ok["obstacle_near"] == zs[1:]
    z3 = ar["data_rule_by_threshold"][str(zs[0])]["obstacle_near"]
    gobs = ar["generator_active_steps"]["obstacle_near"]
    whole = {s: [ar["data_rule_by_threshold"][str(z)][s]["n_active"] for z in zs]
             for s in ar["whole_run_match_every_threshold"]}
    m.update(iotRuleZMin=str(zs[0]), iotRuleZMax=str(zs[-1]), iotRuleObsMatchFrom=str(win_ok["obstacle_near"][0]),
             iotRuleObsExtraAtMin=word(z3["n_active"] - gobs["n"]), iotRuleObsFirstAtMin=str(z3["first"]),
             iotRuleObsLastAtMin=str(z3["last"]), iotRuleStreams=str(ar["streams_per_scenario"]),
             iotRuleEstopInactive=str(600 - ar["generator_active_steps"]["emergency_stop"]["n"]),
             iotRuleObsInactive=str(600 - gobs["n"]),
             iotRuleWholeRunAllZ=word(sum(ar["whole_run_match_every_threshold"].values())),
             iotRuleWholeRunFaults=word(len(whole)),
             iotRuleMriMinActive=str(min(whole["multi_robot_interference"])),
             iotRuleMriMaxActive=str(max(whole["multi_robot_interference"])))

    # Danger: row counts behind the AUC within each scenario
    dr = ar["danger_rows_by_scenario"]
    m.update(iotDangerLossRows=str(dr["packet_loss"]["danger_rows"]), iotDangerLossRuns=word(dr["packet_loss"]["runs_with_danger"]),
             iotDangerCpuRows=thousands(dr["cpu_stress"]["danger_rows"]))

    # Floor 1/(B+1) of a permutation test, used when p equals the floor
    tsu = load("tep_startup.json")

    def floor_frac(p, n):
        assert abs(p - 1 / (n + 1)) < 1e-12, (p, n)
        return f"\\ensuremath{{1/{n + 1}}}"
    m.update(iotEfPFloorFrac=floor_frac(ef["calibrated"]["before_window"]["p_value"], ef["n_permutations"]),
             cwruPathPFloorFrac=floor_frac(cp["resampled_to_12k"]["log_band_power"]["p"], cp["n_permutations"]),
             vorausPFloorFrac=floor_frac(vs["measured_channels"]["p_balanced_accuracy"], vs["n_permutations"]),
             tepStartupPFloorFrac=floor_frac(tsu["testing"]["null_auc"]["p"], tsu["null_draws"]),
             cwruPathPFloor=f(1 / (1 + cp["n_permutations"]), 3), vorausPFloor=f(1 / (1 + vs["n_permutations"]), 3),
             tepStartupPFloor=f(1 / (1 + tsu["null_draws"]), 3))

    # SHAD: Algorithm 1 unchanged (scripts/audit_shad.py)
    sh = load("shad_audit.json")
    sw, fd, se, ssn = sh["oracle_sweep"], sh["first_diagnostic"], sh["event_free"], sh["sessions"]
    sem = sh["event_free_march_april"]
    m.update(shadSeries=str(sh["series"]), shadNominal=str(sh["nominal_series"]), shadFailure=str(sh["failure_series"]),
             shadMetrics=str(sh["metrics"]), shadRows=thousands(sh["rows"]), shadMixed=str(fd["mixed_series"]),
             shadConflicts=word(sh["fingerprints"]["conflicting_inputs"]), shadPosShare=pct(fd["positive_share_test"], 1),
             shadOnsets=str(sw["onsets"]["distinct"]), shadOnsetMin=str(sw["onsets"]["min"]), shadOnsetMax=str(sw["onsets"]["max"]),
             shadOnsetMode=str(sw["onsets"]["most_common"]), shadOnsetModeCount=word(sw["onsets"]["most_common_count"]),
             shadFlagAll=f(sw["flag_every_row_f1"], 3),
             shadTimeIn=f(sw["elapsed_time"]["in_sample_f1"], 3), shadTimeOut=f(sw["elapsed_time"]["out_of_group_f1"], 3),
             shadScenIn=f(sw["scenario"]["in_sample_f1"], 3), shadScenOut=f(sw["scenario"]["out_of_group_f1"], 3),
             shadBothIn=f(sw["scenario_x_elapsed_time"]["in_sample_f1"], 3),
             shadBothOut=f(sw["scenario_x_elapsed_time"]["out_of_group_f1"], 3),
             shadEfAuc=f(se["auc"], 3), shadEfP=f(se["p_value"], 3), shadEfNullQ=f(se["null_q95"], 3),
             shadEfMinutes=str(se["minutes"][1] + 1), shadEfPerms=str(se["n_permutations"]),
             shadEfMaAuc=f(sem["auc"], 3), shadEfMaP=f(sem["p_value"], 3), shadEfMaNominal=word(sem["groups_per_class"]["0"]),
             shadNominalLate=str(ssn["nominal_series_after_may"]), shadNominalEarly=word(ssn["nominal_series_march_april"]),
             shadDateRuleFone=f(sh["date_rule_out_of_group_f1_failure_series"], 3),
             shadEfPFloorFrac=f"\\ensuremath{{1/{se['n_permutations'] + 1}}}")
    assert se["p_value"] == 1 / (1 + se["n_permutations"]) and sem["p_value"] == 1 / (1 + se["n_permutations"])
    # SHAD: confirmation tests of the label rules (scripts/shad_paired_test.py): corrected t-test on the pooled F1
    # of each fold, 10 repetitions x 5 folds by series, Holm over the three rules
    spt = load("shad_paired_test.json")
    assert abs(spt["flag_all_f1"] - sw["flag_every_row_f1"]) < 1e-12 and spt["series"] == sh["failure_series"]
    fneg = lambda x, d=3: f(x, d).replace("-", "$-$")
    for rule, key in (("elapsed_time", "Time"), ("scenario", "Scen"), ("scenario_x_elapsed_time", "Both")):
        r = spt["rules"][rule]
        assert abs(r["pooled_f1_rule_repeat0"] - sw[rule]["out_of_group_f1"]) < 1e-12, (rule, r["pooled_f1_rule_repeat0"])
        c = r["corrected_t"]
        assert r["confirmed"] == (r["p_holm"] < spt["alpha"] and c["mean_diff"] > 0)
        m.update({f"shad{key}Gain": f(c["mean_diff"], 3), f"shad{key}GainLow": fneg(c["ci95_low"]),
                  f"shad{key}GainHigh": f(c["ci95_high"], 3),
                  f"shad{key}BootLow": f(r["gain_boot_low"], 3), f"shad{key}BootHigh": f(r["gain_boot_high"], 3)})
    rt, rs, rb = (spt["rules"][k] for k in ("elapsed_time", "scenario", "scenario_x_elapsed_time"))
    assert rt["confirmed"] and rb["confirmed"] and not rs["confirmed"] and rb["p_holm"] < 1e-3
    # First repetition: series on which a rule beats, ties or loses to flag-all; a whole-series rule can only tie or lose
    for key, r in (("Time", rt), ("Scen", rs), ("Both", rb)):
        assert r["series_rule_better"] + r["series_rule_tied"] + r["series_rule_worse"] == spt["series"]
        m.update({f"shadSer{key}Better": str(r["series_rule_better"]), f"shadSer{key}Tied": str(r["series_rule_tied"]),
                  f"shadSer{key}Worse": str(r["series_rule_worse"])})
    assert rs["series_rule_better"] == 0 and rt["series_rule_tied"] == rb["series_rule_tied"] == 0
    m.update(shadTimeP=p_bound(rt["p_holm"], up=True), shadScenP=p_bound(rs["p_holm"], up=True),
             shadRepeats=word(spt["n_repeats"]), shadFolds=word(spt["n_splits"]),
             shadResamples=str(int(rt["corrected_t"]["n_resamples"])), shadBoot=thousands(spt["n_boot"]))

    # Robotic IoT: anomaly F1 ceilings on the uncalibrated file by information set (scripts/iot_causal_ceiling.py)
    cc = load("iot_causal_ceiling.json")
    b = cc["bounds"]
    assert abs(b["row_no_step_after_separable"]["f1"] - ga["anomaly_bounds_uncalibrated"]["ceiling_if_only_before_rows_exchangeable"]) < 1e-12
    m.update(iotCeilRowAfterSep=up(b["row_no_step_after_separable"]["f1"]),
             iotCeilRowNothing=up(b["row_no_step_nothing_outside_separable"]["f1"]),
             iotCeilRowStep=up(b["row_and_step_no_history"]["f1"]),
             iotCeilCausal=up(b["row_step_and_history"]["f1"]),
             iotCeilCausalFP=thousands(b["row_step_and_history"]["false_positives"]),
             iotCeilRowStepFP=thousands(b["row_and_step_no_history"]["false_positives"]),
             iotCeilRowAfterSepFN=thousands(b["row_no_step_after_separable"]["false_negatives"]))
    lg = cc["lightgbm_uncalibrated"]
    for key, mk in (("history|per_run", "HistRun"), ("history_and_step|per_run", "HistStepRun"),
                    ("row_and_step|per_run", "StepRun"), ("history|per_row", "HistRow")):
        r = lg[key]
        m.update({f"iotUnc{mk}Fone": f(r["f1_mean"]), f"iotUnc{mk}Pooled": f(r["f1_pooled"]),
                  f"iotUnc{mk}Sd": f(r["f1_sd"]), f"iotUnc{mk}NomFlag": pct(r["flagged_share_nominal"], 1),
                  f"iotUnc{mk}Features": str(r["n_features"])})
    efh = cc["event_free_history_before_windows"]
    m.update(iotEfHistAuc=f(efh["auc"], 3), iotEfHistP=f(efh["p_value"], 3), iotEfHistNullQ=f(efh["null_q95"], 3),
             iotEfHistPerms=str(efh["n_permutations"]),
             iotUncHistStepOver=f(lg["history_and_step|per_run"]["f1_pooled"] - b["row_step_and_history"]["f1"]))

    # The 29 features and the dropped columns (scripts/iot_feature_list.py)
    fl = load("iot_feature_list.json")
    assert not any(v["contains_provenance"] for v in fl["column_sets"].values())
    m.update(iotFeatCount=str(len(fl["features"])), iotFeatLeftOut=word(len(fl["left_out"])),
             iotFeatRawColumns=str(fl["raw_columns"]), iotFeatEngineered=word(len(fl["engineered"])),
             iotFeatSeparatingCal=word(len(fl["features_separating_calibrated_rows_exactly"])),
             iotFeatSets=word(len(fl["column_sets"])))
    feat_tex = ", ".join(c.replace("_", "\\_") for c in fl["features"])
    left_tex = "; ".join(f"{c.replace('_', chr(92) + '_')} ({r})" for c, r in fl["left_out"].items())
    tables["iot_feature_list"] = "\n".join([
        "\\begin{tabular}{p{2.4cm}p{11.5cm}}", "\\toprule",
        f"Features ({len(fl['features'])}) & {feat_tex} \\\\", "\\midrule",
        f"Left out ({len(fl['left_out'])}) & {left_tex} \\\\", "\\bottomrule", "\\end{tabular}"])

    # TEP: the detector written out and rebuilt from its description (scripts/tep_detector_spec.py)
    tds = load("tep_detector_spec.json")
    for split, key in (("training", "Train"), ("testing", "Test")):
        r = tds[split]
        assert abs(r["f1_tau_in_sample"] - r["committed_f1"]) < 1e-9
        m.update({f"tepSpec{key}InSample": f(r["f1_tau_in_sample"], 5), f"tepSpec{key}OtherHalf": f(r["f1_tau_from_other_half"], 5),
                  f"tepSpec{key}FlagAll": f(r["f1_flag_every_row"], 5), f"tepSpec{key}CellOracle": f(r["f1_cell_oracle_with_sample_index"], 5),
                  f"tepSpec{key}Flagged": pct(r["normal_rows_flagged_share"], 1)})
    m.update(tepSpecTestOtherHalfGain=signed(tds["testing"]["f1_tau_from_other_half"] - tds["testing"]["f1_flag_every_row"], 5))

    # Algorithm 1 on a case that should pass: uncalibrated file, per-row labels from the generator (scripts/audit_iot_per_row.py)
    apr = load("audit_iot_per_row.json")
    sw2 = apr["oracle_sweep"]
    m.update(iotPassMixedRuns=str(apr["first_diagnostic"]["mixed_runs"]), iotPassRuns=str(apr["first_diagnostic"]["runs"]),
             iotPassConflicts=word(apr["fingerprints"]["conflicting_inputs"]),
             iotPassEta=f(apr["severity"]["eta_squared"]), iotPassResid=signed(apr["severity"]["residual_r2_out_of_run"], 4),
             iotPassFlagAll=f(sw2["flag_every_row_f1"]), iotPassScen=f(sw2["scenario"]["out_of_group_f1"]),
             iotPassTime=f(sw2["elapsed_time"]["out_of_group_f1"]), iotPassScenTime=f(sw2["scenario_x_elapsed_time"]["out_of_group_f1"]),
             iotPassScenStep=f(sw2["scenario_x_step"]["out_of_group_f1"]),
             iotPassEfAuc=f(apr["event_free"]["auc"], 3), iotPassEfP=f(apr["event_free"]["p_value"], 3),
             iotPassEfNullQ=f(apr["event_free"]["null_q95"], 3), iotPassPositives=thousands(apr["positives"]))

    # CWRU: eta squared by class and by recording (scripts/cwru_eta.py)
    ce = load("cwru_eta.json")
    m.update(cwruEtaClassMedian=f(ce["by_class"]["median"], 3), cwruEtaRecMedian=f(ce["by_recording"]["median"], 3),
             cwruEtaGapMedian=f(ce["gap_median"], 3), cwruEtaRmsClass=f(ce["rms_by_class"], 3),
             cwruEtaRmsRec=f(ce["rms_by_recording"], 3), cwruEtaBands=str(ce["bands"]))

    # Refit forest, with and without the calibrated channels (scripts/iot_forest_ablation.py)
    fa_ = load("iot_forest_ablation.json")["scores"]
    m.update(iotForestCalAll=f(fa_["calibrated|generator_columns"]["f1"]),
             iotForestCalNoCal=f(fa_["calibrated|generator_columns_without_calibrated"]["f1"]),
             iotForestCalOnlyCal=f(fa_["calibrated|calibrated_channels_only"]["f1"]),
             iotForestUncAll=f(fa_["uncalibrated|generator_columns"]["f1"]),
             iotForestUncNoCal=f(fa_["uncalibrated|generator_columns_without_calibrated"]["f1"]),
             iotForestUncOnlyCal=f(fa_["uncalibrated|calibrated_channels_only"]["f1"]),
             iotForestCalNoCalBalAcc=f(fa_["calibrated|generator_columns_without_calibrated"]["balanced_accuracy"]))
    # Forest on the calibrated channels only, file before calibration: it flags every row (recall 1, precision =
    # positive share), so its F1 is that of flagging every row on the descriptor's split
    fl_ = fa_["uncalibrated|calibrated_channels_only"]
    assert fl_["recall"] == 1.0 and abs(fl_["precision"] - fl_["accuracy"]) < 1e-12
    m["iotForestFlagAll"] = f(fl_["f1"])

    # SKAB: inference by experiment family (scripts/skab_family.py)
    sf_ = load("skab_family.json")
    lofo = sf_["leave_one_family_out"]
    m.update(skabFamStratLo=f(sf_["stratified_bootstrap_95"][0], 3), skabFamStratHi=f(sf_["stratified_bootstrap_95"][1], 3),
             skabFamClusterLo=f(sf_["cluster_bootstrap_95"][0], 3), skabFamClusterHi=f(sf_["cluster_bootstrap_95"][1], 3),
             skabFamClusters=str(sf_["clusters"]), skabFamValveOne=str(sf_["families"]["valve1"]),
             skabFamLofo=f(lofo["pooled_f1"]), skabFamLofoOther=f(lofo["per_family"]["other"]),
             skabFamLofoValveOne=f(lofo["per_family"]["valve1"]), skabFamLofoValveTwo=f(lofo["per_family"]["valve2"]),
             skabFamFlagAllOther=f(lofo["flag_all_per_family"]["other"]), skabFamBoot=thousands(sf_["n_boot"]))

    # Table of every model, hyperparameter and threshold of the confirmation steps (scripts/model_table.py)
    mt = load("model_table.json")["rows"]

    def fmt_model(mm):
        if isinstance(mm, list):
            return "; ".join(fmt_model(x) for x in mm)
        if "class" in mm:
            kv = ", ".join(f"{k}={v}" for k, v in mm.items() if k != "class")
            return f"{mm['class']}({kv})"
        return "; ".join(f"{k}: {fmt_model(v)}" for k, v in mm.items())

    esc2 = lambda x: str(x).replace("_", "\\_").replace("%", "\\%")
    rows_mt = ["\\begin{tabular}{>{\\raggedright\\arraybackslash}p{2.8cm}>{\\raggedright\\arraybackslash}p{6.0cm}"
               ">{\\raggedright\\arraybackslash}p{3.0cm}>{\\raggedright\\arraybackslash}p{2.6cm}}", "\\toprule",
               "Step & Model and settings (non-default) & Split & Decision \\\\", "\\midrule"]
    def fmt_top(mm):
        # one line per model (and per configuration of a grid) in the cell; the steps of a pipeline stay joined by "; "
        nl = " \\newline "
        lines = lambda v: nl.join(fmt_model(x) for x in v) if isinstance(v, list) else fmt_model(v)
        if isinstance(mm, list) or "class" in mm:
            return lines(mm)
        return nl.join(f"{k}: {lines(v)}" for k, v in mm.items())

    for i_mt, r in enumerate(mt):
        if i_mt:
            rows_mt.append("\\addlinespace[4pt]")
        cells_mt = [esc2(x) for x in (r["step"], fmt_top(r["model"]), r["split"], r["decision"])]
        cells_mt[1] = cells_mt[1].replace("(", "(\\allowbreak{}")
        rows_mt.append(" & ".join(cells_mt) + " \\\\")
    tables["model_table"] = "\n".join(rows_mt + ["\\bottomrule", "\\end{tabular}"])

    # Danger: pooled out-of-fold F1 against the pooled ceiling, and the ceiling per fold (scripts/iot_danger_pooled.py)
    dp = load("iot_danger_pooled.json")
    best = dp["best_pooled_model"]
    m.update(iotDangerPooledBest=f(dp["models"][best]["pooled_oof_f1"]), iotDangerPooledBestModel=best,
             iotDangerPooledCeil=up(dp["pooled_in_sample_ceiling"]), iotDangerPooledOracleOOF=f(dp["pooled_out_of_fold_oracle"]),
             iotDangerFoldCeilMin=up(min(dp["fold_in_sample_ceilings"])), iotDangerFoldCeilMax=up(max(dp["fold_in_sample_ceilings"])),
             iotDangerFoldsAbove=word(sum(v["folds_above_in_sample_ceiling"] for v in dp["models"].values())),
             iotDangerFoldsTotal=word(len(dp["models"]) * len(dp["fold_in_sample_ceilings"])),
             iotDangerPooledWorst=f(min(v["pooled_oof_f1"] for v in dp["models"].values())))

    # Permutation tests at the floor, rerun with 1,000 draws and a logistic regression (scripts/perm_floor_1000.py)
    pf = load("perm_floor_1000.json")
    B = pf["n_permutations"]
    m.update(permThousand=thousands(B), permThousandFloor=f(1 / (B + 1), 4),
             permThousandFloorFrac=f"\\ensuremath{{1/{thousands(B + 1)}}}")
    # The paper reports one set of results (gradient boosting, few draws); the rerun only checks the floor of p:
    # every test at the floor gives p = 1/(B+1), and the test on the file before calibration still does not reject
    # SHAD March-April: the logistic-regression rerun does not reject; the paper says so
    held = ("iot_calibrated_before_window", "cwru_path_resampled", "shad_first_30_minutes", "voraus_setting_measured")
    assert all(pf[k]["p_value"] == 1 / (B + 1) for k in held)
    rma, ru = pf["shad_first_30_minutes_march_april"], pf["iot_uncalibrated_before_window"]
    assert rma["p_value"] > 0.05 and ru["p_value"] > 0.05, (rma, ru)
    assert sem["p_value"] == 1 / (1 + se["n_permutations"])     # the original run (gradient boosting) at the floor
    m.update(permFloorTests=word(len(held) + 1), permFloorHeld=word(len(held)).capitalize(),
             permShadMaAuc=f(rma["auc"], 3), permShadMaP=f(rma["p_value"], 3), permIotUncP=f(ru["p_value"], 2))

    # SKAB: classifiers tuned inside each fold, window features (scripts/skab_supervised_tuned.py)
    st_ = load("skab_supervised_tuned.json")
    key_ = {"sensors_windowed|LightGBM": "WinLgbm", "sensors_windowed|RandomForest": "WinRf",
            "sensors_windowed_plus_time|LightGBM": "WinTimeLgbm", "sensors_windowed_plus_time|RandomForest": "WinTimeRf"}
    for k, mk in key_.items():
        m.update({f"skabTuned{mk}": f(st_["results"][k]["pooled_f1"])})
    sens_best = max(st_["results"][k]["pooled_f1"] for k in key_ if k.startswith("sensors_windowed|"))
    time_best = max(st_["results"][k]["pooled_f1"] for k in key_ if k.startswith("sensors_windowed_plus_time|"))
    clock = load("skab_paired_test.json")["pooled_f1_clock_loeo"]
    assert sens_best < clock
    m.update(skabTunedSensorsBest=f(sens_best), skabTunedTimeBest=f(time_best),
             skabTunedFeatures=str(st_["features"]["sensors_windowed"]),
             skabTunedGridLgbm=word(len(st_["grid"]["LightGBM"])), skabTunedGridRf=word(len(st_["grid"]["RandomForest"])))
    # Difference lags and rolling windows of the features, read from scripts/skab_supervised_tuned.py
    import re as _re2
    _mt = _re2.search(r"^DIFFS, WINDOWS = \(([\d, ]+)\), \(([\d, ]+)\)",
                      open(os.path.join(audit, "scripts", "skab_supervised_tuned.py")).read(), _re2.M)
    _dfs, _wns = [int(x) for x in _mt.group(1).split(",")], [int(x) for x in _mt.group(2).split(",")]
    assert len(_dfs) == 2 and len(_wns) == 3
    assert st_["features"]["sensors_windowed"] == sch["n_sensors"] * (1 + len(_dfs) + 2 * len(_wns))
    assert len(st_["grid"]["LightGBM"]) == len(st_["grid"]["RandomForest"])
    m.update(skabTunedDiffA=word(_dfs[0]), skabTunedDiffB=word(_dfs[1]),
             skabTunedWinA=str(_wns[0]), skabTunedWinB=str(_wns[1]), skabTunedWinC=str(_wns[2]))
    # Main rule (width chosen inside each fold) and schedule rule minus the best sensor classifier, bootstrap by
    # experiment; paired test of the main rule against flagging every row (scripts/skab_schedule_rule.py)
    assert abs(sr_["tuned_sensors_pooled_f1"] - sens_best) < 1e-12, (sr_["tuned_sensors_pooled_f1"], sens_best)
    nm, smn = sr_["nested_minus_sensors"], sr_["schedule_minus_sensors"]
    assert abs(nm["diff"] - (ne["pooled_f1"] - sens_best)) < 1e-12 and nm["boot_low"] > 0 and smn["boot_low"] > 0
    m.update(skabNestedMinusSensors=f(nm["diff"]), skabNestedMinusSensorsLow=f(nm["boot_low"], 3),
             skabNestedMinusSensorsHigh=f(nm["boot_high"], 3),
             skabScheduleMinusSensors=f(smn["diff"]), skabScheduleMinusSensorsLow=f(smn["boot_low"], 3),
             skabScheduleMinusSensorsHigh=f(smn["boot_high"], 3), skabRuleBoot=thousands(sr_["n_boot"]))
    nv = sr_["nested_vs_flag_all"]
    assert nv["p"] < 1e-3 and nv["n_resamples"] == sk["n_experiments"]
    m.update(skabNestedPairedDiff=f(nv["mean_diff"], 3), skabNestedPairedLow=f(nv["ci95_low"], 3),
             skabNestedPairedHigh=f(nv["ci95_high"], 3), skabNestedWilcoxonP=pval(nv["wilcoxon_p"]),
             skabNestedWins=str(nv["experiments_rule_better"]),
             skabNestedBootLow=f(sr_["nested_pooled_f1_boot"][0], 3), skabNestedBootHigh=f(sr_["nested_pooled_f1_boot"][1], 3))
    # The schedule span equals the in-sample label-optimal rule at these bin widths, and the family-held-out rule
    sw_ = sr_["schedule_window_s"]
    match_ = [r["bin_width_s"] for r in sk["clock_oracle_test_rows"]
              if list(map(float, r["in_sample_flagged_span_s"])) == list(map(float, sw_))
              and abs(r["in_sample_f1"] - sr_["schedule_rule_pooled_f1"]) < 1e-12]
    assert match_ == [30, 60], match_
    assert abs(sf_["leave_one_family_out"]["pooled_f1"] - sr_["schedule_rule_pooled_f1"]) < 1e-12
    m.update(skabScheduleMatchWidths=" and ".join(str(w) for w in match_))
    # In how many folds LightGBM (sensors) picks the lowest threshold of its grid: the lower edge of the grid binds
    thr_lo_ = min(st_["thresholds"])
    lg_thr_ = st_["results"]["sensors_windowed|LightGBM"]["threshold_counts"]
    assert sum(lg_thr_.values()) == st_["experiments"] == sk["n_experiments"]
    assert min(float(k) for k in lg_thr_) >= thr_lo_ - 1e-12
    m.update(skabTunedLgbmLowThr=str(sum(v for k, v in lg_thr_.items() if abs(float(k) - thr_lo_) < 1e-12)))

    # Number of tests of the audit package, counted statically from the test files (no package code is run)
    import re
    src = open(os.path.join(audit, "tests", "test_diagnostics.py")).read()
    n_def = len(re.findall(r"^def test_", src, flags=re.M))
    param = re.findall(r"@pytest\.mark\.parametrize\([^)]*range\((\d+)\)\)\s*\ndef (test_\w+)", src)
    n_cases = n_def + sum(int(n) - 1 for n, _ in param)
    brute = [int(n) for n, name in param if "brute_force" in name]
    assert len(brute) == 1
    m.update(auditTests=str(n_cases), auditBruteForceCases=str(brute[0]))
    # Software versions read from requirements.txt, the one environment file for every script, notebook and test
    req = open(os.path.join(audit, "requirements.txt")).read()
    pins = dict(re.findall(r"^([A-Za-z0-9_.-]+)==([0-9.]+)\s*$", req, flags=re.M))
    m.update(swPython=re.search(r"^# Python (\d+\.\d+)\.", req, flags=re.M).group(1),
             swNumpy=pins["numpy"], swPandas=pins["pandas"], swScipy=pins["scipy"], swSklearn=pins["scikit-learn"],
             swLightgbm=pins["lightgbm"], swXgboost=pins["xgboost"])
    import ast
    src = open(os.path.join(audit, "tests", "test_event_free.py")).read()
    n_ef = len(re.findall(r"^def test_", src, flags=re.M))
    for lst in re.findall(r"@pytest\.mark\.parametrize\(\s*\"[^\"]*\",\s*(\[[^\]]*\])\s*\)\s*\ndef test_", src):
        n_ef += len(ast.literal_eval(lst)) - 1
    m.update(auditEventFreeTests=word(n_ef))

    m.update(CITED)
    return m, tables


def main(audit, schedule_path):
    m, tables = compute(audit, schedule_path)
    # ------------------------------------------------------------------ write files
    lines = ["% Generated by scripts/make_numbers.py from label-audit/results and generated/skab_schedule.json.",
             "% Do not edit by hand: rerun the script."]
    for k in sorted(m):
        assert k.isalpha(), k
        lines.append(f"\\newcommand{{\\{k}}}{{{m[k]}}}")
    with open("numbers.tex", "w") as fh:
        fh.write("\n".join(lines) + "\n")
    for name, body in tables.items():
        with open(os.path.join("generated", f"{name}.tex"), "w") as fh:
            fh.write("% Generated by scripts/make_numbers.py; do not edit by hand\n" + body + "\n")
    print(f"{len(m)} macros, {len(tables)} tables")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
