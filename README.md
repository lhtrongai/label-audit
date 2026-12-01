# label-audit

Code, results and audit package for *When Labels Encode the Experimental Design: An Audit
for Grouped and Semi-Synthetic Benchmarks*.

Benchmarks recorded from simulators, test rigs and scripted experiments come with a
documented generator, and a model can score well by recognising that design rather than
the event the label names, even under a correct grouped split. Two forms of this failure
are checked here: a label set for a coarser unit than the row it is scored on, and a cue
other than the event (the protocol clock, a calibration, the unit recorded) that predicts
the label.

## Main findings

<!-- findings:start -->
- **SKAB v0.9: the label is predicted by the protocol clock.** 29 of 34 anomalies start within 2 s of 600 s after the recording starts. A rule read off the documented schedule (minutes 10 to 17 of every recording), with no labels and no sensors, scores F1 0.9559 on the test rows and metric of the repository leaderboard, above every entry (best 0.78); a rule that learns the span from the labels of the other experiments scores 0.9527, and the best classifier we tuned on the sensors with labels reaches 0.8711. The schedule is documented; what is new is its measured consequence.
- **Robotic IoT benchmark (Zenodo 20346694): a per-run label plus calibration of the nominal scenario alone produce the published F1 of 1.000.** Under cross-validation grouped by run, all five classifiers reach F1 = 1.0, as does the published Random Forest. The per-run label also covers the 16.0% of fault rows on which, by the generator script, no fault acts, and only the nominal scenario is calibrated to real recordings: the middleware topic rate is 7.81 Hz in every nominal row and at most 2.49 Hz in every fault row, so one threshold on it gives the same F1. On the rows before calibration the same classifiers reach 0.9408 to 0.9508 with the per-run label (flagging every row: 0.9474), and 0.9877 to 0.9973 with labels set per row from the generator's fault windows. The calibration lifts the other targets too: before it, the same models score scenario macro-F1 0.8362 to 0.8508 and severity R2 0.1133 to 0.2079. Severity is drawn as a scenario constant plus noise after the features, so no model of the features can exceed R2 = 0.9774 (best model 0.8424).
- **Consistency check on two benchmarks with reported flaws.** The audit re-finds the CWRU structure (each of 10 classes backed by one physical bearing) and the Tennessee Eastman pre-onset copies, which bound the 21-class test accuracy of every causal model at 0.8351 and the binary F1 of every deterministic per-sample detector at 0.9948 (flagging every row: 0.9756).
<!-- findings:end -->

Every ceiling holds only for the information it is computed from (one row, or a row and
the earlier rows of its run); the paper states it for each one.

## The audit

Three checks to run on a grouped or semi-synthetic benchmark before training anything.
Each takes seconds, needs no model, and flags a candidate. A fourth, the event-free-row
test, confirms a design cue in the data with one classifier:

| Check | Function | Question |
|---|---|---|
| Label-mixed groups | `label_mixed_groups(labels, groups)` | Is the label constant inside each run, recording or experiment? If so, recognising the group is enough to score perfectly on a row-level split. Passing a row fingerprint as `groups` finds identical inputs with conflicting labels. |
| Eta squared | `eta_squared(target, factor)` | How much of a continuous target's variance does a design factor (scenario, fault type) explain? This is the R2 of an oracle that knows the factor, and an R2 ceiling when the residual carries no signal. |
| Oracle F1 sweep | `oracle_f1_sweep(y, factor)` | What is the best F1 for an oracle that knows the factor and must label every row of a level the same way? The sweep over levels sorted by positive rate is exact. `oracle_f1_out_of_group` picks the levels on other groups. |
| Event-free rows | `event_free_test(X, label, groups, event_free)` | Can the label be predicted on rows where, by the generator, no event acts? Out-of-group AUC against a null that swaps whole groups; above chance means a design cue. Take the rows of both classes at the same positions in their runs, or a drifting quantity creates a false cue. `Finding` records how each result was reached. |

## Results by benchmark

<!-- summary:start -->
| Benchmark | Label-mixed groups | Eta squared | Oracle ceiling | Verdict |
|---|---|---|---|---|
| SKAB v0.9 | anomaly by experiment: 0 pure / 34 mixed (row-level label, right unit) | n/a (no continuous target) | rule read off the documented schedule, no labels or sensors: 0.9559; elapsed-time rule, bins chosen on other experiments: 0.9527; leaderboard best 0.78; flag-every-row 0.6984; best tuned classifier on the sensors 0.8711, on the sensors plus elapsed time 0.9426 | Label predicted by the protocol clock: 29 of 34 anomalies start within 2 s of 600 s. Schedule documented; consequence new. |
| Robotic IoT (Zenodo 20346694) | anomaly label by run: 100 pure / 0 mixed; 16.0% of fault rows have no active fault | severity by scenario: 0.9774 (ceiling, exact by the generator) | danger (severity > 0.7) by scenario: 0.8805; anomaly 1 only through the calibration | Per-run label plus calibration of the nominal scenario only; one calibrated channel gives the published F1. Cues documented; effect new. |
| Tennessee Eastman, Rieth et al. 2017 | faultNumber by run: 10,500 pure / 0 mixed; 17.51% of test rows in identical inputs with conflicting labels | n/a (no continuous target) | 21-class accuracy, causal models: 0.8351 test / 0.9484 train (0.8413 from the pre-onset copies alone); binary F1, deterministic per-sample detectors: 0.9948, flag-every-row 0.9756 | Run-level label also on the pre-onset rows, which copy fault-free rows. Reported; causal bound new. |
| CWRU bearing, 12k drive end | label by recording: 40 pure / 0 mixed; classes backed by one bearing: 10 of 10 | window RMS by recording: 0.9855 (normal recordings resampled to 12 kHz; not a ceiling) | fault-vs-normal by bearing: 1.0 | Label is the identity of the physical bearing; no split tests an unseen bearing. Known. |

Two more benchmarks, examined in the appendix of the paper. voraus-AD (2,122 samples, label by sample 2,122 pure / 0 mixed, the unit it is scored at): the configuration column `setting` alone separates the classes (sorted-sweep F1 1.0), and among the 1,367 normal samples the measured channels identify the setting with balanced accuracy 0.999 (chance 0.200, p ≤ 1/51); the settings lie in five contiguous blocks of sample ids, so setting and recording session cannot be told apart. SHAD (215 series): two label cues confirmed but small (chosen on other series, elapsed time scores F1 0.257 and scenario with elapsed time 0.320, against 0.217 for flagging every row; gains 0.034 and 0.093, corrected resampled t-test with Holm's correction), and on the first 30 minutes, before any failure, the event-free-row test separates the failure (test) series from the nominal (training) series with AUC 0.961 (p ≤ 1/51).
<!-- summary:end -->

## Reproduce

```bash
pip install -r requirements.txt         # the one pinned environment (Python 3.13)
pip install -e . --no-deps
pytest                                   # synthetic data with known answers

# robotic IoT benchmark, Zenodo 10.5281/zenodo.20346694 (CC BY 4.0)
python scripts/audit_robotic_iot.py PATH/merged_dataset_pilot_real_calibrated_with_jetson.csv

# Tennessee Eastman, Rieth et al. 2017, doi:10.7910/DVN/6C3JR1 (public domain dedication)
python scripts/tep_to_parquet.py RDATA_DIR PARQUET_DIR   # streams the 4 RData files
python scripts/audit_tep.py PARQUET_DIR

# SKAB v0.9, github.com/waico/SKAB (GPL-3.0)
python scripts/audit_skab.py PATH/SKAB/data
python scripts/skab_paired_test.py PATH/SKAB/data   # clock rule vs flag-every-row, corrected t-test

# CWRU bearing data, engineering.case.edu/bearingdatacenter (no licence stated)
python scripts/audit_cwru.py MAT_DIR     # files 97-100, 105-108, 118-121, 130-133,
                                         # 169-172, 185-188, 197-200, 209-212,
                                         # 222-225, 234-237

# voraus-AD metadata only, read by HTTP range requests (CC BY-NC-SA 4.0)
python scripts/check_voraus_metadata.py

# SHAD, github.com/scality/shad at commit b5fbc60 (AGPL-3.0), appendix
python -I scripts/audit_shad.py SHAD_REPOSITORY_FOLDER

# confirmation steps (each writes one results/*.json)
python scripts/skab_published_predictions.py PATH/SKAB   # published predictions, paired with the clock rule
python scripts/skab_sensor_clock.py PATH/SKAB            # sensors and the clock, sensor classifier, common rows
python scripts/iot_generator_audit.py ARCHIVE_DIR        # reads the generator script: which ceilings are exact
python scripts/iot_event_free.py                         # event-free-row test, calibrated and uncalibrated file
python scripts/tep_startup.py PARQUET_DIR                # start-up transient after the first ten samples
python scripts/cwru_path.py MAT_DIR_12K MAT_DIR_48K      # 48 kHz acquisition path with the fault held fixed
python scripts/voraus_setting.py PATH/voraus-ad-dataset-100hz.parquet   # setting from the channels
python -I scripts/skab_supervised_tuned.py PATH/SKAB     # tuned sensor classifiers; saves their predictions per row
python -I scripts/skab_schedule_rule.py PATH/SKAB        # rule read off the documented schedule; bootstrap by experiment
python -I scripts/iot_uncalibrated_tasks.py              # danger, scenario and severity on the rows before calibration
python -I scripts/shad_paired_test.py SHAD_REPOSITORY_FOLDER   # corrected t-test of the SHAD label cues
python scripts/audit_findings.py                         # one record per finding, read from results/

python scripts/summarize.py              # results/summary.md and the generated parts of this README
```

Data files are not redistributed here; each script states its source. The code is under the MIT licence (`LICENSE`).

The paper's numbers come from the same results: from `paper/`, run
`python -I scripts/make_numbers.py .. generated/skab_schedule.json` to rewrite
`numbers.tex` and `generated/`, and `python -I scripts/check_numbers.py --final` to find
any number typed by hand. `scripts/summarize.py` reads the same macros, so the README and
the paper print the same values. The journal version for the International Journal of
Prognostics and Health Management is `paper/main_ijphm.tex`, built on the journal's LaTeX
template (`PHMSociety.cls`, APA references through `apacite`) with its own sections in
`paper/sections_ijphm/`; `python -I scripts/check_numbers.py --ijphm --final` checks it.

## Robotic IoT case study

The audit started from one benchmark: the Pilot-Real-Calibrated Indoor Robotic IoT
Benchmark (Zenodo 20346694, CC BY 4.0; see `data/README.md`). Its findings are under Main
findings above. `robotic_iot/` holds the modelling pipeline behind them: four tasks
(anomaly, scenario, severity, and a per-timestamp danger label built for this study),
five regressors and five classifiers, all under cross-validation grouped by run.

| What | Command | Output |
|---|---|---|
| Every pipeline result: CV tables for the four tasks, hold-out, ceilings, SQL, substitution experiments; ends by checking every number printed in an earlier draft of the paper | `python scripts/reproduce_iot_pipeline.py` | `results/iot_pipeline/` |
| Figures | run `notebooks/iot_figures.ipynb` | `results/iot_pipeline/figures/` |
| History features (temporal windows) against the ceilings | `python scripts/temporal_window.py` | `results/temporal/` |
| Corrected resampled t-tests for every comparison | `python scripts/paired_tests.py` | `results/paired/` |
| Where the anomaly score comes from: one-feature rules, rows outside the fault windows against nominal rows, the five classifiers with per-run and per-row labels on the calibrated and the uncalibrated file | `python scripts/iot_provenance.py` | `results/iot_provenance/` |

The first command downloads the dataset when it is missing and takes about 20 minutes on
two CPU cores; fold results are cached, so later runs take a minute unless `--force` is
given.

<!-- check:start -->
The check writes `results/iot_pipeline/check_against_earlier_draft.csv`: 309 of 323 numbers match to the printed decimal, and each of the other 14 carries the reason it differs (library numerics of at most 0.0003, rounding inside the draft, or an error in the draft).
<!-- check:end -->

Layout:

- `robotic_iot/`: loading (`data.py`), the four single-timestamp features
  (`features.py`), the five regressors and five classifiers (`models.py`), run-grouped
  folds and the CV harness (`evaluate.py`), model-free analyses built on `label_audit`
  (`analysis.py`), history features and fault onsets (`temporal.py`), the corrected
  resampled t-test (`paired_tests.py`) and the SQLite view (`sql.py`);
- `sql/`: the label-structure queries, one file each;
- `notebooks/`: figures only;
- `tests/test_robotic_iot.py`: synthetic-data tests with known answers.

Three facts about the file that the code relies on:

- every split is grouped by `run_id`, and each run holds two robot streams of 600 rows
  over the same 300 s, so time order is taken per `(run_id, robot_id)` from the parsed
  timestamp, never from the timestamp string;
- `StratifiedGroupKFold` assigns runs differently from scikit-learn 1.8 on, so the
  environment pins 1.7.2, under which the pipeline folds reproduce;
- only `normal_navigation` is calibrated to the real pilot recordings; the nine fault
  scenarios are not.
