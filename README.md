# label-audit

Three checks to run on a grouped or semi-synthetic benchmark before training anything.
Each takes seconds, needs no model, and answers one question. A fourth, the event-free-row
test, confirms a design cue with one classifier:

| Check | Function | Question |
|---|---|---|
| Label-mixed groups | `label_mixed_groups(labels, groups)` | Is the label constant inside each run, recording or experiment? If so, recognising the group is enough to score perfectly on a row-level split. Passing a row fingerprint as `groups` finds identical inputs with conflicting labels. |
| Eta squared | `eta_squared(target, factor)` | How much of a continuous target's variance does a design factor (scenario, fault type) explain? This is the R2 of an oracle that knows the factor, and an R2 ceiling when the residual carries no signal. |
| Oracle F1 sweep | `oracle_f1_sweep(y, factor)` | What is the best F1 for an oracle that knows the factor and must label every row of a level the same way? The sweep over levels sorted by positive rate is exact. `oracle_f1_out_of_group` picks the levels on other groups. |
| Event-free rows | `event_free_test(X, label, groups, event_free)` | Can the label be predicted on rows where, by the generator, no event acts? Out-of-group AUC against a null that swaps whole groups; above chance means a design cue. Take the rows of both classes at the same positions in their runs, or a drifting quantity creates a false cue. `Finding` records how each result was reached. |

## Results on four benchmarks

<!-- summary:start -->
| Benchmark | Label-mixed groups | Eta squared | Oracle ceiling | Verdict |
|---|---|---|---|---|
| Robotic IoT (Zenodo 20346694) | anomaly label by run: 100 pure / 0 mixed | severity by scenario: 0.9774 | severity > 0.7 by scenario: 0.8805 | Label at the wrong unit (per run), and only the nominal scenario is calibrated; severity and danger ceilings below 1 and exact by the generator, which draws severity as a scenario constant plus noise after the features. |
| Tennessee Eastman, Rieth et al. 2017 | faultNumber by run: 10500 pure / 0 mixed; identical inputs with conflicting labels: 0.1751 of test rows | n/a (no continuous target) | 21-class accuracy bound for causal models 0.8351 test / 0.9484 train (0.8413 test from the pre-onset copies alone); binary F1 bound for any deterministic per-sample detector 0.9948 test, flag-every-row 0.9756 | Label at the wrong unit (per run, also on pre-onset rows, which are exact copies of fault-free rows, and on some rows after onset); bounds below 1 for every causal model. |
| SKAB v0.9 | anomaly by experiment: 0 pure / 34 mixed (row-level label, right unit) | n/a (no continuous target) | clock-only oracle, leave-one-experiment-out: 0.9542 vs leaderboard best 0.78; flag-every-row 0.6984; best tuned classifier on the sensors with the same labels 0.8711 (untuned 0.7929) | Label placed by the protocol clock: 29 of 34 anomalies start within 2 s of 600 s after the recording starts. |
| CWRU bearing, 12k drive end, 10 classes | label by recording: 40 pure / 0 mixed; classes backed by one bearing: 10 of 10 | window RMS by recording: 0.9881 (fingerprint check, not a ceiling) | fault-vs-normal by bearing: 1.0000 | Label is a property of the physical bearing and each class has one bearing, so no split tests an unseen bearing; ceiling 1 is reachable by recognising it. |

Checked, not audited further: voraus-AD (2122 samples, label by sample 2122 pure / 0 mixed, which is the unit it is scored at; sample ids are sorted into 13 category blocks and the setting column alone separates the classes (oracle F1 1.0000), so neither may be used as a feature or a split key). Among normal samples the measured channels identify the setting with balanced accuracy 0.999 (chance 0.200, p 0.020), but the settings lie in 5 contiguous blocks of sample ids, so setting and recording session cannot be told apart.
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

# confirmation steps (each writes one results/*.json)
python scripts/skab_published_predictions.py PATH/SKAB   # published predictions, paired with the clock rule
python scripts/skab_sensor_clock.py PATH/SKAB            # sensors and the clock, sensor classifier, common rows
python scripts/iot_generator_audit.py ARCHIVE_DIR        # reads the generator script: which ceilings are exact
python scripts/iot_event_free.py                         # event-free-row test, calibrated and uncalibrated file
python scripts/tep_startup.py PARQUET_DIR                # start-up transient after the first ten samples
python scripts/cwru_path.py MAT_DIR_12K MAT_DIR_48K      # 48 kHz acquisition path with the fault held fixed
python scripts/voraus_setting.py PATH/voraus-ad-dataset-100hz.parquet   # setting from the channels
python scripts/audit_findings.py                         # one record per finding, read from results/

python scripts/summarize.py              # results/summary.md and the table above
```

Data files are not redistributed here; each script states its source.

## Robotic IoT case study

The audit started from one benchmark: the Pilot-Real-Calibrated Indoor Robotic IoT
Benchmark (Zenodo 20346694, CC BY 4.0; see `data/README.md`). Five very different
models all score F1 = 1.0 on its anomaly label, and two design facts combine to give that
score. The label is set per run, so it also marks the 16% of fault rows on which no fault
acts, and only the nominal scenario is calibrated to the pilot recordings, so one
calibrated channel (the middleware topic rate) separates every nominal row from every
fault row. On the same rows before calibration the models score 0.94-0.95, about the score
of flagging every row; with the label set per row from the generator's fault windows they
score 0.986-0.998. On the per-timestamp danger label the best model scores 0.73.
`robotic_iot/` holds the full modelling pipeline behind these numbers.

| What | Command | Output |
|---|---|---|
| Every course-version result: CV tables for the four tasks, hold-out, ceilings, SQL, substitution experiments; ends by checking 323 numbers against the paper | `python scripts/reproduce_course.py` | `results/course/` |
| Figures | run `notebooks/course_figures.ipynb` | `results/course/figures/` |
| History features (temporal windows) against the ceilings | `python scripts/temporal_window.py` | `results/temporal/` |
| Corrected resampled t-tests for every comparison | `python scripts/paired_tests.py` | `results/paired/` |
| Where the anomaly score comes from: one-feature rules, rows outside the fault windows against nominal rows, the five classifiers with per-run and per-row labels on the calibrated and the uncalibrated file | `python scripts/iot_provenance.py` | `results/iot_provenance/` |

The first command downloads the dataset when it is missing and takes about 20 minutes on
two CPU cores; fold results are cached, so later runs take a minute unless `--force` is
given. The check writes `results/course/check_against_paper.csv`: 309 of 323 numbers
match to the printed decimal, and each of the other 14 carries the reason it differs
(library numerics of at most 0.0003, rounding inside the paper, or an error in the paper).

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
  environment pins 1.7.2, under which the course folds reproduce;
- only `normal_navigation` is calibrated to the real pilot recordings; the nine fault
  scenarios are not.
