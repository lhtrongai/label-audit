# label-audit

Three checks to run on a grouped or semi-synthetic benchmark before training anything.
Each takes seconds, needs no model, and answers one question:

| Check | Function | Question |
|---|---|---|
| Label-mixed groups | `label_mixed_groups(labels, groups)` | Is the label constant inside each run, recording or experiment? If so, recognising the group is enough to score perfectly on a row-level split. Passing a row fingerprint as `groups` finds identical inputs with conflicting labels. |
| Eta squared | `eta_squared(target, factor)` | How much of a continuous target's variance does a design factor (scenario, fault type) explain? This is the R2 of an oracle that knows the factor, and an R2 ceiling when the residual carries no signal. |
| Oracle F1 sweep | `oracle_f1_sweep(y, factor)` | What is the best F1 for an oracle that knows the factor and must label every row of a level the same way? The sweep over levels sorted by positive rate is exact. `oracle_f1_out_of_group` picks the levels on other groups. |

## Results on four benchmarks

<!-- summary:start -->
| Benchmark | Label-mixed groups | Eta squared | Oracle ceiling | Verdict |
|---|---|---|---|---|
| Robotic IoT (Zenodo 20346694) | anomaly label by run: 100 pure / 0 mixed | severity by scenario: 0.9774 | severity > 0.7 by scenario: 0.8804 | Label at the wrong unit (per run) and both ceilings below 1: severity is a scenario constant plus noise. |
| Tennessee Eastman, Rieth et al. 2017 | faultNumber by run: 10500 pure / 0 mixed; identical inputs with conflicting labels: 0.1751 of test rows | n/a (no continuous target) | 21-class accuracy ceiling 0.8413 test / 0.9619 train; binary F1 ceiling 0.9756 = flag-every-row 0.9756 | Label at the wrong unit (per run, also on pre-onset rows, which are exact copies of fault-free rows); ceiling below 1 for any model that keeps those rows. |
| SKAB v0.9 | anomaly by experiment: 0 pure / 34 mixed (row-level label, right unit) | n/a (no continuous target) | clock-only oracle, leave-one-experiment-out: 0.9542 vs leaderboard best 0.78; flag-every-row 0.6984 | Label placed by the protocol clock: 29 of 34 anomalies start 600 s after the recording starts. |
| CWRU bearing, 12k drive end, 10 classes | label by recording: 40 pure / 0 mixed; classes backed by one bearing: 10 of 10 | window RMS by recording: 0.9881 (fingerprint check, not a ceiling) | fault-vs-normal by bearing: 1.0000 | Label is a property of the physical bearing and each class has one bearing, so no split tests an unseen bearing; ceiling 1 is reachable by recognising it. |

Checked, not audited further: voraus-AD (2122 samples, label by sample 2122 pure / 0 mixed, which is the unit it is scored at; the file has no recording-time field, so session drift cannot be tested; sample ids are sorted into 13 category blocks and the setting column alone separates the classes (oracle F1 1.0000), so neither may be used as a feature or a split key).
<!-- summary:end -->

## Reproduce

```bash
pip install -e ".[test]"
pytest                                   # synthetic data with known answers

# robotic IoT benchmark, Zenodo 10.5281/zenodo.20346694 (CC BY 4.0)
python scripts/audit_robotic_iot.py PATH/merged_dataset_pilot_real_calibrated_with_jetson.csv

# Tennessee Eastman, Rieth et al. 2017, doi:10.7910/DVN/6C3JR1 (public domain dedication)
python scripts/tep_to_parquet.py RDATA_DIR PARQUET_DIR   # streams the 4 RData files
python scripts/audit_tep.py PARQUET_DIR

# SKAB v0.9, github.com/waico/SKAB (GPL-3.0)
python scripts/audit_skab.py PATH/SKAB/data

# CWRU bearing data, engineering.case.edu/bearingdatacenter (no licence stated)
python scripts/audit_cwru.py MAT_DIR     # files 97-100, 105-108, 118-121, 130-133,
                                         # 169-172, 185-188, 197-200, 209-212,
                                         # 222-225, 234-237

# voraus-AD metadata only, read by HTTP range requests (CC BY-NC-SA 4.0)
python scripts/check_voraus_metadata.py

python scripts/summarize.py              # results/summary.md and the table above
```

Data files are not redistributed here; each script states its source.
