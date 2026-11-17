# Data

Nothing in this folder is committed except this file. Raw downloads go to `data_raw/`
(ignored by git).

## Robotic IoT benchmark (case study)

Pilot-Real-Calibrated Indoor Robotic IoT Benchmark Dataset for Edge-Assisted Mobile Robot
Navigation and Anomaly Detection, Zenodo record 20346694, DOI 10.5281/zenodo.20346694,
licence CC BY 4.0.

    python -c "from robotic_iot import data; data.download()"

downloads `robotic_iot_pilot_real_calibrated_with_jetson.zip` (40 MB), checks its MD5
(`6b1c29f3c5e930117c63ecc854b1579a`) and extracts it to `data_raw/robotic_iot/extracted/`.
`scripts/reproduce_iot_pipeline.py` does this on its own when the file is missing. The table
used everywhere is
`data/calibrated/merged_dataset_pilot_real_calibrated_with_jetson.csv`: 120,000 rows,
38 columns, 10 scenarios x 10 runs, each run two robot streams (`robot_id`) of 600 rows
at 2 Hz over the same 300 s.

`scripts/iot_provenance.py` also reads `data/processed/merged_dataset.csv` from the same
archive: the same rows in the same order before the nominal scenario was calibrated to the
pilot recordings. The two files differ only in 11 columns of the `normal_navigation` rows.

Two facts about the file that every script relies on:

- timestamps mix two string formats (`...:00Z` and `...:00.500000Z`) and are shared by
  the two streams of a run, so time order must be taken per `(run_id, robot_id)` from the
  parsed time, never from the string;
- `calibration_reference` is 90 % empty provenance and is dropped, which is why the file
  must be read with `low_memory=False`.
