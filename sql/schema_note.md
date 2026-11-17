# SQL queries

All queries run against an in-memory SQLite database built by `robotic_iot.sql.build_db`:

- `sensors`: the 120,000 timestamp rows (the columns the queries use, plus `severity_high`).
- `run_info`: one row per run (`run_id`, `scenario_name`, `n_rows`).

The flat source CSV is split into two tables on purpose, so that the per-run versus
per-timestamp distinction sits in the schema. `scripts/reproduce_iot_pipeline.py` runs every
`.sql` file here and writes each result to `results/iot_pipeline/sql/<name>.csv`.

`eda_3_anomaly_share_per_scenario.sql` shows the per-run anomaly label (100 % or 0 % per
scenario); the `audit_*` files are the five label-structure queries of the paper.
