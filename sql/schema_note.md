# SQL queries

All queries run against an in-memory SQLite database built by `robotic_iot.sql.build_db`:

- `sensors`: the 120,000 timestamp rows (the columns the queries use, plus `severity_high`).
- `run_info`: one row per run (`run_id`, `scenario_name`, `n_rows`).

The flat source CSV is split into two tables on purpose, so that the per-run versus
per-timestamp distinction sits in the schema. `scripts/reproduce_course.py` runs every
`.sql` file here and writes each result to `results/course/sql/<name>.csv`.

Files `eda_*` are the exploratory queries; files `audit_*` are the five queries of the
SQL appendix of the paper.
