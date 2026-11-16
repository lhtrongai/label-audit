-- Per-run label purity: the per-run label is constant inside every run, the
-- per-timestamp danger label is not.
WITH r AS (SELECT run_id, COUNT(DISTINCT anomaly_label) AS lbl,
                          COUNT(DISTINCT severity_high) AS sev
           FROM sensors GROUP BY run_id)
SELECT 'anomaly_label' AS target,
       SUM(lbl = 1) AS pure_runs, SUM(lbl > 1) AS mixed_runs FROM r
UNION ALL
SELECT 'severity_high', SUM(sev = 1), SUM(sev > 1) FROM r;
