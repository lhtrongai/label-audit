-- Per-scenario severity constants; only scenarios that ever cross 0.7 are returned.
SELECT scenario_name,
       ROUND(AVG(anomaly_severity), 3)             AS mu,
       ROUND(MIN(anomaly_severity), 3)             AS sev_min,
       ROUND(MAX(anomaly_severity), 3)             AS sev_max,
       ROUND(100.0 * SUM(severity_high) / COUNT(*), 2) AS danger_pct
FROM sensors GROUP BY scenario_name
HAVING danger_pct > 0
ORDER BY mu DESC;
