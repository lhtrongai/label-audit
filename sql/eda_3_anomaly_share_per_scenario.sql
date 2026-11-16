-- Share of rows labelled anomalous per scenario: 100 % or 0 %, nothing in between.
SELECT r.scenario_name,
       COUNT(*)                                          AS total_rows,
       SUM(s.anomaly_label)                              AS anomaly_count,
       ROUND(100.0 * SUM(s.anomaly_label) / COUNT(*), 1) AS anomaly_pct
FROM sensors s
JOIN run_info r ON s.run_id = r.run_id
GROUP BY r.scenario_name
ORDER BY anomaly_pct DESC, r.scenario_name;
