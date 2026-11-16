-- Which scenarios own the runs whose danger label changes inside the run.
SELECT i.scenario_name,
       COUNT(*)                   AS n_boundary_runs,
       ROUND(AVG(s.danger_pct), 2) AS avg_danger_pct_in_run
FROM (SELECT run_id, 100.0 * SUM(severity_high) / COUNT(*) AS danger_pct
      FROM sensors GROUP BY run_id
      HAVING danger_pct > 0 AND danger_pct < 100) s
JOIN run_info i ON i.run_id = s.run_id
GROUP BY i.scenario_name ORDER BY n_boundary_runs DESC, i.scenario_name;
