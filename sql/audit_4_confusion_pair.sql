-- emergency_stop vs obstacle_near: close sensors, far-apart labels.
SELECT scenario_name,
       ROUND(AVG(min_lidar_distance_m), 3)            AS lidar_min,
       ROUND(AVG(obstacle_density), 3)                AS obst_density,
       ROUND(AVG(anomaly_severity), 3)                AS mu,
       ROUND(100.0 * SUM(severity_high) / COUNT(*), 1) AS danger_pct
FROM sensors
WHERE scenario_name IN ('emergency_stop', 'obstacle_near')
GROUP BY scenario_name;
