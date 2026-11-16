-- Inside a scenario, safe and dangerous rows have the same sensor means.
SELECT scenario_name, severity_high,
       COUNT(*)                          AS n,
       ROUND(AVG(battery_voltage_v), 3)   AS battery,
       ROUND(AVG(cmd_odom_slip_ratio), 4) AS slip,
       ROUND(AVG(cpu_usage_percent), 2)   AS cpu
FROM sensors
WHERE scenario_name IN ('low_battery', 'wheel_slip', 'cpu_stress')
GROUP BY scenario_name, severity_high
ORDER BY scenario_name, severity_high;
