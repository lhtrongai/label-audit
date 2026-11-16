-- Scenarios whose mean packet loss exceeds 1 %.
SELECT scenario_name,
       ROUND(AVG(packet_loss_percent), 2) AS avg_loss
FROM sensors
GROUP BY scenario_name
HAVING AVG(packet_loss_percent) > 1.0
ORDER BY avg_loss DESC;
