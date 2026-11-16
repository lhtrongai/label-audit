-- Mean latency, CPU and packet loss per scenario: each fault marks one channel.
SELECT scenario_name,
       ROUND(AVG(network_latency_ms), 2)  AS avg_latency,
       ROUND(AVG(cpu_usage_percent), 2)   AS avg_cpu,
       ROUND(AVG(packet_loss_percent), 2) AS avg_packet_loss
FROM sensors
GROUP BY scenario_name
ORDER BY avg_latency DESC;
