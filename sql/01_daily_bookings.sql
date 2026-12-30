-- Van kanaalniveau naar een rij per markt per dag.
-- Werkt in DuckDB (lokaal) en is geschreven in SQL die BigQuery ook kent.
SELECT
  market,
  date,
  SUM(bookings) AS bookings,
  SUM(CASE WHEN channel = 'direct' THEN bookings ELSE 0 END) AS direct_bookings
FROM raw_bookings
GROUP BY market, date
ORDER BY market, date
