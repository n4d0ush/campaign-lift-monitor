-- Vergelijk elke dag met dezelfde weekdag een week eerder.
-- LAG(x, 7) pakt de waarde van 7 rijen terug binnen dezelfde markt.
-- NULLIF voorkomt delen door nul.
WITH vorige AS (
  SELECT
    market,
    date,
    bookings,
    LAG(bookings, 7) OVER (PARTITION BY market ORDER BY date) AS bookings_week_ago
  FROM daily_bookings
)
SELECT
  market,
  date,
  bookings,
  bookings_week_ago,
  bookings / NULLIF(bookings_week_ago, 0) - 1 AS change_vs_week_ago
FROM vorige
ORDER BY market, date
