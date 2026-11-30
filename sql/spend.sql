-- Databricks spend by day and product, at list price.
--
-- system.billing.usage has one row per chunk of usage (date, product, units used).
-- system.billing.list_prices has the dollar price per unit for each sku_name; prices
-- change over time, so the join picks the price in force when the usage happened.
-- The billing tables lag by a few hours, so today's figures are incomplete.
--
-- Run from the repo root (starts the SQL warehouse for about a minute, a few cents):
--   databricks experimental aitools tools query "$(cat sql/spend.sql)" --profile DEFAULT
-- or paste into the Databricks SQL editor.

SELECT
  u.usage_date,
  u.billing_origin_product AS product,
  u.sku_name,
  ROUND(SUM(u.usage_quantity), 3) AS dbus,
  ROUND(SUM(u.usage_quantity * p.pricing.default), 2) AS list_cost_usd
FROM system.billing.usage AS u
LEFT JOIN system.billing.list_prices AS p
  ON u.sku_name = p.sku_name
  AND u.cloud = p.cloud
  AND u.usage_unit = p.usage_unit
  AND u.usage_end_time >= p.price_start_time
  AND (p.price_end_time IS NULL OR u.usage_end_time < p.price_end_time)
GROUP BY ALL
ORDER BY u.usage_date, list_cost_usd DESC
