-- 1. Date range and size
SELECT MIN(date) AS first_day, MAX(date) AS last_day, COUNT(DISTINCT store_id) AS stores, COUNT(DISTINCT item_id) AS items FROM sales;

-- 2. Average sales by weekday
SELECT weekday, ROUND(AVG(sales),2) AS avg_sales FROM sales GROUP BY weekday ORDER BY weekday;

-- 3. Total sales by month (all years)
SELECT month, SUM(sales) AS total_sales FROM sales GROUP BY month ORDER BY month;

-- 4. Promo lift by store
SELECT store_id,
       ROUND(AVG(CASE WHEN promo=1 THEN sales END),2) AS promo_avg,
       ROUND(AVG(CASE WHEN promo=0 THEN sales END),2) AS base_avg,
       ROUND(AVG(CASE WHEN promo=1 THEN sales END) / AVG(CASE WHEN promo=0 THEN sales END) - 1, 3) AS lift
FROM sales GROUP BY store_id ORDER BY lift DESC;

-- 5. Promo lift per series (CTE + join), top 10 and series with fewer than 100 promo days excluded (HAVING)
WITH p AS (SELECT store_id, item_id, AVG(sales) AS promo_avg, COUNT(*) AS n FROM sales WHERE promo=1 GROUP BY 1,2),
     b AS (SELECT store_id, item_id, AVG(sales) AS base_avg FROM sales WHERE promo=0 GROUP BY 1,2)
SELECT p.store_id, p.item_id, ROUND(p.promo_avg,1) AS promo_avg, ROUND(b.base_avg,1) AS base_avg,
       ROUND(p.promo_avg / b.base_avg - 1, 3) AS lift
FROM p JOIN b ON p.store_id=b.store_id AND p.item_id=b.item_id
WHERE p.n >= 100
ORDER BY lift DESC LIMIT 10;

-- 6. Share of total sales that happened on promo days
WITH t AS (SELECT SUM(sales) AS total, SUM(CASE WHEN promo=1 THEN sales ELSE 0 END) AS promo_total FROM sales)
SELECT total, promo_total, ROUND(promo_total * 100.0 / total, 2) AS promo_share_pct FROM t;

-- 7. Top 5 items per store (RANK)
WITH t AS (SELECT store_id, item_id, SUM(sales) AS total FROM sales GROUP BY 1,2)
SELECT * FROM (SELECT *, RANK() OVER (PARTITION BY store_id ORDER BY total DESC) AS r FROM t) WHERE r <= 5 AND store_id IN ('store_1','store_2');

-- 8. 7-day moving average for one series
SELECT date, sales, ROUND(AVG(sales) OVER (PARTITION BY store_id, item_id ORDER BY date ROWS BETWEEN 6 PRECEDING AND CURRENT ROW),2) AS ma7
FROM sales WHERE store_id='store_1' AND item_id='item_1' ORDER BY date LIMIT 20;

-- 9. Week-over-week change (LAG), one series
WITH w AS (
  SELECT strftime('%Y-%W', date) AS wk, SUM(sales) AS weekly
  FROM sales WHERE store_id='store_1' AND item_id='item_1' GROUP BY wk)
SELECT wk, weekly, LAG(weekly) OVER (ORDER BY wk) AS prev_week,
       ROUND((weekly - LAG(weekly) OVER (ORDER BY wk)) * 100.0 / LAG(weekly) OVER (ORDER BY wk), 1) AS wow_pct
FROM w ORDER BY wk LIMIT 20;

-- 10. Year-over-year growth by store (LAG)
WITH y AS (SELECT store_id, strftime('%Y', date) AS yr, SUM(sales) AS total FROM sales GROUP BY 1,2)
SELECT store_id, yr, total, ROUND((total - LAG(total) OVER (PARTITION BY store_id ORDER BY yr)) * 100.0 / LAG(total) OVER (PARTITION BY store_id ORDER BY yr), 1) AS yoy_pct
FROM y ORDER BY store_id, yr LIMIT 20;

-- 11. Most volatile series (squared coefficient of variation = variance / mean^2)
SELECT store_id, item_id, ROUND(AVG(sales),1) AS mean_sales,
       ROUND((AVG(sales*sales) - AVG(sales)*AVG(sales)) / (AVG(sales)*AVG(sales)), 3) AS cv_sq
FROM sales GROUP BY 1,2 HAVING AVG(sales) > 0 ORDER BY cv_sq DESC LIMIT 10;

-- 12. Series with the most zero-sales days (intermittent demand)
SELECT store_id, item_id, SUM(CASE WHEN sales=0 THEN 1 ELSE 0 END) AS zero_days
FROM sales GROUP BY 1,2 ORDER BY zero_days DESC LIMIT 10;