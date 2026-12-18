import sqlite3
import pandas as pd

con = sqlite3.connect("data/sales.db")

for i, chunk in enumerate(pd.read_csv("data/train.csv", chunksize=500_000)):
    chunk.to_sql("sales", con, if_exists="replace" if i == 0 else "append", index=False)
    print(f"loaded chunk {i+1}")

con.execute("CREATE INDEX IF NOT EXISTS idx_series ON sales(store_id, item_id, date)")
con.commit()

checks = {
    "total rows (expect 4,565,000)": "SELECT COUNT(*) FROM sales",
    "number of series": "SELECT COUNT(*) FROM (SELECT 1 FROM sales GROUP BY store_id, item_id)",
    "duplicates (expect 0)": "SELECT COUNT(*) FROM (SELECT 1 FROM sales GROUP BY store_id, item_id, date HAVING COUNT(*) > 1)",
    "negative sales or null price (expect 0)": "SELECT COUNT(*) FROM sales WHERE sales < 0 OR price IS NULL",
    "series with wrong day count (expect 0)": "SELECT COUNT(*) FROM (SELECT 1 FROM sales GROUP BY store_id, item_id HAVING COUNT(*) <> 1826)",
    "promo vs non-promo (promo, rows, avg sales, avg price)": "SELECT promo, COUNT(*), ROUND(AVG(sales),2), ROUND(AVG(price),2) FROM sales GROUP BY promo",
}
for name, q in checks.items():
    print(name, "->", con.execute(q).fetchall())