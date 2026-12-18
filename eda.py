import sqlite3
import pandas as pd
import matplotlib.pyplot as plt
import os

os.makedirs("figures", exist_ok=True)
con = sqlite3.connect("data/sales.db")
q = "SELECT date, sales, price, promo FROM sales WHERE store_id='store_1' AND item_id='item_1' ORDER BY date"
df = pd.read_sql(q, con, parse_dates=["date"]).set_index("date")

df["weekday"] = df.index.day_of_week   # Monday=0
df["month"] = df.index.month

print(df.groupby("weekday").sales.mean().round(1))
print(df.groupby("month").sales.mean().round(1))
print(df.groupby("promo").agg(sales=("sales", "mean"), price=("price", "mean")).round(2))

fig, ax = plt.subplots(2, 2, figsize=(13, 8))
df.sales.plot(ax=ax[0, 0], alpha=0.4, label="daily")
df.sales.rolling(28).mean().plot(ax=ax[0, 0], label="28-day mean")
ax[0, 0].set_title("Sales over time"); ax[0, 0].legend()

df.groupby("weekday").sales.mean().plot.bar(ax=ax[0, 1], title="Average sales by weekday (Mon=0)")
df.groupby("month").sales.mean().plot.bar(ax=ax[1, 0], title="Average sales by month")
df.groupby("promo").sales.mean().plot.bar(ax=ax[1, 1], title="Promo (1) vs non-promo (0)")

plt.tight_layout()
plt.savefig("figures/eda.png", dpi=120)
plt.show()