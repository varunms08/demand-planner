import sqlite3, random, os, warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from models import H, load_series, seasonal_naive, holt_winters, wape, bias, mase
from sklearn_models import make_features, build_X
from inventory import inventory_policy

warnings.filterwarnings("ignore")
os.makedirs("results", exist_ok=True)
con = sqlite3.connect("data/sales.db")

random.seed(42)
pairs = [(f"store_{s}", f"item_{i}") for s in range(1, 51) for i in range(1, 51)]
sample = random.sample(pairs, 100)

rows = []
for n, (store, item) in enumerate(sample, 1):
    df = load_series(con, store, item)
    feat = make_features(df)
    X, y = build_X(feat), feat["sales"]

    lr = LinearRegression().fit(X.iloc[:-H], y.iloc[:-H])
    f = lr.predict(X.iloc[-H:])
    yt = y.iloc[-H:].values

    train = df["sales"].iloc[:-H]
    sn = seasonal_naive(train, H).values
    hw = holt_winters(train, H).values

    pol = inventory_policy(yt - f, f.mean(), lead_time=7, service_level=0.95)
    pol_sn = inventory_policy(yt - sn, sn.mean(), lead_time=7, service_level=0.95)

    rows.append({
        "store": store, "item": item,
        "wape_sn": wape(yt, sn), "wape_hw": wape(yt, hw), "wape_lr": wape(yt, f),
        "bias_sn": bias(yt, sn), "bias_hw": bias(yt, hw), "bias_lr": bias(yt, f),
        "mase_lr": mase(yt, f, sn),
        "ss_lr": pol["safety_stock"], "rop_lr": pol["reorder_point"],
        "ss_sn": pol_sn["safety_stock"],
    })
    if n % 20 == 0:
        print(f"{n}/100 done")

res = pd.DataFrame(rows)
res.to_csv("results/series_results.csv", index=False)

summary = pd.DataFrame({
    "Seasonal naive": [res.wape_sn.mean(), res.wape_sn.median(), res.bias_sn.mean()],
    "Holt-Winters": [res.wape_hw.mean(), res.wape_hw.median(), res.bias_hw.mean()],
    "Linear regression": [res.wape_lr.mean(), res.wape_lr.median(), res.bias_lr.mean()],
}, index=["mean WAPE %", "median WAPE %", "mean bias %"]).round(1)
print("\n", summary)

print(f"\nLinear regression beats seasonal naive in {(res.wape_lr < res.wape_sn).mean()*100:.0f}% of series")
print(f"Linear regression beats Holt-Winters in {(res.wape_lr < res.wape_hw).mean()*100:.0f}% of series")
print(f"Safety stock vs seasonal-naive errors: {(1 - res.ss_lr.sum()/res.ss_sn.sum())*100:.0f}% lower")

res["flag_wape"] = res.wape_lr > 15
res["flag_bias"] = res.bias_lr.abs() > 10
res["flag_mase"] = res.mase_lr > 1
res["flagged"] = res[["flag_wape", "flag_bias", "flag_mase"]].any(axis=1)
print(f"\nFlagged: {res.flagged.sum()} of 100 "
      f"(WAPE>15: {res.flag_wape.sum()}, |bias|>10: {res.flag_bias.sum()}, MASE>1: {res.flag_mase.sum()})")

cols = ["store", "item", "wape_lr", "bias_lr", "mase_lr", "ss_lr", "rop_lr"]
print("\nWorst 10 forecasts (review list):")
print(res.sort_values("wape_lr", ascending=False)[cols].head(10).round(1).to_string(index=False))