import sqlite3, random
from sklearn.linear_model import LinearRegression
from models import H, load_series
from sklearn_models import make_features, build_X
from optimize import solve

random.seed(42)
pairs = [(f"store_{s}", f"item_{i}") for s in range(1, 51) for i in range(1, 51)]
sample = random.sample(pairs, 100)

def region(store):                      # three store groups act as warehouses
    n = int(store.split("_")[1])
    return "W1" if n <= 17 else "W2" if n <= 34 else "W3"

con = sqlite3.connect("data/sales.db")
fc = {"W1": 0.0, "W2": 0.0, "W3": 0.0}
act = {"W1": 0.0, "W2": 0.0, "W3": 0.0}
for store, item in sample:
    df = load_series(con, store, item)
    feat = make_features(df)
    X, y = build_X(feat), feat["sales"]
    f = LinearRegression().fit(X.iloc[:-H], y.iloc[:-H]).predict(X.iloc[-H:])
    fc[region(store)] += f.sum()
    act[region(store)] += y.iloc[-H:].sum()

fc = {k: round(v) for k, v in fc.items()}
act = {k: round(v) for k, v in act.items()}
print("Forecast demand:", fc)
print("Actual demand:  ", act)

total = sum(fc.values())
cap = {"P1": round(total * 0.6), "P2": round(total * 0.6)}   # 120% of forecast total
print("Capacity:", cap)

solve(cap, fc, "Plan on forecast demand")
solve(cap, act, "Plan on actual demand")