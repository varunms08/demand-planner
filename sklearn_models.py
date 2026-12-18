import sqlite3
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from models import H, load_series, seasonal_naive, holt_winters, wape, bias, mase

def make_features(df, h=H):
    d = df.copy()
    d["weekday"] = d.index.day_of_week
    d["month"] = d.index.month
    d["lag_h"] = d["sales"].shift(h)                  # lags >= horizon: no leakage
    d["lag_h7"] = d["sales"].shift(h + 7)
    d["roll28"] = d["sales"].shift(h).rolling(28).mean()
    return d.dropna()

def build_X(d):
    X = d[["promo", "lag_h", "lag_h7", "roll28"]].copy()   # price dropped: same signal as promo
    X = X.join(pd.get_dummies(d["weekday"], prefix="wd", dtype=float))
    X = X.join(pd.get_dummies(d["month"], prefix="m", dtype=float))
    return X

if __name__ == "__main__":
    con = sqlite3.connect("data/sales.db")
    df = load_series(con)
    feat = make_features(df)
    X, y = build_X(feat), feat["sales"]
    X_tr, X_te = X.iloc[:-H], X.iloc[-H:]
    y_tr, y_te = y.iloc[:-H], y.iloc[-H:]

    sn = seasonal_naive(df["sales"].iloc[:-H], H).values
    preds = {
        "Seasonal naive": sn,
        "Holt-Winters": holt_winters(df["sales"].iloc[:-H], H).values,
    }
    models = {
        "Linear regression": LinearRegression(),
        "Random forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=5, random_state=0, n_jobs=-1),
        "Gradient boosting": GradientBoostingRegressor(random_state=0),
    }
    for name, m in models.items():
        m.fit(X_tr, y_tr)
        preds[name] = m.predict(X_te)

    yt = y_te.values
    rows = [{"model": n, "WAPE %": round(wape(yt, f), 1), "Bias %": round(bias(yt, f), 1),
             "MASE": round(mase(yt, f, sn), 2)} for n, f in preds.items()]
    print(pd.DataFrame(rows).to_string(index=False))

    # promo coefficient from the linear model
    lr = models["Linear regression"]
    print("\nPromo coefficient (extra units on a promo day):",
          round(lr.coef_[list(X.columns).index("promo")], 1))

    # promo vs non-promo error for each model
    mask = X_te["promo"].values == 1
    print(f"\nTest window: {mask.sum()} promo days, {(~mask).sum()} non-promo days")
    if mask.sum() > 0:
        for n, f in preds.items():
            print(f"{n:18s} WAPE promo {wape(yt[mask], f[mask]):5.1f} | non-promo {wape(yt[~mask], f[~mask]):5.1f}")