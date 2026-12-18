import sqlite3
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LinearRegression
from models import H, load_series
from sklearn_models import make_features, build_X

def inventory_policy(errors, avg_daily_forecast, lead_time=7, service_level=0.95):
    sigma = np.sqrt(np.mean(errors ** 2))     # RMSE: includes bias, slightly conservative
    z = norm.ppf(service_level)
    ss = z * sigma * np.sqrt(lead_time)
    rop = avg_daily_forecast * lead_time + ss
    return {"safety_stock": round(ss), "reorder_point": round(rop)}

if __name__ == "__main__":
    con = sqlite3.connect("data/sales.db")
    df = load_series(con)
    feat = make_features(df)
    X, y = build_X(feat), feat["sales"]

    lr = LinearRegression().fit(X.iloc[:-H], y.iloc[:-H])
    f = lr.predict(X.iloc[-H:])
    errors = y.iloc[-H:].values - f           # out-of-sample errors, not training residuals
    avg_fc = f.mean()

    print(f"Avg daily forecast: {avg_fc:.1f} | daily error (RMSE): {np.sqrt(np.mean(errors**2)):.1f}\n")

    rows = []
    for sl in (0.90, 0.95, 0.99):
        for lt in (3, 7, 14):
            rows.append({"service_level": sl, "lead_time": lt,
                         **inventory_policy(errors, avg_fc, lt, sl)})
    print(pd.DataFrame(rows).to_string(index=False))