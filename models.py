import sqlite3
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

H = 28

def load_series(con, store="store_1", item="item_1"):
    q = "SELECT date, sales, price, promo FROM sales WHERE store_id=? AND item_id=? ORDER BY date"
    df = pd.read_sql(q, con, params=(store, item), parse_dates=["date"]).set_index("date")
    return df.asfreq("D")

def future_index(train, h):
    return pd.date_range(train.index[-1] + pd.Timedelta(days=1), periods=h)

def seasonal_naive(train, h, m=7):
    reps = np.tile(train.values[-m:], int(np.ceil(h / m)))[:h]
    return pd.Series(reps, index=future_index(train, h))

def moving_average(train, h, window=28):
    return pd.Series(train.iloc[-window:].mean(), index=future_index(train, h))

def holt_winters(train, h):
    m = ExponentialSmoothing(train.astype(float), trend="add", damped_trend=True,
                             seasonal="add", seasonal_periods=7).fit()
    return m.forecast(h)

def wape(y, f): return np.abs(y - f).sum() / y.sum() * 100
def bias(y, f): return (f - y).sum() / y.sum() * 100        # + means over-forecast
def mase(y, f, naive_f): return np.abs(y - f).mean() / np.abs(y - naive_f).mean()

if __name__ == "__main__":
    con = sqlite3.connect("data/sales.db")
    y = load_series(con)["sales"]
    train, test = y.iloc[:-H], y.iloc[-H:]     # split by time, never shuffle

    sn = seasonal_naive(train, H)
    forecasts = {
        "Seasonal naive": sn,
        "Moving average (28d)": moving_average(train, H),
        "Holt-Winters": holt_winters(train, H),
    }
    rows = [{"model": name,
             "WAPE %": round(wape(test, f), 1),
             "Bias %": round(bias(test, f), 1),
             "MASE": round(mase(test, f, sn), 2)} for name, f in forecasts.items()]
    print(pd.DataFrame(rows).to_string(index=False))