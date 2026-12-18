import sqlite3
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from models import H, load_series, seasonal_naive, holt_winters, wape, bias, mase
from sklearn_models import make_features, build_X
from inventory import inventory_policy

st.set_page_config(page_title="Demand planner", layout="wide")

@st.cache_resource
def get_con():
    return sqlite3.connect("data/sales.db", check_same_thread=False)

@st.cache_data
def run_series(store, item):
    df = load_series(get_con(), store, item)
    train = df["sales"].iloc[:-H]
    feat = make_features(df)
    X, y = build_X(feat), feat["sales"]
    lr = LinearRegression().fit(X.iloc[:-H], y.iloc[:-H])
    test = df["sales"].iloc[-H:]
    fc = pd.DataFrame({
        "Actual": test,
        "Seasonal naive": seasonal_naive(train, H),
        "Holt-Winters": holt_winters(train, H),
        "Linear regression": pd.Series(lr.predict(X.iloc[-H:]), index=test.index),
    })
    history = df["sales"].iloc[-(H + 60):]
    return fc, history

st.title("Demand forecasting and inventory planner")
st.caption("Forecasts are for the last 28 days of data (Dec 2023). Promo flags are treated as known in advance.")

with st.sidebar:
    store = st.selectbox("Store", [f"store_{i}" for i in range(1, 51)])
    item = st.selectbox("Item", [f"item_{i}" for i in range(1, 51)])
    sl = st.slider("Service level", 0.80, 0.99, 0.95, 0.01)
    lt = st.slider("Lead time (days)", 1, 21, 7)

tab1, tab2, tab3 = st.tabs(["Forecast", "Inventory policy", "Exception list"])

fc, history = run_series(store, item)
models_ = ["Seasonal naive", "Holt-Winters", "Linear regression"]
yt = fc["Actual"].values

with tab1:
    chart = pd.DataFrame({"Actual": history}).join(fc[models_])
    st.line_chart(chart)
    rows = [{"Model": m,
             "WAPE %": round(wape(yt, fc[m].values), 1),
             "Bias %": round(bias(yt, fc[m].values), 1),
             "MASE": round(mase(yt, fc[m].values, fc["Seasonal naive"].values), 2)}
            for m in models_]
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption("MASE is scaled against seasonal naive on the test window, so seasonal naive = 1.0. Negative bias = under-forecast.")

with tab2:
    f = fc["Linear regression"].values
    pol = inventory_policy(yt - f, f.mean(), lt, sl)
    pol_sn = inventory_policy(yt - fc["Seasonal naive"].values, fc["Seasonal naive"].mean(), lt, sl)
    c1, c2, c3 = st.columns(3)
    c1.metric("Avg daily forecast", f"{f.mean():.1f}")
    c2.metric("Safety stock", pol["safety_stock"], f"{pol['safety_stock'] - pol_sn['safety_stock']} vs seasonal naive", delta_color="inverse")
    c3.metric("Reorder point", pol["reorder_point"])
    st.caption("Safety stock = z x error std x sqrt(lead time). Cycle service level, not fill rate. Assumes independent daily errors.")

with tab3:
    try:
        res = pd.read_csv("results/series_results.csv")
    except FileNotFoundError:
        st.warning("Run multi_series.py first to create results/series_results.csv")
    else:
        def reason(r):
            if r.mase_lr > 1: return "1. Worse than benchmark"
            if abs(r.bias_lr) > 10: return "2. Biased"
            if r.wape_lr > 15: return "3. Noisy series"
            return "OK"
        res["reason"] = res.apply(reason, axis=1)
        flagged = res[res.reason != "OK"].sort_values(["reason", "wape_lr"], ascending=[True, False])
        st.write(f"{len(flagged)} of {len(res)} sampled series flagged")
        st.dataframe(flagged[["store", "item", "reason", "wape_lr", "bias_lr", "mase_lr"]].round(1), hide_index=True)