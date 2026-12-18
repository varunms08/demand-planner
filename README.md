# Demand Forecasting and Inventory Planner

Forecasts daily retail demand, converts forecast error into safety stock and
reorder points, and plans supply with a linear program.

## Data
4.565M rows of daily sales, 50 stores x 50 items (2,500 series), 2019-2023.
The data is very clean and regular, so it is almost certainly synthetic. I make
no real-world business claims.

## Pipeline
1. `data_prep.py`: load into SQLite, run data-quality checks (duplicates, gaps, nulls)
2. `queries.sql` / `run_sql.py`: 12 analysis queries (joins, CTEs, window functions, RANK, LAG)
3. `eda.py`: weekday, monthly and promo patterns for one series
4. `models.py`: seasonal naive, moving average, Holt-Winters; WAPE, bias, MASE
5. `sklearn_models.py`: promo-aware linear regression, random forest, gradient boosting
6. `inventory.py`: safety stock and reorder point by service level and lead time
7. `multi_series.py`: 100 random series, exception list
8. `optimize.py` / `plan_from_forecast.py`: PuLP transport LP, shadow prices, infeasibility
9. `app.py`: Streamlit dashboard

## Method notes
- Fixed 28-day horizon. Lag features are at least 28 days back, so there is no leakage.
- Time-based split, never shuffled.
- Promo is used as an input, so it must be known in advance (planned promotions).
- Price was dropped as a feature: within a series it takes two values (promo = flat 20% discount), so it duplicates the promo flag.

## Results (100 random series, one 28-day window, Dec 2023)
| Model | Mean WAPE | Median WAPE | Mean bias |
|---|---|---|---|
| Seasonal naive | 21.6% | 20.0% | -10.1% |
| Holt-Winters | 14.7% | 13.6% | -7.4% |
| Linear regression | 11.0% | 9.8% | -4.9% |

- Linear regression beat seasonal naive in 99 of 100 series and Holt-Winters in 93 of 100.
- Safety stock sized from its errors was 55% lower than from seasonal naive's (95% service, 7-day lead time).
- Promo adds about 50% to demand (21.4 units in the example series).

## Key findings
- The simple linear model beat random forest and gradient boosting. Demand here has a regular structure (weekday, month, flat promo uplift), and trees cannot extrapolate into a seasonal upswing.
- Of 20 flagged series, most had high WAPE but still beat the benchmark (MASE < 1). These are noisy, low-volume series. The few with large bias or MASE > 1 are the real model problems.
- In the LP, the shadow prices predicted the cost change between two plans exactly (21,204), because the same constraints stayed binding.

## Limitations
- One test window (December) only, and all models still under-forecast it.
- Synthetic data. The LP setup (store groups as warehouses, capacity at 120% of forecast) is my assumption.
- Safety stock sigma comes from 28 error values and assumes independent daily errors. It gives a cycle service level, not a fill rate.
- The forecast-based plan leaves about 5% of actual demand unserved. Planning on forecast plus safety stock is the next step.

## Next steps
Rolling-window backtests, all 2,500 series, per-series model selection with a validation window, planning on forecast plus safety stock.

## Run it
pip install -r requirements.txt
python data_prep.py
streamlit run app.py