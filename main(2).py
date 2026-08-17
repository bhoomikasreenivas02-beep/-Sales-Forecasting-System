import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA

DATA_FILE = "sales_forecasting_dataset.csv"
OUTPUT_FILE = "sales_forecast_output.csv"

# Academic/demo forecasting project using synthetic data.
df = pd.read_csv(DATA_FILE, parse_dates=["Date"])
df = df.sort_values("Date")
ts = df.groupby("Date")["Revenue"].sum().sort_index()

# Feature engineering
work = pd.DataFrame({"Revenue":ts})
work["Lag1"] = work["Revenue"].shift(1)
work["Lag7"] = work["Revenue"].shift(7)
work["DayOfWeek"] = work.index.dayofweek
work["Month"] = work.index.month
work = work.dropna()

features = ["Lag1","Lag7","DayOfWeek","Month"]
split = int(len(work)*0.80)
train, test = work.iloc[:split], work.iloc[split:]

# ML models
lr = LinearRegression().fit(train[features], train["Revenue"])
rf = RandomForestRegressor(n_estimators=200, random_state=42).fit(
    train[features], train["Revenue"]
)
lr_pred = lr.predict(test[features])
rf_pred = rf.predict(test[features])

# ARIMA
ar_split = int(len(ts)*0.80)
ar_train, ar_test = ts.iloc[:ar_split], ts.iloc[ar_split:]
arima = ARIMA(ar_train, order=(1,1,1)).fit()
ar_pred = arima.forecast(steps=len(ar_test))

results = pd.DataFrame([
    ["Linear Regression", mean_absolute_error(test["Revenue"],lr_pred),
     mean_squared_error(test["Revenue"],lr_pred)**0.5],
    ["Random Forest", mean_absolute_error(test["Revenue"],rf_pred),
     mean_squared_error(test["Revenue"],rf_pred)**0.5],
    ["ARIMA", mean_absolute_error(ar_test,ar_pred),
     mean_squared_error(ar_test,ar_pred)**0.5]
], columns=["Model","MAE","RMSE"])
print(results.sort_values("RMSE"))

# 30-day future forecast
future = arima.forecast(steps=30)
future_dates = pd.date_range(ts.index[-1] + pd.Timedelta(days=1), periods=30)
forecast = pd.DataFrame({
    "Date": future_dates,
    "Forecast_Revenue": np.round(np.asarray(future),2)
})
forecast.to_csv(OUTPUT_FILE,index=False)
print("Saved:", OUTPUT_FILE)
