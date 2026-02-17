import pandas as pd
import numpy as np
from prophet import Prophet
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load dataset
df = pd.read_csv("SuperStore Sales DataSet.csv")
df["Order Date"] = pd.to_datetime(df["Order Date"], dayfirst=True)

# -------------------------
# PROPHET (MONTHLY FORECAST)
# -------------------------
monthly_sales = (
    df.groupby(df["Order Date"].dt.to_period("M"))["Sales"]
    .sum()
    .reset_index()
)

monthly_sales["Order Date"] = monthly_sales["Order Date"].dt.to_timestamp()

prophet_df = monthly_sales.rename(columns={
    "Order Date": "ds",
    "Sales": "y"
})

train_p = prophet_df[:-6]
test_p = prophet_df[-6:]

prophet_model = Prophet()
prophet_model.fit(train_p)

future = prophet_model.make_future_dataframe(periods=6, freq="ME")
forecast = prophet_model.predict(future)

predicted_p = forecast.tail(6)["yhat"].values
actual_p = test_p["y"].values

mae_prophet = mean_absolute_error(actual_p, predicted_p)
rmse_prophet = np.sqrt(mean_squared_error(actual_p, predicted_p))

# -------------------------
# RANDOM FOREST (ML MODEL)
# -------------------------
df["year"] = df["Order Date"].dt.year
df["month"] = df["Order Date"].dt.month

df["Category"] = df["Category"].astype("category").cat.codes
df["Region"] = df["Region"].astype("category").cat.codes
df["Segment"] = df["Segment"].astype("category").cat.codes
df["Ship Mode"] = df["Ship Mode"].astype("category").cat.codes
df["Payment Mode"] = df["Payment Mode"].astype("category").cat.codes

features = [
    "year",
    "month",
    "Quantity",
    "Category",
    "Region",
    "Segment",
    "Ship Mode",
    "Payment Mode"
]

split_date = "2020-06-01"

train = df[df["Order Date"] < split_date]
test = df[df["Order Date"] >= split_date]

X_train = train[features]
y_train = train["Sales"]

X_test = test[features]
y_test = test["Sales"]

rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

rf_predictions = rf_model.predict(X_test)

mae_rf = mean_absolute_error(y_test, rf_predictions)
rmse_rf = np.sqrt(mean_squared_error(y_test, rf_predictions))

# -------------------------
# RESULTS
# -------------------------
print("\nMODEL COMPARISON")
print("-------------------------")
print("Prophet MAE:", mae_prophet)
print("Prophet RMSE:", rmse_prophet)

print("\nRandom Forest MAE:", mae_rf)
print("Random Forest RMSE:", rmse_rf)
