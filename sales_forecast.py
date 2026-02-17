# import pandas as pd
# import matplotlib.pyplot as plt
# from prophet import Prophet

# # Load dataset (CSV)
# df = pd.read_csv("SuperStore Sales DataSet.csv")

# # Convert date column
# df["Order Date"] = pd.to_datetime(df["Order Date"],dayfirst=True)

# # Aggregate monthly sales
# monthly_sales = (
#     df.groupby(df["Order Date"].dt.to_period("M"))["Sales"]
#     .sum()
#     .reset_index()
# )

# monthly_sales["Order Date"] = monthly_sales["Order Date"].dt.to_timestamp()

# # Prophet format
# prophet_df = monthly_sales.rename(columns={
#     "Order Date": "ds",
#     "Sales": "y"
# })

# # Train model
# model = Prophet()
# model.fit(prophet_df)

# # Predict next 6 months
# future = model.make_future_dataframe(periods=6, freq="ME")
# forecast = model.predict(future)

# # Plot forecast
# model.plot(forecast)
# plt.show()

import pandas as pd
import matplotlib.pyplot as plt
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

# Load dataset
df = pd.read_csv("SuperStore Sales DataSet.csv")

# Convert date column
df["Order Date"] = pd.to_datetime(df["Order Date"], dayfirst=True)

# Aggregate monthly sales
monthly_sales = (
    df.groupby(df["Order Date"].dt.to_period("M"))["Sales"]
    .sum()
    .reset_index()
)

monthly_sales["Order Date"] = monthly_sales["Order Date"].dt.to_timestamp()

# Prophet format
prophet_df = monthly_sales.rename(columns={
    "Order Date": "ds",
    "Sales": "y"
})

# Train/Test split (last 6 months = test)
train = prophet_df[:-6]
test = prophet_df[-6:]

# Train model
model = Prophet()
model.fit(train)

# Predict for test period
future = model.make_future_dataframe(periods=6, freq="ME")
forecast = model.predict(future)

# Extract predictions for test period
predicted = forecast.tail(6)["yhat"].values
actual = test["y"].values

# Evaluation metrics
mae = mean_absolute_error(actual, predicted)
rmse = np.sqrt(mean_squared_error(actual, predicted))

print("MAE:", mae)
print("RMSE:", rmse)

# Plot
model.plot(forecast)
plt.title("Sales Forecast with Evaluation")
plt.show()
