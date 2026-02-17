import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

# Load dataset
df = pd.read_csv("SuperStore Sales DataSet.csv")

df["Order Date"] = pd.to_datetime(df["Order Date"], dayfirst=True)

# Feature engineering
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

X = df[features]
y = df["Sales"]

# Train-test split
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.2, random_state=42
# )

split_date = "2020-06-01"

train = df[df["Order Date"] < split_date]
test = df[df["Order Date"] >= split_date]

X_train = train[features]
y_train = train["Sales"]

X_test = test[features]
y_test = test["Sales"]

# Train model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))

print("Random Forest MAE:", mae)
print("Random Forest RMSE:", rmse)
