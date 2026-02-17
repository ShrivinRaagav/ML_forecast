import pandas as pd

# Load dataset
df = pd.read_csv("SuperStore Sales DataSet.csv")

# Convert date column
df["Order Date"] = pd.to_datetime(df["Order Date"], dayfirst=True)

# Create time-based features
df["year"] = df["Order Date"].dt.year
df["month"] = df["Order Date"].dt.month

# Encode categorical columns
df["Category"] = df["Category"].astype("category").cat.codes
df["Region"] = df["Region"].astype("category").cat.codes
df["Segment"] = df["Segment"].astype("category").cat.codes
df["Ship Mode"] = df["Ship Mode"].astype("category").cat.codes
df["Payment Mode"] = df["Payment Mode"].astype("category").cat.codes

# Select ML features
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

print(X.head())
print(y.head())
