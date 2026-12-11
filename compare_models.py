import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load monthly sales data
df = pd.read_csv("data/monthly_sales.csv")
df["Month"] = pd.to_datetime(df["Month"])
df = df.sort_values("Month").reset_index(drop=True)

# Use the last 12 months as testing data
test = df.iloc[36:].copy()

# Seasonal Naive Forecast:
# Use the same month's sales from the previous year
test["Seasonal Prediction"] = df["Total Sales"].iloc[24:36].values

# Evaluate the seasonal forecast
actual = test["Total Sales"]
predicted = test["Seasonal Prediction"]

mae = mean_absolute_error(actual, predicted)
rmse = np.sqrt(mean_squared_error(actual, predicted))
r2 = r2_score(actual, predicted)

print("\n===== SEASONAL NAIVE MODEL RESULTS =====")
print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R-squared: {r2:.4f}")

print("\n===== ACTUAL VS SEASONAL PREDICTIONS =====")
print(
    test[["Month", "Total Sales", "Seasonal Prediction"]]
    .to_string(index=False)
)