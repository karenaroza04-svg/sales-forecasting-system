import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# Load prepared monthly sales data
df = pd.read_csv("data/monthly_sales.csv")

# Convert Month column into date format
df["Month"] = pd.to_datetime(df["Month"])

# Sort data chronologically
df = df.sort_values("Month").reset_index(drop=True)

# Create a time-based feature
df["Month_Number"] = range(1, len(df) + 1)

# Define input (X) and output (y)
X = df[["Month_Number"]]
y = df["Total Sales"]

# Split the data into training and testing sets
X_train = X.iloc[:36]
X_test = X.iloc[36:]

y_train = y.iloc[:36]
y_test = y.iloc[36:]

# Create the Linear Regression model
model = LinearRegression()

# Train the model
model.fit(X_train, y_train)

# Generate predictions for the test data
y_pred = model.predict(X_test)

# Evaluate model performance
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

# Display model evaluation results
print("\n===== MODEL TRAINING RESULTS =====")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("\n===== MODEL EVALUATION =====")
print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"R-squared (R2): {r2:.4f}")

# Display actual vs predicted sales
results = pd.DataFrame({
    "Month": df["Month"].iloc[36:],
    "Actual Sales": y_test.values,
    "Predicted Sales": y_pred
})

print("\n===== ACTUAL VS PREDICTED SALES =====")
print(results.to_string(index=False))

# Save the trained model
import joblib
joblib.dump(model, "sales_prediction_model.pkl")

print("\nModel successfully trained and saved!")