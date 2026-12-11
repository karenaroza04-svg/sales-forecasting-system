import joblib
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ==========================================
# 1. LOAD THE MONTHLY SALES DATA
# ==========================================

df = pd.read_csv("data/monthly_sales.csv")

df["Month"] = pd.to_datetime(df["Month"])
df = df.sort_values("Month").reset_index(drop=True)

# ==========================================
# 2. CREATE TIME-BASED FEATURES
# ==========================================

df["Month_Number"] = np.arange(1, len(df) + 1)
df["Month_Of_Year"] = df["Month"].dt.month

# Previous month's sales
df["Previous_Month_Sales"] = df["Total Sales"].shift(1)

# Sales from the same month in the previous year
df["Previous_Year_Sales"] = df["Total Sales"].shift(12)

# Remove rows without complete historical information
df = df.dropna().reset_index(drop=True)

# ==========================================
# 3. DEFINE FEATURES AND TARGET
# ==========================================

features = [
    "Month_Number",
    "Month_Of_Year",
    "Previous_Month_Sales",
    "Previous_Year_Sales"
]

X = df[features]
y = df["Total Sales"]

# ==========================================
# 4. SPLIT TRAINING AND TESTING DATA
# ==========================================

# The original first 36 months are used for training.
# The last 12 months are used for testing.
X_train = X.iloc[:24]
X_test = X.iloc[24:]

y_train = y.iloc[:24]
y_test = y.iloc[24:]

# ==========================================
# 5. CREATE AND TRAIN THE MODEL
# ==========================================

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    max_depth=5
)

model.fit(X_train, y_train)

# ==========================================
# 6. GENERATE TEST PREDICTIONS
# ==========================================

y_pred = model.predict(X_test)

# ==========================================
# 7. EVALUATE MODEL PERFORMANCE
# ==========================================

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n===== RANDOM FOREST MODEL RESULTS =====")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("\n===== MODEL EVALUATION =====")
print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R-squared: {r2:.4f}")

# ==========================================
# 8. DISPLAY ACTUAL VS PREDICTED SALES
# ==========================================

results = pd.DataFrame({
    "Month": df["Month"].iloc[24:],
    "Actual Sales": y_test.values,
    "Predicted Sales": y_pred
})

print("\n===== ACTUAL VS PREDICTED SALES =====")
print(results.to_string(index=False))

# ==========================================
# 9. DISPLAY FEATURE IMPORTANCE
# ==========================================

importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\n===== FEATURE IMPORTANCE =====")
print(importance.to_string(index=False))

print("\nRandom Forest model training completed!")

# Save the trained Random Forest model
joblib.dump(model, "random_forest_model.pkl")

print("\nRandom Forest model successfully saved!")