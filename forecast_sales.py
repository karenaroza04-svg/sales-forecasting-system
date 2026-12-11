import pandas as pd
import joblib
import numpy as np

# Load the prepared sales data
df = pd.read_csv("data/monthly_sales.csv")
df["Month"] = pd.to_datetime(df["Month"])
df = df.sort_values("Month").reset_index(drop=True)

# Load the trained Random Forest model
model = joblib.load("random_forest_model.pkl")

# Store historical sales
sales_history = df["Total Sales"].tolist()

# Generate forecasts for the next 12 months
forecasts = []

for month_number in range(49, 61):

    # Determine the month being forecast
    forecast_date = pd.Timestamp("2014-01-01") + pd.DateOffset(
        months=month_number - 1
    )

    month_of_year = forecast_date.month

    # Previous month's sales
    previous_month_sales = sales_history[-1]

    # Sales from the same month in the previous year
    previous_year_sales = sales_history[-12]

    # Prepare the model input
    input_data = pd.DataFrame([{
        "Month_Number": month_number,
        "Month_Of_Year": month_of_year,
        "Previous_Month_Sales": previous_month_sales,
        "Previous_Year_Sales": previous_year_sales
    }])

    # Predict monthly sales
    predicted_sales = model.predict(input_data)[0]

    # Store prediction
    forecasts.append({
        "Month": forecast_date.strftime("%Y-%m"),
        "Predicted Sales": predicted_sales
    })

    # Add prediction to history for the next forecast
    sales_history.append(predicted_sales)

# Display forecast results
forecast_df = pd.DataFrame(forecasts)

print("\n===== 2018 SALES FORECAST =====")
print(forecast_df.to_string(index=False))

# Save forecast results
forecast_df.to_csv("data/sales_forecast_2018.csv", index=False)

print("\n2018 sales forecast successfully saved!")