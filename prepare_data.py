import pandas as pd

# Load the original dataset
file_path = "data/sample_superstore.csv"
df = pd.read_csv(file_path, encoding="latin1")

# Convert Order Date from text into a date format
df["Order Date"] = pd.to_datetime(df["Order Date"])

# Group sales by month
monthly_sales = (
    df.groupby(pd.Grouper(key="Order Date", freq="MS"))["Sales"]
    .sum()
    .reset_index()
)

# Rename the columns
monthly_sales.columns = ["Month", "Total Sales"]

# Display the monthly sales
print("\n===== MONTHLY SALES DATA =====")
print(monthly_sales.to_string(index=False))

# Display the number of months
print("\n===== NUMBER OF MONTHS =====")
print("Total months:", len(monthly_sales))

# Save the prepared data
monthly_sales.to_csv("data/monthly_sales.csv", index=False)

print("\nMonthly sales data successfully saved!")