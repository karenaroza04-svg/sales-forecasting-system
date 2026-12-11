import pandas as pd

# Load the sales dataset
file_path = "data/sample_superstore.csv"
df = pd.read_csv(file_path, encoding="latin1")

# Display the first five records
print("\n===== FIRST FIVE RECORDS =====")
print(df.head())

# Display dataset information
print("\n===== DATASET INFORMATION =====")
print(df.info())

# Count the rows and columns
print("\n===== DATASET SIZE =====")
print("Number of records:", df.shape[0])
print("Number of columns:", df.shape[1])

# Display column names
print("\n===== COLUMN NAMES =====")
print(df.columns.tolist())

# Check for missing values
print("\n===== MISSING VALUES =====")
print(df.isnull().sum())