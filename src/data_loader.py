import pandas as pd

# Load the transaction dataset
df = pd.read_csv("data/transactions.csv")

# Display the first five transactions
print(df.head())

# Display the dataset dimensions
print("Dataset shape:", df.shape)
# Display dataset information
print("\nDataset Information:")
df.info()

# Display missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Display statistical summary
print("\nStatistical Summary:")
print(df.describe())

# Display category distribution
print("\nCategory Distribution:")
print(df["category"].value_counts())
# Convert the date column to datetime
df["date"] = pd.to_datetime(df["date"])

# Verify the updated data types
print("\nUpdated Data Types:")
print(df.dtypes)
# Extract date-based features
df["month"] = df["date"].dt.month
df["day"] = df["date"].dt.day
df["day_of_week"] = df["date"].dt.dayofweek

# Identify weekend transactions
df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

# Display the extended dataset
print("\nDataset with New Features:")
print(df.head())

print("\nUpdated Dataset Shape:", df.shape)




