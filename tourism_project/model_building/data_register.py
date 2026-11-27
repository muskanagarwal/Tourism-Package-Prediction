import pandas as pd
import os

RAW_PATH = "tourism_project/data/tourism.csv"

# Check whether dataset exists
if not os.path.exists(RAW_PATH):
    raise FileNotFoundError(
        f"Dataset not found at: {RAW_PATH}"
    )

# Load the raw dataset
df = pd.read_csv(RAW_PATH)

# Validate that the expected columns are present before registering it
expected_columns = ["CustomerID", "ProdTaken", "Age", "TypeofContact", "CityTier", "Occupation", "Gender",
                    "NumberOfPersonVisiting", "PreferredPropertyStar", "MaritalStatus", "NumberOfTrips",
                    "Passport", "OwnCar", "NumberOfChildrenVisiting", "Designation", "MonthlyIncome",
                    "PitchSatisfactionScore", "ProductPitched", "NumberOfFollowups", "DurationOfPitch"]


missing = [c for c in expected_columns if c not in df.columns]
if missing:
    raise ValueError(f"Dataset is missing expected columns: {missing}")

print("All expected columns are present.")

# Print a short summary
print("\nDataset Summary:")
print(df.info())

print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
print("Columns:", list(df.columns))

print("\nFirst 5 rows:")
print(df.head())

print("\nTarget variable distribution:")
print(df["ProdTaken"].value_counts())

print("Dataset registered successfully.")
