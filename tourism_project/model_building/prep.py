import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv("tourism_project/data/tourism.csv")
print("Original dataset shape:", df.shape)


# Remove the extra index column generated during CSV export, if present
if 'Unnamed: 0' in df.columns or df.columns[0] == '':
    df = df.drop(columns=df.columns[0])

# Exclude the customer identifier since it does not contribute to predictive modeling
if 'CustomerID' in df.columns:
    df = df.drop(columns=['CustomerID'])

# Standardize categorical values to maintain consistency across the dataset
if 'Gender' in df.columns:
    df['Gender'] = df['Gender'].str.strip().replace({'Fe Male': 'Female', 'Fe male': 'Female'})

# Group equivalent marital status categories under a common label
if 'MaritalStatus' in df.columns:
    df['MaritalStatus'] = df['MaritalStatus'].replace({'Unmarried': 'Single'})


# Impute missing entries in the dataset
print("\nProcessing null values...")

# Replace missing numerical values with the median of their respective columns
num_features = df.select_dtypes(include=['number']).columns
for feature in num_features:
    if df[feature].isna().any():
        df[feature] = df[feature].fillna(df[feature].median())

# Replace missing categorical values with the most frequently occurring category
cat_features = df.select_dtypes(include=['object']).columns
for feature in cat_features:
    if df[feature].isna().any():
        df[feature] = df[feature].fillna(df[feature].mode()[0])

# Convert categorical variables into numerical labels
print("\nTransforming categorical features...")

encoder = LabelEncoder()

# Specify the columns that require categorical encoding
categorical_cols = ['TypeofContact', 'Occupation', 'Gender', 'ProductPitched', 'MaritalStatus', 'Designation']

# Apply label encoding to the available categorical columns
for feature in categorical_cols:
    if feature in df.columns:
        df[feature] = encoder.fit_transform(df[feature].astype(str))

X = df.drop(columns=["ProdTaken"])
y = df["ProdTaken"]

print(f"\nFeatures shape: {X.shape}")
print(f"Target shape: {y.shape}")
print(f"Target distribution:\n{y.value_counts()}")

# stratify=y keeps the (imbalanced) failure ratio consistent across splits
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

X_train.to_csv("tourism_project/model_building/X_train.csv", index=False)
X_test.to_csv("tourism_project/model_building/X_test.csv", index=False)
y_train.to_csv("tourism_project/model_building/y_train.csv", index=False)
y_test.to_csv("tourism_project/model_building/y_test.csv", index=False)

print("Data prepared: train/test splits written.")

print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)
