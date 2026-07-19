# =============================================================================
# CCZG506 Assignment - Data Pipeline: Data Preprocessing (Activity 1.3)
# Zoo Animal Classification Dataset
# =============================================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import warnings
warnings.filterwarnings('ignore')

# -----------------------------------------------------------------------------
# Step 1: Load the Dataset
# -----------------------------------------------------------------------------
print("=" * 60)
print("STEP 1: Loading Dataset")
print("=" * 60)

# Load zoo dataset
df = pd.read_csv('zoo.csv')
class_df = pd.read_csv('class.csv')

print(f"Dataset Shape: {df.shape}")
print(f"Number of Records: {len(df)}")
print(f"Number of Features: {len(df.columns)}")
print(f"\nFirst 5 rows:")
print(df.head())

# -----------------------------------------------------------------------------
# Step 2: Summary Statistics
# -----------------------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 2: Summary Statistics")
print("=" * 60)
print(df.describe())

# -----------------------------------------------------------------------------
# Step 3: Data Types
# -----------------------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 3: Data Types")
print("=" * 60)
print(df.dtypes)

# -----------------------------------------------------------------------------
# Step 4: Check Missing Values
# -----------------------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 4: Missing Values Check")
print("=" * 60)
missing_values = df.isnull().sum()
print(missing_values)
print(f"\nTotal Missing Values: {missing_values.sum()}")

# -----------------------------------------------------------------------------
# Step 5: Impute Missing Values (if any)
# -----------------------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 5: Imputing Missing Values")
print("=" * 60)

# Impute missing numeric values with mean
df_processed = df.copy()
df_processed.fillna(df_processed.mean(numeric_only=True), inplace=True)

print(f"Missing values after imputation: {df_processed.isnull().sum().sum()}")

# -----------------------------------------------------------------------------
# Step 6: Feature Separation
# -----------------------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 6: Feature Separation")
print("=" * 60)

# Separate features and target
# animal_name is identifier, class_type is target
X = df_processed.drop(['animal_name', 'class_type'], axis=1)
y = df_processed['class_type']

print(f"Feature columns: {list(X.columns)}")
print(f"Target column: class_type")
print(f"Number of features: {X.shape[1]}")
print(f"\nTarget distribution:")
print(y.value_counts().sort_index())

# -----------------------------------------------------------------------------
# Step 7: Normalize Numeric Columns
# -----------------------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 7: Normalizing Features (MinMaxScaler)")
print("=" * 60)

scaler = MinMaxScaler()
numeric_cols = X.select_dtypes(include='number').columns
X_normalized = X.copy()
X_normalized[numeric_cols] = scaler.fit_transform(X[numeric_cols])

print("Before Normalization (first 3 rows):")
print(X.head(3))
print("\nAfter Normalization (first 3 rows):")
print(X_normalized.head(3))

# -----------------------------------------------------------------------------
# Step 8: Save Preprocessed Data
# -----------------------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 8: Saving Preprocessed Data")
print("=" * 60)

# Combine normalized features with target
df_final = X_normalized.copy()
df_final['class_type'] = y.values
df_final.insert(0, 'animal_name', df_processed['animal_name'].values)

df_final.to_csv('zoo_preprocessed.csv', index=False)
print("Preprocessed data saved to 'zoo_preprocessed.csv'")

# -----------------------------------------------------------------------------
# Summary Statistics for Logging
# -----------------------------------------------------------------------------
print("\n" + "=" * 60)
print("PREPROCESSING SUMMARY (for MLflow logging)")
print("=" * 60)
print(f"Total Records: {len(df_final)}")
print(f"Total Features: {X.shape[1]}")
print(f"Missing Values After Imputation: {df_final.isnull().sum().sum()}")
print(f"Number of Classes: {y.nunique()}")
print("=" * 60)

