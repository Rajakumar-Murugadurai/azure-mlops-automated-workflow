# =============================================================================
# CCZG506 Assignment - Data Pipeline: Exploratory Data Analysis (Activity 1.4)
# Zoo Animal Classification Dataset
# =============================================================================

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
import warnings
warnings.filterwarnings('ignore')

# Set plot style
plt.style.use('seaborn-v0_8-whitegrid')

# -----------------------------------------------------------------------------
# Step 1: Load the Preprocessed Dataset
# -----------------------------------------------------------------------------
print("=" * 60)
print("STEP 1: Loading Preprocessed Dataset")
print("=" * 60)

df = pd.read_csv('zoo_preprocessed.csv')
class_df = pd.read_csv('class.csv')

print(f"Dataset Shape: {df.shape}")
print(df.head())

# Separate features and target
X = df.drop(['animal_name', 'class_type'], axis=1)
y = df['class_type']

# -----------------------------------------------------------------------------
# Step 2: Correlation Heatmap
# -----------------------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 2: Correlation Heatmap")
print("=" * 60)

plt.figure(figsize=(14, 10))
correlation_matrix = X.corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
            fmt='.2f', linewidths=0.5, annot_kws={'size': 8})
plt.title('Feature Correlation Heatmap - Zoo Dataset', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.show()
print("Correlation heatmap saved to 'correlation_heatmap.png'")

# Print top correlations
print("\nTop 10 Feature Correlations:")
corr_pairs = correlation_matrix.unstack().sort_values(ascending=False)
corr_pairs = corr_pairs[corr_pairs < 1]  # Remove self-correlations
print(corr_pairs.head(10))

# -----------------------------------------------------------------------------
# Step 3: Univariate Analysis - Target Distribution
# -----------------------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 3: Univariate Analysis - Class Distribution")
print("=" * 60)

# Map class numbers to class names
class_names = {1: 'Mammal', 2: 'Bird', 3: 'Reptile', 4: 'Fish',
               5: 'Amphibian', 6: 'Bug', 7: 'Invertebrate'}
y_named = y.map(class_names)

plt.figure(figsize=(10, 6))
class_counts = y_named.value_counts()
colors = sns.color_palette('Set2', n_colors=len(class_counts))
bars = plt.bar(class_counts.index, class_counts.values, color=colors, edgecolor='black')
plt.xlabel('Animal Class', fontsize=12)
plt.ylabel('Count', fontsize=12)
plt.title('Distribution of Animal Classes', fontsize=14, fontweight='bold')
plt.xticks(rotation=45, ha='right')

# Add value labels on bars
for bar, count in zip(bars, class_counts.values):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             str(count), ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.savefig('class_distribution.png', dpi=150, bbox_inches='tight')
plt.show()
print("Class distribution plot saved to 'class_distribution.png'")

print("\nClass Distribution:")
print(y_named.value_counts())

# -----------------------------------------------------------------------------
# Step 4: Bivariate Analysis
# -----------------------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 4: Bivariate Analysis - Feature Relationships")
print("=" * 60)

# Plot: Milk vs Eggs by Class
plt.figure(figsize=(10, 6))
sns.scatterplot(x='milk', y='eggs', hue=y_named, data=df, palette='Set2', s=100, alpha=0.7)
plt.xlabel('Milk (normalized)', fontsize=12)
plt.ylabel('Eggs (normalized)', fontsize=12)
plt.title('Milk vs Eggs by Animal Class', fontsize=14, fontweight='bold')
plt.legend(title='Class', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.savefig('bivariate_milk_eggs.png', dpi=150, bbox_inches='tight')
plt.show()
print("Bivariate plot saved to 'bivariate_milk_eggs.png'")

# Plot: Aquatic vs Predator by Class
plt.figure(figsize=(10, 6))
sns.scatterplot(x='aquatic', y='predator', hue=y_named, data=df, palette='Set2', s=100, alpha=0.7)
plt.xlabel('Aquatic (normalized)', fontsize=12)
plt.ylabel('Predator (normalized)', fontsize=12)
plt.title('Aquatic vs Predator by Animal Class', fontsize=14, fontweight='bold')
plt.legend(title='Class', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.savefig('bivariate_aquatic_predator.png', dpi=150, bbox_inches='tight')
plt.show()
print("Bivariate plot saved to 'bivariate_aquatic_predator.png'")

# -----------------------------------------------------------------------------
# Step 5: Binning - Create Leg Groups
# -----------------------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 5: Binning - Creating Leg Groups")
print("=" * 60)

# Load original data for binning (before normalization)
df_original = pd.read_csv('zoo.csv')

# Bin the 'legs' column into groups
df_original['leg_group'] = pd.cut(df_original['legs'],
                                   bins=[-1, 0, 2, 4, 6, 10],
                                   labels=['No Legs', '1-2 Legs', '3-4 Legs', '5-6 Legs', '7+ Legs'])

print("Leg Group Distribution:")
print(df_original['leg_group'].value_counts())

plt.figure(figsize=(8, 5))
df_original['leg_group'].value_counts().sort_index().plot(kind='bar', color=sns.color_palette('Set3'), edgecolor='black')
plt.xlabel('Leg Group', fontsize=12)
plt.ylabel('Count', fontsize=12)
plt.title('Distribution of Animals by Leg Groups', fontsize=14, fontweight='bold')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('leg_groups_distribution.png', dpi=150, bbox_inches='tight')
plt.show()
print("Leg groups plot saved to 'leg_groups_distribution.png'")

# -----------------------------------------------------------------------------
# Step 6: Feature Encoding (One-Hot Encoding for Leg Groups)
# -----------------------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 6: Feature Encoding")
print("=" * 60)

df_encoded = pd.get_dummies(df_original, columns=['leg_group'], prefix='leg')
print("Encoded columns added:")
print([col for col in df_encoded.columns if col.startswith('leg_')])

# -----------------------------------------------------------------------------
# Step 7: Feature Importance using Random Forest
# -----------------------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 7: Feature Importance Analysis")
print("=" * 60)

# Train Random Forest to get feature importance
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X, y)

# Get feature importance
feature_importance = pd.Series(rf_model.feature_importances_, index=X.columns).sort_values(ascending=False)

print("Feature Importance Ranking:")
print(feature_importance)

# Plot feature importance
plt.figure(figsize=(12, 6))
colors = sns.color_palette('viridis', n_colors=len(feature_importance))
bars = plt.bar(feature_importance.index, feature_importance.values, color=colors, edgecolor='black')
plt.xlabel('Features', fontsize=12)
plt.ylabel('Importance Score', fontsize=12)
plt.title('Feature Importance for Animal Classification (Random Forest)', fontsize=14, fontweight='bold')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150, bbox_inches='tight')
plt.show()
print("Feature importance plot saved to 'feature_importance.png'")

# -----------------------------------------------------------------------------
# Step 8: Summary Statistics
# -----------------------------------------------------------------------------
print("\n" + "=" * 60)
print("EDA SUMMARY")
print("=" * 60)
print(f"Total Animals: {len(df)}")
print(f"Total Features: {X.shape[1]}")
print(f"Number of Classes: {y.nunique()}")
print(f"Most Important Feature: {feature_importance.index[0]}")
print(f"Least Important Feature: {feature_importance.index[-1]}")
print("=" * 60)
print("\nAll EDA visualizations saved successfully!")

