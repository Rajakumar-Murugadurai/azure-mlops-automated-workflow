# =============================================================================
# CCZG506 Assignment - COMPLETE Azure ML Notebook
# Zoo Animal Classification - Full Pipeline with MLflow Logging
# =============================================================================
# Upload this notebook to Azure ML Studio
# =============================================================================

# Cell 1: Install Required Packages (Run in Azure ML)
# !pip install mlflow azureml-mlflow

# Cell 2: Import Libraries
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import classification_report, confusion_matrix
import mlflow
import mlflow.sklearn
import warnings
warnings.filterwarnings('ignore')

print("All libraries imported successfully!")

# =============================================================================
# PHASE 1: DATA PIPELINE (Sub-Objective 1 - 6 Marks)
# =============================================================================

# Cell 3: Data Ingestion (Activity 1.2)
print("=" * 60)
print("ACTIVITY 1.2: DATA INGESTION")
print("=" * 60)

# Load datasets (upload these to Azure ML first)
df = pd.read_csv('zoo.csv')
class_df = pd.read_csv('class.csv')

print(f"Zoo Dataset Shape: {df.shape}")
print(f"Number of Records: {len(df)}")
print(f"Number of Features: {len(df.columns)}")
print("\nFirst 5 rows:")
print(df.head())

# Cell 4: Data Preprocessing (Activity 1.3)
print("\n" + "=" * 60)
print("ACTIVITY 1.3: DATA PREPROCESSING")
print("=" * 60)

# Summary statistics
print("\n--- Summary Statistics ---")
print(df.describe())

# Data types
print("\n--- Data Types ---")
print(df.dtypes)

# Check missing values
print("\n--- Missing Values ---")
missing_values = df.isnull().sum()
print(missing_values)
print(f"\nTotal Missing Values: {missing_values.sum()}")

# Impute missing values
df_processed = df.copy()
df_processed.fillna(df_processed.mean(numeric_only=True), inplace=True)
print(f"Missing values after imputation: {df_processed.isnull().sum().sum()}")

# Separate features and target
X = df_processed.drop(['animal_name', 'class_type'], axis=1)
y = df_processed['class_type']

# Normalize features
scaler = MinMaxScaler()
X_normalized = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

print("\n--- Normalization Complete ---")
print("Features normalized using MinMaxScaler")

# Cell 5: Exploratory Data Analysis (Activity 1.4)
print("\n" + "=" * 60)
print("ACTIVITY 1.4: EXPLORATORY DATA ANALYSIS")
print("=" * 60)

# Class names mapping
class_names = {1: 'Mammal', 2: 'Bird', 3: 'Reptile', 4: 'Fish',
               5: 'Amphibian', 6: 'Bug', 7: 'Invertebrate'}

# 1. Correlation Heatmap
plt.figure(figsize=(14, 10))
sns.heatmap(X.corr(), annot=True, cmap='coolwarm', center=0, fmt='.2f')
plt.title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('correlation_heatmap.png', dpi=150)
plt.show()

# 2. Univariate Analysis - Class Distribution
plt.figure(figsize=(10, 6))
y_named = y.map(class_names)
y_named.value_counts().plot(kind='bar', color=sns.color_palette('Set2'), edgecolor='black')
plt.xlabel('Animal Class')
plt.ylabel('Count')
plt.title('Distribution of Animal Classes', fontsize=14, fontweight='bold')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('class_distribution.png', dpi=150)
plt.show()

# 3. Bivariate Analysis
plt.figure(figsize=(10, 6))
df_plot = X_normalized.copy()
df_plot['class'] = y.map(class_names).values
sns.scatterplot(x='milk', y='eggs', hue='class', data=df_plot, palette='Set2', s=100)
plt.title('Milk vs Eggs by Animal Class', fontsize=14, fontweight='bold')
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.savefig('bivariate_analysis.png', dpi=150)
plt.show()

# 4. Binning
df_processed['leg_group'] = pd.cut(df_processed['legs'],
                                    bins=[-1, 0, 2, 4, 6, 10],
                                    labels=['No Legs', '1-2 Legs', '3-4 Legs', '5-6 Legs', '7+ Legs'])
print("\n--- Leg Group Distribution ---")
print(df_processed['leg_group'].value_counts())

# 5. Feature Importance
rf_temp = RandomForestClassifier(n_estimators=100, random_state=42)
rf_temp.fit(X, y)
feature_importance = pd.Series(rf_temp.feature_importances_, index=X.columns).sort_values(ascending=False)

plt.figure(figsize=(12, 6))
feature_importance.plot(kind='bar', color=sns.color_palette('viridis', len(feature_importance)))
plt.xlabel('Features')
plt.ylabel('Importance')
plt.title('Feature Importance (Random Forest)', fontsize=14, fontweight='bold')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150)
plt.show()

# Cell 6: DataOps / Scheduling with MLflow Logging (Activity 1.5)
print("\n" + "=" * 60)
print("ACTIVITY 1.5: DataOps - MLflow Logging")
print("=" * 60)

# Start MLflow run for data pipeline
mlflow.set_experiment("zoo-classification-data-pipeline")

with mlflow.start_run(run_name="data_preprocessing"):
    # Log data pipeline metrics
    mlflow.log_metric('missing_values_after_imputation', df_processed.isnull().sum().sum())
    mlflow.log_metric('num_records', len(df))
    mlflow.log_metric('num_features', len(X.columns))
    mlflow.log_metric('num_classes', y.nunique())

    # Log artifacts (plots)
    mlflow.log_artifact('correlation_heatmap.png')
    mlflow.log_artifact('class_distribution.png')
    mlflow.log_artifact('feature_importance.png')

    print("Data Pipeline Metrics Logged:")
    print(f"  - Missing values after imputation: 0")
    print(f"  - Number of records: {len(df)}")
    print(f"  - Number of features: {len(X.columns)}")
    print(f"  - Number of classes: {y.nunique()}")

# =============================================================================
# PHASE 2: ML PIPELINE (Sub-Objective 2 - 4 Marks)
# =============================================================================

# Cell 7: Model Training (Activities 2.1, 2.2, 2.3)
print("\n" + "=" * 60)
print("ACTIVITY 2.1-2.3: MODEL TRAINING & EVALUATION")
print("=" * 60)

# Train-Test Split (70/30)
X_train, X_test, y_train, y_test = train_test_split(
    X_normalized, y, test_size=0.3, random_state=42, stratify=y
)

print(f"Training set: {len(X_train)} samples (70%)")
print(f"Test set: {len(X_test)} samples (30%)")

# Define models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42, multi_class='multinomial'),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
}

# Cell 8: MLOps Logging for Models (Activity 2.4)
print("\n" + "=" * 60)
print("ACTIVITY 2.4: MLOps - Model Metrics Logging")
print("=" * 60)

mlflow.set_experiment("zoo-classification-ml-pipeline")
results = []

for name, model in models.items():
    with mlflow.start_run(run_name=name):
        print(f"\n--- Training {name} ---")

        # Train model
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

        # Log metrics to MLflow (Activity 2.4 - at least 4 metrics)
        mlflow.log_metric('accuracy', accuracy)
        mlflow.log_metric('precision', precision)
        mlflow.log_metric('recall', recall)
        mlflow.log_metric('f1_score', f1)

        # Log model
        mlflow.sklearn.log_model(model, name.replace(" ", "_"))

        # Store results
        results.append({
            'Model': name,
            'Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1-Score': f1
        })

        # Print results
        print(f"Metrics logged to MLflow:")
        print(f"  Accuracy:  {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall:.4f}")
        print(f"  F1-Score:  {f1:.4f}")

        # Confusion Matrix
        plt.figure(figsize=(8, 6))
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=[class_names[i] for i in sorted(y.unique())],
                    yticklabels=[class_names[i] for i in sorted(y.unique())])
        plt.title(f'Confusion Matrix - {name}')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.tight_layout()
        cm_filename = f'confusion_matrix_{name.lower().replace(" ", "_")}.png'
        plt.savefig(cm_filename)
        mlflow.log_artifact(cm_filename)
        plt.show()

# Cell 9: Model Comparison Summary
print("\n" + "=" * 60)
print("MODEL COMPARISON SUMMARY")
print("=" * 60)

results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))

# Plot comparison
plt.figure(figsize=(10, 6))
x = np.arange(len(results_df))
width = 0.2
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
colors = ['#3498db', '#2ecc71', '#e74c3c', '#9b59b6']

for i, metric in enumerate(metrics):
    plt.bar(x + i*width, results_df[metric], width, label=metric, color=colors[i])

plt.xlabel('Model')
plt.ylabel('Score')
plt.title('Model Performance Comparison', fontsize=14, fontweight='bold')
plt.xticks(x + width*1.5, results_df['Model'])
plt.legend()
plt.ylim(0, 1.1)
plt.tight_layout()
plt.savefig('model_comparison.png', dpi=150)
plt.show()

# Best Model
best_idx = results_df['Accuracy'].idxmax()
print(f"\nBest Model: {results_df.loc[best_idx, 'Model']}")
print(f"Best Accuracy: {results_df.loc[best_idx, 'Accuracy']:.2%}")

# Cell 10: Final Summary
print("\n" + "=" * 60)
print("ASSIGNMENT COMPLETION SUMMARY")
print("=" * 60)
print("""
SUB-OBJECTIVE 1 - DATA PIPELINE (6 Marks):
✓ Activity 1.2: Data Ingestion - zoo.csv uploaded
✓ Activity 1.3: Data Preprocessing - Missing values, normalization
✓ Activity 1.4: EDA - Correlation, distributions, feature importance
✓ Activity 1.5: DataOps - MLflow logging enabled

SUB-OBJECTIVE 2 - ML PIPELINE (4 Marks):
✓ Activity 2.1: Algorithms - Logistic Regression & Random Forest
✓ Activity 2.2: Training - 70/30 split
✓ Activity 2.3: Evaluation - Accuracy, Precision, Recall, F1
✓ Activity 2.4: MLOps - 4+ metrics logged per model

SUB-OBJECTIVE 3 - API ACCESS (2 Marks):
➜ Use 04_api_access.py for REST API calls

All artifacts saved and logged to MLflow!
""")
print("=" * 60)

