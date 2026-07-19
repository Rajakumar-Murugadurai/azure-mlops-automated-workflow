# =============================================================================
# CCZG506 Assignment - ML Pipeline: Model Training & Evaluation (Activities 2.1-2.4)
# Zoo Animal Classification Dataset
# =============================================================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# -----------------------------------------------------------------------------
# Step 1: Load Preprocessed Data
# -----------------------------------------------------------------------------
print("=" * 60)
print("STEP 1: Loading Preprocessed Data")
print("=" * 60)

df = pd.read_csv('zoo_preprocessed.csv')
print(f"Dataset Shape: {df.shape}")
print(df.head())

# Separate features and target
X = df.drop(['animal_name', 'class_type'], axis=1)
y = df['class_type']

print(f"\nFeatures: {list(X.columns)}")
print(f"Target: class_type (7 classes)")

# -----------------------------------------------------------------------------
# Step 2: Train-Test Split (70/30 as required)
# -----------------------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 2: Train-Test Split (70/30)")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print(f"Training set size: {len(X_train)} ({len(X_train)/len(X)*100:.1f}%)")
print(f"Test set size: {len(X_test)} ({len(X_test)/len(X)*100:.1f}%)")

print("\nTraining set class distribution:")
print(y_train.value_counts().sort_index())

print("\nTest set class distribution:")
print(y_test.value_counts().sort_index())

# -----------------------------------------------------------------------------
# Step 3: Define Models (Activity 2.1)
# -----------------------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 3: Model Selection")
print("=" * 60)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42, multi_class='multinomial'),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
}

print("Selected Algorithms:")
print("1. Logistic Regression - Simple, interpretable baseline model")
print("2. Random Forest - Ensemble model for better performance")

# -----------------------------------------------------------------------------
# Step 4: Train and Evaluate Models (Activities 2.2 & 2.3)
# -----------------------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 4: Training and Evaluating Models")
print("=" * 60)

# Store results for comparison
results = []
class_names = {1: 'Mammal', 2: 'Bird', 3: 'Reptile', 4: 'Fish',
               5: 'Amphibian', 6: 'Bug', 7: 'Invertebrate'}

for name, model in models.items():
    print(f"\n{'='*40}")
    print(f"Model: {name}")
    print(f"{'='*40}")

    # Train the model
    model.fit(X_train, y_train)

    # Make predictions
    y_pred = model.predict(X_test)

    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

    # Store results
    results.append({
        'Model': name,
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1
    })

    # Print metrics
    print(f"\nMetrics:")
    print(f"  Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-Score:  {f1:.4f}")

    # Print classification report
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=[class_names[i] for i in sorted(y.unique())]))

    # Plot confusion matrix
    plt.figure(figsize=(8, 6))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=[class_names[i] for i in sorted(y.unique())],
                yticklabels=[class_names[i] for i in sorted(y.unique())])
    plt.xlabel('Predicted', fontsize=12)
    plt.ylabel('Actual', fontsize=12)
    plt.title(f'Confusion Matrix - {name}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'confusion_matrix_{name.lower().replace(" ", "_")}.png', dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Confusion matrix saved to 'confusion_matrix_{name.lower().replace(' ', '_')}.png'")

# -----------------------------------------------------------------------------
# Step 5: Model Comparison
# -----------------------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 5: Model Comparison")
print("=" * 60)

results_df = pd.DataFrame(results)
results_df = results_df.set_index('Model')
print(results_df.round(4))

# Plot comparison
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Bar chart comparison
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
x = np.arange(len(metrics))
width = 0.35

for i, (idx, row) in enumerate(results_df.iterrows()):
    offset = width * i - width/2
    bars = axes[0].bar(x + offset, row[metrics].values, width, label=idx)

axes[0].set_ylabel('Score', fontsize=12)
axes[0].set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
axes[0].set_xticks(x)
axes[0].set_xticklabels(metrics)
axes[0].legend()
axes[0].set_ylim(0, 1.1)
axes[0].axhline(y=1.0, color='gray', linestyle='--', alpha=0.5)

# Accuracy comparison bar
colors = ['#3498db', '#2ecc71']
bars = axes[1].bar(results_df.index, results_df['Accuracy'].values, color=colors, edgecolor='black')
axes[1].set_ylabel('Accuracy', fontsize=12)
axes[1].set_title('Accuracy Comparison', fontsize=14, fontweight='bold')
axes[1].set_ylim(0, 1.1)

# Add value labels
for bar, val in zip(bars, results_df['Accuracy'].values):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                 f'{val:.2%}', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.savefig('model_comparison.png', dpi=150, bbox_inches='tight')
plt.show()
print("Model comparison plot saved to 'model_comparison.png'")

# -----------------------------------------------------------------------------
# Step 6: MLOps Logging Summary (Activity 2.4)
# -----------------------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 6: MLOps Logging Summary (for MLflow)")
print("=" * 60)

print("\nMetrics to log in MLflow:")
for result in results:
    print(f"\n{result['Model']}:")
    print(f"  mlflow.log_metric('accuracy', {result['Accuracy']:.4f})")
    print(f"  mlflow.log_metric('precision', {result['Precision']:.4f})")
    print(f"  mlflow.log_metric('recall', {result['Recall']:.4f})")
    print(f"  mlflow.log_metric('f1_score', {result['F1-Score']:.4f})")

# -----------------------------------------------------------------------------
# Step 7: Best Model Selection
# -----------------------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 7: Best Model Selection")
print("=" * 60)

best_model_idx = results_df['Accuracy'].idxmax()
best_accuracy = results_df.loc[best_model_idx, 'Accuracy']

print(f"Best Model: {best_model_idx}")
print(f"Best Accuracy: {best_accuracy:.4f} ({best_accuracy*100:.2f}%)")
print("=" * 60)

# Save results to CSV
results_df.to_csv('model_results.csv')
print("\nResults saved to 'model_results.csv'")

