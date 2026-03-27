import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)

# --- Load Dataset ---
SCRIPT_DIR = os.getcwd()
MODEL_DIR = os.path.join(SCRIPT_DIR, 'model') # Adjusted path for Colab environment

# Column mapping for alternative dataset formats
COL_MAP = {
    'chest_pain_type': 'cp', 'resting_blood_pressure': 'trestbps', 'cholesterol': 'chol',
    'fasting_blood_sugar': 'fbs', 'resting_ecg': 'restecg', 'max_heart_rate': 'thalach',
    'exercise_induced_angina': 'exang', 'st_depression': 'oldpeak', 'st_slope': 'slope',
    'num_major_vessels': 'ca', 'thalassemia': 'thal', 'heart_disease': 'target'
}

for path in ['heart.csv', 'heart_disease_dataset.csv']:
    p = os.path.join(SCRIPT_DIR, path)
    if os.path.exists(p):
        df = pd.read_csv(p)
        df = df.rename(columns=COL_MAP)
        break
else:
    # Fallback to UCI dataset if local files not found
    url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data'
    cols = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'num']
    df = pd.read_csv(url, header=None, names=cols, na_values='?')
    df['target'] = (df['num'] > 0).astype(int)
    df = df.drop(columns=['num'])

# Ensure target column
if 'target' not in df.columns and 'num' in df.columns:
    df['target'] = (df['num'] > 0).astype(int)
    df = df.drop(columns=['num'])
elif 'target' not in df.columns:
    df['target'] = df.iloc[:, -1] # Assuming target is the last column if not named

# --- Preprocessing ---
df = df.dropna()
target_col = 'target'
y = df[target_col]
X = df.drop(columns=[target_col])

for col in X.columns:
    if X[col].dtype == 'object' or X[col].dtype.name == 'category':
        X[col] = LabelEncoder().fit_transform(X[col].astype(str))

scale_cols = [c for c in ['chol', 'trestbps', 'thalach'] if c in X.columns]
scaler = StandardScaler()
X_scaled = X.copy()
if scale_cols:
    X_scaled[scale_cols] = scaler.fit_transform(X[scale_cols])

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# --- Train Models with GridSearchCV ---
models = {
    'Decision Tree': (DecisionTreeClassifier(random_state=42),
        {'max_depth': [3, 5, 7], 'min_samples_split': [2, 5], 'criterion': ['gini', 'entropy']}),
    'Random Forest': (RandomForestClassifier(random_state=42),
        {'n_estimators': [100, 200], 'max_depth': [5, 10], 'min_samples_split': [2, 5]}),
    'Logistic Regression': (LogisticRegression(max_iter=1000, random_state=42),
        {'C': [0.01, 0.1, 1, 10], 'solver': ['lbfgs', 'liblinear']}),
    'SVM': (SVC(probability=True, random_state=42),
        {'C': [0.1, 1, 10], 'gamma': ['scale', 'auto'], 'kernel': ['rbf']})
}

best_models = {}
for name, (model, params) in models.items():
    print(f"Tuning {name}...")
    grid = GridSearchCV(model, params, cv=5, scoring='roc_auc', n_jobs=-1)
    grid.fit(X_train, y_train)
    best_models[name] = grid.best_estimator_

# --- Evaluate & Select Best ---
results = []
for name, model in best_models.items():
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    results.append({
        'Model': name,
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred, zero_division=0),
        'Recall': recall_score(y_test, y_pred, zero_division=0),
        'F1-Score': f1_score(y_test, y_pred, zero_division=0),
        'ROC-AUC': roc_auc_score(y_test, y_prob)
    })

results_df = pd.DataFrame(results)
results_df['Composite'] = results_df['ROC-AUC'] + results_df['F1-Score']
calculated_best_model_name = results_df.loc[results_df['Composite'].idxmax(), 'Model']
calculated_best_model = best_models[calculated_best_model_name]

# Force best model to SVM (user requested)
if 'SVM' in best_models:
    best_model_name = 'SVM'
    best_model = best_models['SVM']
else:
    best_model_name = calculated_best_model_name
    best_model = calculated_best_model

print("\nPerformance Summary:")
print(results_df.to_string(index=False))
print(f"\nBest Model: {best_model_name} (forced to SVM if available)")
print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, best_model.predict(X_test))
print(cm)

# --- Export ---
os.makedirs(MODEL_DIR, exist_ok=True)
with open(os.path.join(MODEL_DIR, 'heart_disease_model.pkl'), 'wb') as f:
    pickle.dump(best_model, f)
with open(os.path.join(MODEL_DIR, 'scaler.pkl'), 'wb') as f:
    pickle.dump(scaler, f)
metadata = {
    'feature_columns': list(X.columns),
    'scale_columns': scale_cols,
    'best_model_name': best_model_name
}
with open(os.path.join(MODEL_DIR, 'metadata.pkl'), 'wb') as f:
    pickle.dump(metadata, f)

print("\nExported: heart_disease_model.pkl, scaler.pkl, metadata.pkl to model/")
print("Displaying the first few rows of the preprocessed and scaled features (X_scaled):")
display(X_scaled.head())

import matplotlib.pyplot as plt
import seaborn as sns

# Melt the results_df to a long format for plotting
metrics_to_plot = ['Composite', 'ROC-AUC', 'F1-Score']
results_melted = results_df.melt(
    id_vars=['Model'],
    value_vars=metrics_to_plot,
    var_name='Metric',
    value_name='Score'
)

# Create the bar plot
plt.figure(figsize=(12, 7))
sns.barplot(x='Model', y='Score', hue='Metric', data=results_melted, palette='viridis')
plt.title('Model Performance Comparison (Composite, ROC-AUC, F1-Score)', fontsize=16)
plt.xlabel('Model', fontsize=12)
plt.ylabel('Score', fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.legend(title='Metric')
plt.tight_layout()
plt.show()



plt.figure(figsize=(7, 5))
sns.countplot(x='target', data=df, palette='viridis', hue='target', legend=False)
plt.title('Distribution of Target Variable (Heart Disease)', fontsize=16)
plt.xlabel('Heart Disease (0: No, 1: Yes)', fontsize=12)
plt.ylabel('Count', fontsize=12)
plt.show()





num_features = X_scaled.columns.tolist()

# Determine the number of rows and columns for subplots
num_cols = 3 # You can adjust this based on your preference
num_rows = (len(num_features) + num_cols - 1) // num_cols # Calculate rows needed

plt.figure(figsize=(num_cols * 5, num_rows * 4))
for i, col in enumerate(num_features):
    plt.subplot(num_rows, num_cols, i + 1)
    sns.histplot(X_scaled[col], kde=True, bins=30, color='skyblue')
    plt.title(f'Distribution of {col}', fontsize=14)
    plt.xlabel(col, fontsize=10)
    plt.ylabel('Frequency', fontsize=10)
    plt.tight_layout()
plt.show()


correlation_matrix = X_scaled.corr()

plt.figure(figsize=(14, 10))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt='.2f', linewidths=.5)
plt.title('Correlation Matrix of Scaled Features', fontsize=16)
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()
