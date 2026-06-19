import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score, confusion_matrix
import joblib
import os

# 1. Load data
data_path = "customer_churn_dataset-testing-master.csv"
print(f"Loading dataset from {data_path}...")
df = pd.read_csv(data_path)

# Drop CustomerID as it is not a predictive feature
if 'CustomerID' in df.columns:
    df = df.drop(columns=['CustomerID'])

# 2. Preprocessing - Manual Mapping for Categorical Columns
# Using a fixed map makes it simple to deploy in the web app without loading an encoder object
gender_map = {'Female': 0, 'Male': 1}
sub_map = {'Basic': 0, 'Standard': 1, 'Premium': 2}
contract_map = {'Monthly': 0, 'Quarterly': 1, 'Annual': 2}

df['Gender'] = df['Gender'].map(gender_map)
df['Subscription Type'] = df['Subscription Type'].map(sub_map)
df['Contract Length'] = df['Contract Length'].map(contract_map)

# Verify no NaN values were introduced by mapping
assert df.isnull().sum().sum() == 0, "NaNs found after mapping!"

# Define feature groups
num_cols = ['Age', 'Tenure', 'Usage Frequency', 'Support Calls', 'Payment Delay', 'Total Spend', 'Last Interaction']
cat_cols = ['Gender', 'Subscription Type', 'Contract Length']
feature_cols = num_cols + cat_cols

X = df[feature_cols]
y = df['Churn']

# 3. Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 4. Scale Numeric Features
scaler = StandardScaler()
X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()

X_train_scaled[num_cols] = scaler.fit_transform(X_train[num_cols])
X_test_scaled[num_cols] = scaler.transform(X_test[num_cols])

# Save the scaler for use in the web app
scaler_path = 'scaler.joblib'
joblib.dump(scaler, scaler_path)
print(f"Saved StandardScaler to {scaler_path}")

# 5. Model Training & Evaluation
print("\n--- Training Logistic Regression Model ---")
lr_model = LogisticRegression(random_state=42, max_iter=1000)
lr_model.fit(X_train_scaled, y_train)
lr_preds = lr_model.predict(X_test_scaled)
lr_probs = lr_model.predict_proba(X_test_scaled)[:, 1]

print("Logistic Regression Accuracy:", accuracy_score(y_test, lr_preds))
print("Logistic Regression ROC-AUC:", roc_auc_score(y_test, lr_probs))
print("\nClassification Report (Logistic Regression):")
print(classification_report(y_test, lr_preds))

print("\n--- Training Random Forest Model ---")
# Use a reasonable max_depth and estimators to balance accuracy and file size
rf_model = RandomForestClassifier(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1)
rf_model.fit(X_train_scaled, y_train)
rf_preds = rf_model.predict(X_test_scaled)
rf_probs = rf_model.predict_proba(X_test_scaled)[:, 1]

rf_acc = accuracy_score(y_test, rf_preds)
print("Random Forest Accuracy:", rf_acc)
print("Random Forest ROC-AUC:", roc_auc_score(y_test, rf_probs))
print("\nClassification Report (Random Forest):")
print(classification_report(y_test, rf_preds))

# 6. Save the best model (Random Forest is highly likely to outperform on tabular data)
best_model = rf_model if rf_acc > accuracy_score(y_test, lr_preds) else lr_model
best_model_name = "Random Forest" if best_model == rf_model else "Logistic Regression"
print(f"\nBest model is {best_model_name} with accuracy {max(rf_acc, accuracy_score(y_test, lr_preds)):.4f}")

model_path = 'model.joblib'
joblib.dump(best_model, model_path)
print(f"Saved best model ({best_model_name}) to {model_path}")
