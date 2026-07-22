
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score

# Load and clean data
df = pd.read_csv("data.csv")
df = df.drop(columns=["id", "Unnamed: 32"])
df["diagnosis"] = df["diagnosis"].map({"M": 1, "B": 0})

X = df.drop(columns=["diagnosis"])
y = df["diagnosis"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# === Random Forest ===
print("=== Random Forest ===")
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

baseline_preds = model.predict(X_test)
baseline_acc = accuracy_score(y_test, baseline_preds)
print(f"Accuracy before tuning: {baseline_acc:.4f}")

param_grid = {
    "n_estimators": [50, 100, 200],
    "max_depth": [5, 10, 15]
}

grid_search = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)
grid_search.fit(X_train, y_train)
print("Best parameters:", grid_search.best_params_)

best_model = grid_search.best_estimator_
tuned_preds = best_model.predict(X_test)
tuned_acc = accuracy_score(y_test, tuned_preds)
print(f"Accuracy after tuning: {tuned_acc:.4f}")

# === Logistic Regression ===
print("\n\n=== Logistic Regression ===")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

log_model = LogisticRegression(max_iter=5000)
log_model.fit(X_train_scaled, y_train)
log_baseline_preds = log_model.predict(X_test_scaled)
log_baseline_acc = accuracy_score(y_test, log_baseline_preds)
print(f"Accuracy before tuning: {log_baseline_acc:.4f}")

log_param_grid = {"C": [0.01, 0.1, 1, 10, 100]}
log_grid_search = GridSearchCV(
    LogisticRegression(max_iter=5000),
    log_param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)
log_grid_search.fit(X_train_scaled, y_train)
print("Best Logistic Regression parameters:", log_grid_search.best_params_)

log_best_model = log_grid_search.best_estimator_
log_tuned_preds = log_best_model.predict(X_test_scaled)

print("\n--- Before Tuning ---")
print("Confusion Matrix:\n", confusion_matrix(y_test, log_baseline_preds))
print(f"Accuracy:  {accuracy_score(y_test, log_baseline_preds):.4f}")
print(f"Precision: {precision_score(y_test, log_baseline_preds):.4f}")
print(f"Recall:    {recall_score(y_test, log_baseline_preds):.4f}")
print(f"F1 Score:  {f1_score(y_test, log_baseline_preds):.4f}")

print("\n--- After Tuning ---")
print("Confusion Matrix:\n", confusion_matrix(y_test, log_tuned_preds))
print(f"Accuracy:  {accuracy_score(y_test, log_tuned_preds):.4f}")
print(f"Precision: {precision_score(y_test, log_tuned_preds):.4f}")
print(f"Recall:    {recall_score(y_test, log_tuned_preds):.4f}")
print(f"F1 Score:  {f1_score(y_test, log_tuned_preds):.4f}")
