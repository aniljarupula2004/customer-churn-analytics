
import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# Load dataset
possible_paths = [
    Path("cleaned_customer_churn.csv"),
    Path("data/cleaned_customer_churn.csv")
]

file_path = next(
    (p for p in possible_paths if p.exists()),
    None
)

if file_path is None:
    raise FileNotFoundError("Cleaned dataset CSV not found.")

df = pd.read_csv(file_path)

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)
df = df.dropna(subset=["TotalCharges"]).copy()

X = df.drop(columns=["customerID", "Churn"])
y = df["Churn"].map({"No": 0, "Yes": 1})

# Recreate the same test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Load trained model and predict
model = joblib.load("models/churn_model.joblib")

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# Store metrics
results = pd.DataFrame([{
    "Model": "Logistic Regression",
    "Accuracy": accuracy_score(y_test, y_pred),
    "Precision": precision_score(y_test, y_pred),
    "Recall": recall_score(y_test, y_pred),
    "F1_Score": f1_score(y_test, y_pred),
    "ROC_AUC": roc_auc_score(y_test, y_prob)
}])

Path("outputs").mkdir(exist_ok=True)
results.to_csv("outputs/model_metrics.csv", index=False)

print(results.round(4).to_string(index=False))
print("\nEvaluation results saved to outputs/model_metrics.csv")
