
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Find the cleaned dataset
possible_paths = [
    Path("cleaned_customer_churn.csv"),
    Path("data/cleaned_customer_churn.csv")
]

file_path = next(
    (path for path in possible_paths if path.exists()),
    None
)

if file_path is None:
    raise FileNotFoundError(
        "Cleaned CSV not found. Check where your CSV was saved."
    )

df = pd.read_csv(file_path)

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# Remove rows with missing TotalCharges
df = df.dropna(subset=["TotalCharges"]).copy()

# Create folder for charts
Path("outputs").mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")

# Analyze churn distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Churn")
plt.title("Customer Churn Distribution")
plt.xlabel("Customer Churn")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.savefig("outputs/churn_distribution.png", dpi=300)
plt.close()

# Analyze churn by contract type
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Contract", hue="Churn")
plt.title("Customer Churn by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.savefig("outputs/churn_by_contract.png", dpi=300)
plt.close()

# Analyze monthly charges
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Churn", y="MonthlyCharges")
plt.title("Monthly Charges vs Customer Churn")
plt.tight_layout()
plt.savefig("outputs/monthly_charges_by_churn.png", dpi=300)
plt.close()

# Analyze customer tenure
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Churn", y="tenure")
plt.title("Customer Tenure vs Customer Churn")
plt.tight_layout()
plt.savefig("outputs/tenure_by_churn.png", dpi=300)
plt.close()

print("\nCUSTOMER CHURN COUNTS:")
print(df["Churn"].value_counts())

print("\nCUSTOMER CHURN PERCENTAGES:")
print(
    (df["Churn"].value_counts(normalize=True) * 100).round(2)
)

print("\nAVERAGE MONTHLY CHARGES:")
print(df.groupby("Churn")["MonthlyCharges"].mean().round(2))

print("\nAVERAGE CUSTOMER TENURE:")
print(df.groupby("Churn")["tenure"].mean().round(2))

print("\nRows analyzed:", len(df))
print("Charts saved in the outputs folder.")
print("EDA completed successfully!")
