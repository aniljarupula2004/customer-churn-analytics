
import pandas as pd

df = pd.read_csv("Telco-Customer-Churn.csv")

# Check data types and dataset information
print("DATASET INFORMATION:")
df.info()

# Check duplicate customer records
print("\nDUPLICATE ROWS:")
print(df.duplicated().sum())

# Check blank values in TotalCharges
print("\nBLANK TOTAL CHARGES:")
print((df["TotalCharges"].astype(str).str.strip() == "").sum())

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# Check missing values after conversion
print("\nMISSING VALUES AFTER CONVERSION:")
print(df.isnull().sum())

# Remove duplicate records if any
df = df.drop_duplicates()

# Fill missing TotalCharges with zero for customers
# whose tenure is zero, if applicable
df.loc[
    (df["tenure"] == 0) & (df["TotalCharges"].isnull()),
    "TotalCharges"
] = 0

# Save cleaned data
df.to_csv("cleaned_customer_churn.csv", index=False)

print("\nCLEANED DATASET SHAPE:")
print(df.shape)

print("\nCleaned dataset saved successfully!")
