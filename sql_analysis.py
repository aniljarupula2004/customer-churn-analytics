
import os
import duckdb
import pandas as pd

# Dataset location
DATASET = "cleaned_customer_churn.csv"

# Create output folder
os.makedirs("outputs", exist_ok=True)

# Connect to an in-memory DuckDB database
con = duckdb.connect(database=":memory:")

# Load CSV data into a SQL table
con.execute("""
    CREATE TABLE customers AS
    SELECT *
    FROM read_csv_auto(?)
""", [DATASET])

# 1. Overall churn summary
print("\n1. OVERALL CHURN SUMMARY")

summary = con.execute("""
    SELECT
        Churn,
        COUNT(*) AS customers,
        ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2)
            AS percentage
    FROM customers
    GROUP BY Churn
    ORDER BY customers DESC
""").df()

print(summary.to_string(index=False))
summary.to_csv("outputs/sql_churn_summary.csv", index=False)

# 2. Churn rate by contract type
print("\n2. CHURN RATE BY CONTRACT")

contract_analysis = con.execute("""
    SELECT
        Contract,
        COUNT(*) AS total_customers,
        SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)
            AS churned_customers,
        ROUND(
            100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)
            / COUNT(*), 2
        ) AS churn_rate_pct
    FROM customers
    GROUP BY Contract
    ORDER BY churn_rate_pct DESC
""").df()

print(contract_analysis.to_string(index=False))
contract_analysis.to_csv(
    "outputs/sql_contract_churn.csv", index=False
)

# 3. Churn rate by internet service
print("\n3. CHURN RATE BY INTERNET SERVICE")

internet_analysis = con.execute("""
    SELECT
        InternetService,
        COUNT(*) AS total_customers,
        ROUND(
            100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)
            / COUNT(*), 2
        ) AS churn_rate_pct
    FROM customers
    GROUP BY InternetService
    ORDER BY churn_rate_pct DESC
""").df()

print(internet_analysis.to_string(index=False))
internet_analysis.to_csv(
    "outputs/sql_internet_churn.csv", index=False
)

# 4. Churn by customer tenure group
print("\n4. CHURN RATE BY TENURE GROUP")

tenure_analysis = con.execute("""
    SELECT
        CASE
            WHEN tenure <= 12 THEN '0-12 months'
            WHEN tenure <= 24 THEN '13-24 months'
            WHEN tenure <= 48 THEN '25-48 months'
            ELSE '49+ months'
        END AS tenure_group,
        COUNT(*) AS total_customers,
        ROUND(
            100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)
            / COUNT(*), 2
        ) AS churn_rate_pct
    FROM customers
    GROUP BY tenure_group
    ORDER BY
        CASE tenure_group
            WHEN '0-12 months' THEN 1
            WHEN '13-24 months' THEN 2
            WHEN '25-48 months' THEN 3
            ELSE 4
        END
""").df()

print(tenure_analysis.to_string(index=False))
tenure_analysis.to_csv(
    "outputs/sql_tenure_churn.csv", index=False
)

con.close()

print("\nSQL analysis completed successfully.")
print("Four CSV reports saved in the outputs folder.")
