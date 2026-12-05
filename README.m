# Customer Churn Analytics & Prediction

An end-to-end data analytics and machine learning project that analyzes customer churn, identifies high-risk customer segments, and presents actionable business insights through an interactive dashboard.

## Project Overview

Customer churn occurs when customers discontinue a service. This project uses the IBM Telco Customer Churn dataset to explore churn patterns, compare machine learning models, and identify customer segments that may benefit from retention strategies.

## Key Features

- **Data Analysis:** Explore customer demographics, service usage, contracts, tenure, and monthly charges.
- **SQL Analytics:** Use DuckDB to calculate churn rates by contract type, internet service, and tenure group.
- **Machine Learning:** Train and compare Logistic Regression and Random Forest classifiers.
- **Interactive Dashboard:** Filter customers and explore churn KPIs and segment-level visualizations using Streamlit and Plotly.
- **Business Insights:** Translate analytical findings into practical customer-retention recommendations.

## Technology Stack

- Python
- Pandas and NumPy
- SQL with DuckDB
- Scikit-learn
- Streamlit and Plotly
- Matplotlib and Seaborn

## Key Findings

- Overall customer churn rate: **26.54%**
- Month-to-month contract churn rate: **42.71%**
- One-year contract churn rate: **11.27%**
- Two-year contract churn rate: **2.83%**
- Churn rate among customers with 12 months or less of tenure: **47.44%**
- Fiber-optic customer churn rate: **41.89%**

These results indicate that month-to-month contracts and shorter customer tenure are associated with higher churn rates.

## Model Performance

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 80.55% | 78.28% |
| Precision | 65.72% | 61.89% |
| Recall | 55.88% | 47.33% |
| F1-score | 60.40% | 53.64% |
| ROC-AUC | 0.8421 | 0.8232 |

Logistic Regression outperformed Random Forest across the five reported metrics in this experiment.

## Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/aniljarupula2004/customer-churn-analytics.git
cd customer-churn-analytics
```

### 2. Install dependencies

```bash
python -m pip install pandas numpy matplotlib seaborn scikit-learn duckdb streamlit plotly joblib
```

### 3. Launch the dashboard

```bash
python -m streamlit run dashboard.py
```

Open the local URL shown in your terminal, usually `http://localhost:8501`.

**Note:** The repository URL above assumes the repository will be named `customer-churn-analytics` under your GitHub account. Create or verify that repository before relying on the clone command.

## Project Structure

```text
customer-churn-analytics/
├── dashboard.py
├── check_data.py
├── eda.py
├── train_model.py
├── evaluate_model.py
├── compare_models.py
├── confusion_matrix.py
├── sql_analysis.py
├── business_insights.md
├── Telco-Customer-Churn.csv
├── cleaned_customer_churn.csv
├── models/
│   └── churn_model.joblib
└── outputs/
    ├── model_metrics.csv
    ├── model_comparison.csv
    ├── confusion_matrix.png
    ├── sql_churn_summary.csv
    ├── sql_contract_churn.csv
    ├── sql_internet_churn.csv
    └── sql_tenure_churn.csv
```

## Business Recommendations

1. Evaluate retention offers for month-to-month customers.
2. Improve onboarding and customer support during the first year.
3. Investigate pricing, service quality, and support issues associated with fiber-optic customers.
4. Test retention initiatives and measure their impact before scaling them.

## Limitations

- Observed relationships do not establish causation.
- Model performance depends on the dataset and evaluation method.
- The model should be validated and improved before operational deployment.
- The analysis does not establish that the proposed retention actions will reduce churn.

## Dataset

IBM Telco Customer Churn dataset, containing customer account, service, billing, and churn information.

## Author

**Anil Jarupula**

GitHub: [aniljarupula2004](https://github.com/aniljarupula2004)
