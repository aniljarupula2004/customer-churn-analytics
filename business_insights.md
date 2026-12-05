
# Customer Churn Analytics — Business Insights

## Project Overview
Analyzed customer churn using Python, SQL (DuckDB), and
machine learning to identify customer segments associated
with higher churn rates.

## Key Findings

### 1. Overall Churn
- Total customers: 7,043
- Churned customers: 1,869
- Overall churn rate: 26.54%

### 2. Contract Type
- Month-to-month churn rate: 42.71%
- One-year contract churn rate: 11.27%
- Two-year contract churn rate: 2.83%

Business recommendation:
Evaluate retention offers and longer-term contract incentives
for month-to-month customers.

### 3. Customer Tenure
- Tenure up to 12 months: 47.44% churn
- Tenure of 13–24 months: 28.71% churn
- Tenure of 25–48 months: 20.39% churn
- Tenure above 48 months: 9.51% churn

Business recommendation:
Develop an early-stage retention program with onboarding
support and proactive customer follow-ups.

### 4. Internet Service
- Fiber optic churn rate: 41.89%
- DSL churn rate: 18.96%
- No internet service churn rate: 7.40%

Business recommendation:
Investigate fiber-optic customer complaints, pricing,
service quality, and support experience before deciding
which interventions to implement.

## Machine Learning Results

Logistic Regression:
- Accuracy: 80.55%
- Precision: 65.72%
- Recall: 55.88%
- F1-score: 60.40%
- ROC-AUC: 0.8421

Random Forest:
- Accuracy: 78.28%
- Precision: 61.89%
- Recall: 47.33%
- F1-score: 53.64%
- ROC-AUC: 0.8232

Logistic Regression performed better across all five
reported metrics in this comparison.

## Limitations
- Findings describe associations, not causal relationships.
- Model performance should be validated before production use.
- Retention strategies should be tested against measurable
  business outcomes.
