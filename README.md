# Customer Churn Analytics

An end-to-end customer churn analytics project that combines exploratory data analysis, data cleaning, machine learning, and an interactive Streamlit dashboard to understand customer churn patterns.

## Project Overview

Customer churn occurs when customers stop using a company's services. This project analyzes customer data to identify churn patterns, evaluate machine learning models, and generate insights that can support customer retention strategies.

## Key Features

- **Data Analysis:** Explore customer demographics, tenure, contract types, and monthly charges.
- **Data Cleaning:** Prepare customer data for analysis and machine learning.
- **Machine Learning:** Train and compare Logistic Regression and Random Forest classification models.
- **Model Evaluation:** Evaluate performance using accuracy, precision, recall, F1-score, and ROC-AUC.
- **Data Visualization:** Generate charts showing churn distributions and relationships between customer characteristics and churn.
- **Interactive Dashboard:** Explore churn analytics through a Streamlit application.
- **Business Insights:** Summarize findings to support data-driven retention decisions.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Streamlit
- SQL

## Project Structure

```text
customer-churn-analytics/
├── dashboard.py
├── train_model.py
├── compare_models.py
├── evaluate_model.py
├── check_data.py
├── clean_data.py
├── eda.py
├── sql_analysis.py
├── business_insights.md
├── README.md
├── Telco-Customer-Churn.csv
├── cleaned_customer_churn.csv
├── churn_model.joblib
├── model_comparison.csv
├── model_metrics.csv
└── outputs and visualization files
```

*Note: The structure above summarizes the main project components; filenames may vary slightly in your repository.*

## Model Performance

The models are evaluated using multiple classification metrics to compare predictive performance.

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 80.55% | 65.72% | 55.88% | 60.40% | 0.8421 |
| Random Forest | 78.28% | 61.89% | 47.33% | 53.64% | 0.8232 |

In the evaluated results, Logistic Regression performed better than Random Forest across the reported metrics. These results provide a baseline for further model improvement.

## Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/aniljarupula2004/customer-churn-analytics.git
cd customer-churn-analytics
```

### 2. Install dependencies

```bash
python -m pip install pandas numpy scikit-learn matplotlib seaborn streamlit joblib
```

Install any additional dependencies required by the project scripts.

### 3. Run the dashboard

```bash
python -m streamlit run dashboard.py
```

Open the local URL displayed in your terminal to access the dashboard.

## Business Value

The analysis can help businesses understand which customer groups are more likely to churn, examine factors associated with churn, and prioritize customer retention efforts.

## Future Improvements

- Improve recall for customers likely to churn.
- Perform hyperparameter tuning and cross-validation.
- Add model explainability and feature importance analysis.
- Develop more targeted customer retention recommendations.
- Deploy the dashboard for online access.

## Author

**Anil Jarupula**

GitHub: [aniljarupula2004](https://github.com/aniljarupula2004)
