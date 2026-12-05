
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------
st.set_page_config(
    page_title="Customer Churn Analytics",
    page_icon="📊",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "cleaned_customer_churn.csv"
METRICS_PATH = BASE_DIR / "outputs" / "model_metrics.csv"
COMPARISON_PATH = BASE_DIR / "outputs" / "model_comparison.csv"

st.title("Customer Churn Analytics")
st.caption(
    "Customer retention intelligence | Python • SQL • Machine Learning"
)

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)

    required = {
        "Churn", "Contract", "tenure",
        "InternetService", "MonthlyCharges"
    }
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Dataset is missing required columns: {sorted(missing)}"
        )

    df["Churn"] = (
        df["Churn"].astype(str).str.strip().str.lower()
        .map({"yes": "Yes", "no": "No",
              "true": "Yes", "false": "No"})
    )

    df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce")
    df["MonthlyCharges"] = pd.to_numeric(
        df["MonthlyCharges"], errors="coerce"
    )

    df = df.dropna(
        subset=["Churn", "tenure", "MonthlyCharges"]
    ).copy()

    df["Tenure Group"] = pd.cut(
        df["tenure"],
        bins=[-1, 12, 24, 48, float("inf")],
        labels=["0–12 months", "13–24 months",
                "25–48 months", "49+ months"]
    )

    return df


try:
    df = load_data()
except Exception as exc:
    st.error(f"Could not load the dataset: {exc}")
    st.info(
        "Ensure cleaned_customer_churn.csv is in the project root."
    )
    st.stop()

# --------------------------------------------------
# SIDEBAR FILTERS
# --------------------------------------------------
st.sidebar.header("Dashboard Filters")

contracts = sorted(df["Contract"].dropna().unique().tolist())
selected_contracts = st.sidebar.multiselect(
    "Contract type",
    contracts,
    default=contracts
)

services = sorted(
    df["InternetService"].dropna().unique().tolist()
)
selected_services = st.sidebar.multiselect(
    "Internet service",
    services,
    default=services
)

tenure_range = st.sidebar.slider(
    "Customer tenure (months)",
    min_value=0,
    max_value=max(1, int(df["tenure"].max())),
    value=(0, int(df["tenure"].max()))
)

filtered = df[
    df["Contract"].isin(selected_contracts)
    & df["InternetService"].isin(selected_services)
    & df["tenure"].between(*tenure_range)
].copy()

if filtered.empty:
    st.warning("No customers match these filters.")
    st.stop()

churned = filtered[filtered["Churn"] == "Yes"]
churn_rate = filtered["Churn"].eq("Yes").mean() * 100
retained = filtered["Churn"].eq("No").sum()
avg_tenure = filtered["tenure"].mean()
avg_monthly = filtered["MonthlyCharges"].mean()

# --------------------------------------------------
# KPI CARDS
# --------------------------------------------------
st.subheader("Business Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Customers", f"{len(filtered):,}")
c2.metric("Churn Rate", f"{churn_rate:.2f}%")
c3.metric("Churned Customers", f"{len(churned):,}")
c4.metric("Average Monthly Charge", f"${avg_monthly:,.2f}")

st.caption(
    f"Retained customers: {retained:,} | "
    f"Average tenure: {avg_tenure:.1f} months"
)

# --------------------------------------------------
# CHART 1: CHURN DISTRIBUTION
# --------------------------------------------------
st.divider()
st.subheader("Churn Distribution")

left, right = st.columns(2)

with left:
    churn_counts = (
        filtered["Churn"]
        .value_counts()
        .rename_axis("Customer Status")
        .reset_index(name="Customers")
    )

    fig = px.pie(
        churn_counts,
        names="Customer Status",
        values="Customers",
        hole=0.55,
        title="Retained vs Churned Customers"
    )
    fig.update_layout(legend_title_text="Status")
    st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------
# CHART 2: CHURN BY CONTRACT
# --------------------------------------------------
with right:
    contract_summary = (
        filtered.groupby("Contract", observed=True)
        .agg(
            Customers=("Churn", "size"),
            Churned=("Churn", lambda s: (s == "Yes").sum())
        )
        .reset_index()
    )

    contract_summary["Churn Rate (%)"] = (
        contract_summary["Churned"]
        / contract_summary["Customers"] * 100
    )

    fig = px.bar(
        contract_summary,
        x="Contract",
        y="Churn Rate (%)",
        text="Churn Rate (%)",
        hover_data=["Customers", "Churned"],
        title="Churn Rate by Contract",
        color="Churn Rate (%)",
        color_continuous_scale="Reds"
    )
    fig.update_traces(texttemplate="%{text:.1f}%")
    st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------
# CHART 3: CHURN BY INTERNET SERVICE
# --------------------------------------------------
st.subheader("Customer Segment Analysis")

left, right = st.columns(2)

with left:
    service_summary = (
        filtered.groupby("InternetService", observed=True)
        .agg(
            Customers=("Churn", "size"),
            Churned=("Churn", lambda s: (s == "Yes").sum())
        )
        .reset_index()
    )

    service_summary["Churn Rate (%)"] = (
        service_summary["Churned"]
        / service_summary["Customers"] * 100
    )

    fig = px.bar(
        service_summary,
        x="InternetService",
        y="Churn Rate (%)",
        text="Churn Rate (%)",
        title="Churn Rate by Internet Service",
        hover_data=["Customers", "Churned"]
    )
    fig.update_traces(texttemplate="%{text:.1f}%")
    st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------
# CHART 4: CHURN BY TENURE
# --------------------------------------------------
with right:
    tenure_summary = (
        filtered.groupby("Tenure Group", observed=True)
        .agg(
            Customers=("Churn", "size"),
            Churned=("Churn", lambda s: (s == "Yes").sum())
        )
        .reset_index()
    )

    tenure_summary["Churn Rate (%)"] = (
        tenure_summary["Churned"]
        / tenure_summary["Customers"] * 100
    )

    fig = px.bar(
        tenure_summary,
        x="Tenure Group",
        y="Churn Rate (%)",
        text="Churn Rate (%)",
        title="Churn Rate by Customer Tenure",
        hover_data=["Customers", "Churned"]
    )
    fig.update_traces(texttemplate="%{text:.1f}%")
    st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------
# CHART 5: MONTHLY CHARGES
# --------------------------------------------------
st.divider()
st.subheader("Monthly Charges and Churn")

fig = px.histogram(
    filtered,
    x="MonthlyCharges",
    color="Churn",
    nbins=30,
    barmode="overlay",
    opacity=0.75,
    title="Monthly Charge Distribution by Churn Status",
    labels={
        "MonthlyCharges": "Monthly Charges ($)",
        "count": "Number of Customers",
        "Churn": "Customer Status"
    }
)
st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------
# MODEL PERFORMANCE
# --------------------------------------------------
st.divider()
st.subheader("Machine Learning Model Performance")

if COMPARISON_PATH.exists():
    comparison = pd.read_csv(COMPARISON_PATH)

    numeric_cols = [
        col for col in [
            "Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC"
        ]
        if col in comparison.columns
    ]

    if numeric_cols and "Model" in comparison.columns:
        st.dataframe(
            comparison.style.format(
                {col: "{:.4f}" for col in numeric_cols}
            ),
            use_container_width=True,
            hide_index=True
        )

        plot_data = comparison.melt(
            id_vars="Model",
            value_vars=numeric_cols,
            var_name="Metric",
            value_name="Score"
        )

        fig = px.bar(
            plot_data,
            x="Metric",
            y="Score",
            color="Model",
            barmode="group",
            title="Model Comparison",
            range_y=[0, 1]
        )
        st.plotly_chart(fig, use_container_width=True)
else:
    st.info(
        "Run compare_models.py to generate the model comparison report."
    )

# --------------------------------------------------
# BUSINESS TAKEAWAYS
# --------------------------------------------------
st.divider()
st.subheader("Business Takeaways")

if not contract_summary.empty:
    highest_contract = contract_summary.loc[
        contract_summary["Churn Rate (%)"].idxmax()
    ]
    st.write(
        f"- **Contract risk:** {highest_contract['Contract']} "
        f"customers have the highest churn rate in the current selection "
        f"({highest_contract['Churn Rate (%)']:.1f}%)."
    )

if not service_summary.empty:
    highest_service = service_summary.loc[
        service_summary["Churn Rate (%)"].idxmax()
    ]
    st.write(
        f"- **Service risk:** {highest_service['InternetService']} "
        f"customers have the highest churn rate in the current selection "
        f"({highest_service['Churn Rate (%)']:.1f}%)."
    )

if not tenure_summary.empty:
    highest_tenure = tenure_summary.loc[
        tenure_summary["Churn Rate (%)"].idxmax()
    ]
    st.write(
        f"- **Tenure risk:** the {highest_tenure['Tenure Group']} group "
        f"has the highest churn rate in the current selection "
        f"({highest_tenure['Churn Rate (%)']:.1f}%)."
    )

st.caption(
    "Note: These are observational patterns, not proof of causation. "
    "Model scores are evaluation results, not guarantees of future performance."
)
