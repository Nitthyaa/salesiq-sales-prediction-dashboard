"""
SalesIQ — Sales Prediction Dashboard
A modern SaaS-style Streamlit analytics application for predicting product sales
from advertising budgets and exploring model performance and business insights.
"""

import os
import altair as alt
import pandas as pd
import streamlit as st

from src.dashboard_utils import (
    CLEANED_DATA_PATH,
    COMPARISON_PATH,
    CORRELATION_PATH,
    ICONS,
    MODEL_PATH,
    PREDICTIONS_PATH,
    inject_custom_css,
    load_csv,
    load_model,
    render_kpi_card,
    render_page_header,
)

# ---------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------
st.set_page_config(
    page_title="SalesIQ — Sales Prediction Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()

# ---------------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------------
NAV_ITEMS = [
    ("Overview", ":material/dashboard:"),
    ("Sales Prediction", ":material/analytics:"),
    ("Model Performance", ":material/monitoring:"),
    ("Business Insights", ":material/lightbulb:"),
    ("About Project", ":material/info:"),
]

if "active_page" not in st.session_state:
    st.session_state["active_page"] = "Overview"

with st.sidebar:
    st.markdown(
        f"""
        <div class="sidebar-brand">
            {ICONS["brand"]}
            <div>
                <p class="sidebar-brand-title">SalesIQ</p>
                <span class="sidebar-brand-sub">Sales Analytics</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    for page_name, icon_name in NAV_ITEMS:
        is_active = st.session_state["active_page"] == page_name
        if st.button(
            page_name,
            key=f"nav_{page_name}",
            icon=icon_name,
            type="primary" if is_active else "secondary",
            width="stretch",
        ):
            st.session_state["active_page"] = page_name
            st.rerun()

    st.markdown("---")
    st.caption("CodeAlpha Internship Project\n\nModel: Random Forest Regressor")


# Load shared artifacts
df_cleaned = load_csv(CLEANED_DATA_PATH)
comparison_df = load_csv(COMPARISON_PATH)
corr_df = load_csv(CORRELATION_PATH)
predictions_df = load_csv(PREDICTIONS_PATH)


# ---------------------------------------------------------
# Page 1: Overview
# ---------------------------------------------------------
def render_overview():
    render_page_header(
        "Welcome to SalesIQ",
        "An interactive business intelligence dashboard for forecasting product sales from TV, Radio, and Newspaper advertising spend.",
    )

    total_records = len(df_cleaned) if df_cleaned is not None else 200
    if comparison_df is not None and not comparison_df.empty:
        rf_row = comparison_df[comparison_df["Model"].str.contains("Random Forest", case=False)].iloc[0]
        r2_pct = f"{rf_row['R2_Score'] * 100:.2f}%"
        mae_val = f"{rf_row['MAE']:.4f}"
    else:
        r2_pct = "98.13%"
        mae_val = "0.6203"

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Total Dataset Records", str(total_records), "Cleaned market observations", "database")
    with k2:
        render_kpi_card("Selected Model", "Random Forest", "Best test-set performer", "cpu")
    with k3:
        render_kpi_card("Model R² Score", r2_pct, "Variance explained on test data", "target")
    with k4:
        render_kpi_card("Mean Absolute Error", mae_val, "Average error (thousand units)", "activity")

    st.markdown("<div style='height: 1.25rem;'></div>", unsafe_allow_html=True)

    c_left, c_right = st.columns(2)

    with c_left:
        st.markdown('<div class="saas-card">', unsafe_allow_html=True)
        st.subheader("Advertising Channel Correlation with Sales")
        if corr_df is not None and not corr_df.empty:
            corr_chart = (
                alt.Chart(corr_df)
                .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6, size=34)
                .encode(
                    x=alt.X("Correlation_with_Sales:Q", title="Pearson Correlation", scale=alt.Scale(domain=[0, 1])),
                    y=alt.Y("Channel:N", sort="-x", title=None),
                    color=alt.Color(
                        "Correlation_with_Sales:Q",
                        scale=alt.Scale(range=["#93C5FD", "#2563EB"]),
                        legend=None,
                    ),
                    tooltip=[
                        alt.Tooltip("Channel:N", title="Channel"),
                        alt.Tooltip("Correlation_with_Sales:Q", title="Correlation", format=".3f"),
                    ],
                )
                .properties(height=250)
            )
            st.altair_chart(corr_chart, width="stretch")
        else:
            st.info("Correlation summary not found.")
        st.markdown("</div>", unsafe_allow_html=True)

    with c_right:
        st.markdown('<div class="saas-card">', unsafe_allow_html=True)
        st.subheader("Sales Distribution (200 Markets)")
        if df_cleaned is not None and not df_cleaned.empty:
            hist_chart = (
                alt.Chart(df_cleaned)
                .mark_bar(color="#2563EB", opacity=0.85, cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("Sales:Q", bin=alt.Bin(maxbins=15), title="Sales (thousand units)"),
                    y=alt.Y("count():Q", title="Number of Markets"),
                    tooltip=[
                        alt.Tooltip("Sales:Q", bin=alt.Bin(maxbins=15), title="Sales Range"),
                        alt.Tooltip("count():Q", title="Markets"),
                    ],
                )
                .properties(height=250)
            )
            st.altair_chart(hist_chart, width="stretch")
        else:
            dist_img = "visualizations/sales_distribution.png"
            if os.path.exists(dist_img):
                st.image(dist_img, caption="Sales Distribution (200 Markets)", width="stretch")
            else:
                st.info("Sales distribution chart not found.")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div style='height: 1.25rem;'></div>", unsafe_allow_html=True)
    st.markdown('<div class="saas-card">', unsafe_allow_html=True)
    st.subheader("Advertising Channel Relationships (EDA)")
    scatter_img = "visualizations/advertising_vs_sales_scatter.png"
    if os.path.exists(scatter_img):
        st.image(scatter_img, caption="TV, Radio, and Newspaper Budgets vs Sales", width="stretch")
    else:
        st.info("EDA scatter visualization not found.")
    st.markdown("</div>", unsafe_allow_html=True)


# ---------------------------------------------------------
# Page 2: Sales Prediction
# ---------------------------------------------------------
def render_sales_prediction():
    render_page_header(
        "Sales Prediction Workspace",
        "Enter planned advertising budgets for TV, Radio, and Newspaper to forecast expected sales using the trained Random Forest model.",
    )

    with st.form("prediction_form"):
        st.markdown("#### Advertising Budget Inputs")
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown(f'<div class="channel-header">{ICONS["tv"]}<span>TV Advertising Budget</span></div>', unsafe_allow_html=True)
            tv_budget = st.number_input(
                "TV Advertising Budget",
                min_value=0.0,
                max_value=1000.0,
                value=150.0,
                step=5.0,
                label_visibility="collapsed",
                help="Enter a non-negative TV advertising budget.",
            )

        with col2:
            st.markdown(f'<div class="channel-header">{ICONS["radio"]}<span>Radio Advertising Budget</span></div>', unsafe_allow_html=True)
            radio_budget = st.number_input(
                "Radio Advertising Budget",
                min_value=0.0,
                max_value=500.0,
                value=25.0,
                step=1.0,
                label_visibility="collapsed",
                help="Enter a non-negative Radio advertising budget.",
            )

        with col3:
            st.markdown(f'<div class="channel-header">{ICONS["newspaper"]}<span>Newspaper Advertising Budget</span></div>', unsafe_allow_html=True)
            newspaper_budget = st.number_input(
                "Newspaper Advertising Budget",
                min_value=0.0,
                max_value=500.0,
                value=30.0,
                step=1.0,
                label_visibility="collapsed",
                help="Enter a non-negative Newspaper advertising budget.",
            )

        st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)
        submitted = st.form_submit_button("Predict Sales", type="primary")

    if submitted:
        if tv_budget < 0 or radio_budget < 0 or newspaper_budget < 0:
            st.warning("Please enter non-negative values for all advertising budgets.")
            return

        model = load_model(MODEL_PATH)
        if model is None:
            st.error(
                f"Trained model file not found at `{MODEL_PATH}`. "
                "Please run `python src/train_model.py` first."
            )
            return

        input_df = pd.DataFrame(
            [[tv_budget, radio_budget, newspaper_budget]],
            columns=["TV", "Radio", "Newspaper"],
        )
        predicted_sales = float(model.predict(input_df)[0])
        total_budget = tv_budget + radio_budget + newspaper_budget

        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-label">Predicted Sales Output</div>
                <div class="result-value">{predicted_sales:.2f} thousand units</div>
                <div class="result-meta">
                    Generated by the pre-trained <strong>Random Forest Regressor</strong> for a total advertising spend of <strong>{total_budget:.1f}</strong>.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)
        b1, b2, b3 = st.columns(3)
        with b1:
            render_kpi_card("TV Budget Entered", f"{tv_budget:.1f}", "Television spend", "tv")
        with b2:
            render_kpi_card("Radio Budget Entered", f"{radio_budget:.1f}", "Radio spend", "radio")
        with b3:
            render_kpi_card("Newspaper Budget Entered", f"{newspaper_budget:.1f}", "Print newspaper spend", "newspaper")


# ---------------------------------------------------------
# Page 3: Model Performance
# ---------------------------------------------------------
def render_model_performance():
    render_page_header(
        "Model Performance & Evaluation",
        "Side-by-side comparison of Linear Regression and Random Forest Regressor on the 20% hold-out test set (40 markets).",
    )

    if comparison_df is not None and not comparison_df.empty:
        rf_row = comparison_df[comparison_df["Model"].str.contains("Random Forest", case=False)].iloc[0]

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card("MAE (Random Forest)", f"{rf_row['MAE']:.4f}", "Mean Absolute Error", "activity")
        with k2:
            render_kpi_card("MSE (Random Forest)", f"{rf_row['MSE']:.4f}", "Mean Squared Error", "activity")
        with k3:
            render_kpi_card("RMSE (Random Forest)", f"{rf_row['RMSE']:.4f}", "Root Mean Squared Error", "target")
        with k4:
            render_kpi_card("R² Score (Random Forest)", f"{rf_row['R2_Score']:.4f}", "98.13% variance explained", "cpu")

        st.markdown("<div style='height: 1.25rem;'></div>", unsafe_allow_html=True)

        c1, c2 = st.columns([1.1, 1.2])
        with c1:
            st.markdown('<div class="saas-card">', unsafe_allow_html=True)
            st.subheader("Model Comparison Table")
            st.dataframe(comparison_df, width="stretch", hide_index=True)
            st.markdown(
                """
                **Why Random Forest Regressor was selected:**
                - Achieved **R² = 0.9813** compared to **0.8994** for Linear Regression.
                - Reduced **MAE** (`0.6203` vs. `1.4608`) and **RMSE** (`0.7687` vs. `1.7816`) by more than half.
                - Captures non-linear interactions across TV, Radio, and Newspaper budgets.
                """
            )
            st.markdown("</div>", unsafe_allow_html=True)

        with c2:
            st.markdown('<div class="saas-card">', unsafe_allow_html=True)
            st.subheader("Error & Accuracy Comparison")
            melted = comparison_df.melt(
                id_vars="Model",
                value_vars=["MAE", "RMSE", "R2_Score"],
                var_name="Metric",
                value_name="Value",
            )
            comp_chart = (
                alt.Chart(melted)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("Metric:N", title=None),
                    y=alt.Y("Value:Q", title="Score / Error"),
                    color=alt.Color(
                        "Model:N",
                        scale=alt.Scale(
                            domain=["Linear Regression", "Random Forest Regressor"],
                            range=["#94A3B8", "#2563EB"],
                        ),
                    ),
                    xOffset="Model:N",
                    tooltip=["Model:N", "Metric:N", alt.Tooltip("Value:Q", format=".4f")],
                )
                .properties(height=270)
            )
            st.altair_chart(comp_chart, width="stretch")
            st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div style='height: 1.25rem;'></div>", unsafe_allow_html=True)

    p1, p2 = st.columns(2)
    with p1:
        st.markdown('<div class="saas-card">', unsafe_allow_html=True)
        st.subheader("Actual vs Predicted Sales (Random Forest)")
        rf_plot = "visualizations/random_forest_actual_vs_predicted.png"
        if os.path.exists(rf_plot):
            st.image(rf_plot, caption="Random Forest Regressor: Actual vs Predicted Sales", width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

    with p2:
        st.markdown('<div class="saas-card">', unsafe_allow_html=True)
        st.subheader("Residual Plot (Random Forest)")
        res_plot = "visualizations/best_model_residuals.png"
        if os.path.exists(res_plot):
            st.image(res_plot, caption="Residuals centered tightly around zero", width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)


# ---------------------------------------------------------
# Page 4: Business Insights
# ---------------------------------------------------------
def render_business_insights():
    render_page_header(
        "Business Insights",
        "Key takeaways from Exploratory Data Analysis (EDA) on how each advertising channel relates to product sales.",
    )

    corr_map = {}
    if corr_df is not None and not corr_df.empty:
        corr_map = dict(zip(corr_df["Channel"], corr_df["Correlation_with_Sales"]))

    tv_corr = corr_map.get("TV", 0.782224)
    radio_corr = corr_map.get("Radio", 0.576223)
    news_corr = corr_map.get("Newspaper", 0.228299)

    c1, c2, c3 = st.columns(3)
    with c1:
        render_kpi_card("TV Correlation", f"{tv_corr:.3f}", "Strongest positive relationship", "tv")
    with c2:
        render_kpi_card("Radio Correlation", f"{radio_corr:.3f}", "Moderate positive relationship", "radio")
    with c3:
        render_kpi_card("Newspaper Correlation", f"{news_corr:.3f}", "Weak positive relationship", "newspaper")

    st.markdown("<div style='height: 1.25rem;'></div>", unsafe_allow_html=True)

    left_col, right_col = st.columns([1.2, 1])
    with left_col:
        st.markdown('<div class="saas-card">', unsafe_allow_html=True)
        st.subheader("Interactive Channel Explorer")
        if df_cleaned is not None and not df_cleaned.empty:
            selected_channel = st.selectbox(
                "Select an advertising channel to inspect:",
                ["TV", "Radio", "Newspaper"],
            )
            scatter = (
                alt.Chart(df_cleaned)
                .mark_circle(size=70, opacity=0.75, color="#2563EB")
                .encode(
                    x=alt.X(f"{selected_channel}:Q", title=f"{selected_channel} Advertising Budget"),
                    y=alt.Y("Sales:Q", title="Sales (thousand units)"),
                    tooltip=[
                        alt.Tooltip(f"{selected_channel}:Q", title=f"{selected_channel} Budget"),
                        alt.Tooltip("Sales:Q", title="Sales"),
                    ],
                )
                .properties(height=300)
                .interactive()
            )
            st.altair_chart(scatter, width="stretch")
        else:
            scatter_img = "visualizations/advertising_vs_sales_scatter.png"
            if os.path.exists(scatter_img):
                st.image(scatter_img, caption="TV, Radio, and Newspaper Budgets vs Sales", width="stretch")
            else:
                st.info("Channel relationship chart not found.")
        st.markdown("</div>", unsafe_allow_html=True)

    with right_col:
        st.markdown('<div class="saas-card">', unsafe_allow_html=True)
        st.subheader("What This Means for Marketing")
        st.markdown(
            """
            - **TV leads the pack (0.782):** Higher TV advertising budgets show the clearest and most consistent upward relationship with Sales.
            - **Radio adds solid lift (0.576):** Radio shows a moderate positive relationship and works well as a supporting channel alongside TV.
            - **Newspaper has limited impact (0.228):** Print newspaper spend shows wide scatter and a much weaker link to sales performance.
            """
        )
        st.markdown(
            """
            <div class="disclaimer-box">
                <strong>Important Disclaimer:</strong> Correlation measures how strongly two variables move together—it does <strong>not</strong> prove cause and effect. Controlled experiments and market context should guide final budget allocation decisions.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)


# ---------------------------------------------------------
# Page 5: About Project
# ---------------------------------------------------------
def render_about_project():
    render_page_header(
        "About This Project",
        "End-to-end CodeAlpha Data Science project: Sales Prediction Using Python.",
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="saas-card">', unsafe_allow_html=True)
        st.subheader("Project Overview & Problem Statement")
        st.markdown(
            """
            Businesses invest across multiple advertising channels without always knowing how each channel contributes to overall sales.

            **Problem Statement:** Build a reliable machine learning pipeline that cleans historical advertising data, uncovers channel insights through Exploratory Data Analysis (EDA), compares regression models, and delivers real-time sales forecasts through an intuitive web dashboard.
            """
        )
        st.subheader("Dataset Information")
        st.markdown(
            """
            - **Source:** `dataset/Advertising_cleaned.csv`
            - **Records:** `200` market observations
            - **Features:** `TV`, `Radio`, `Newspaper` (advertising budgets)
            - **Target:** `Sales` (product sales in thousand units)
            """
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="saas-card">', unsafe_allow_html=True)
        st.subheader("Technologies Used")
        st.markdown(
            """
            - **Python** — Core programming language
            - **Pandas & NumPy** — Data cleaning, transformation, and numerical analysis
            - **Matplotlib, Seaborn & Altair** — Static and interactive data visualizations
            - **Scikit-learn** — Linear Regression & Random Forest Regressor training and evaluation
            - **Streamlit** — Interactive SaaS-style analytics web application
            """
        )
        st.subheader("Machine Learning Workflow")
        st.markdown(
            """
            1. **Data Inspection & Cleaning:** Removed `Unnamed: 0`, verified zero nulls/duplicates/negatives.
            2. **Exploratory Data Analysis:** Computed correlations, distributions, and outlier checks.
            3. **Model Training:** 80/20 train-test split (`random_state=42`) comparing Linear Regression and Random Forest Regressor.
            4. **Evaluation & Selection:** Selected **Random Forest Regressor** (`R² = 0.9813`, `MAE = 0.6203`, `RMSE = 0.7687`).
            5. **Dashboard Delivery:** Deployed locally via **SalesIQ** (`app.py`).
            """
        )
        st.markdown("</div>", unsafe_allow_html=True)


# ---------------------------------------------------------
# Route to Active Page
# ---------------------------------------------------------
active_page = st.session_state["active_page"]
if active_page == "Overview":
    render_overview()
elif active_page == "Sales Prediction":
    render_sales_prediction()
elif active_page == "Model Performance":
    render_model_performance()
elif active_page == "Business Insights":
    render_business_insights()
elif active_page == "About Project":
    render_about_project()
