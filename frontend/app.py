from pathlib import Path
import os
import json

import requests
import pandas as pd
import plotly.express as px
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "dataset" / "pricepulse_demo.csv"
API = os.getenv("PRICEPULSE_API_URL", "http://127.0.0.1:8000").rstrip("/")
METRICS_PATH = ROOT / "models" / "metrics.json"


st.set_page_config(
    page_title="PricePulse AI",
    page_icon="\U0001F4B9",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp {
        background: #0b1220;
        color: #e8eef8;
    }
    [data-testid="stMetric"] {
        background: #141f32;
        padding: 15px;
        border: 1px solid #26364e;
        border-radius: 12px;
    }
    .block-container {
        padding-top: 1.4rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("\U0001F4B9 PricePulse AI")
st.caption("Advanced Dynamic Pricing | XGBoost | SHAP Explainable AI")

# Check the backend connection before loading the dashboard.
try:
    health_response = requests.get(f"{API}/health", timeout=3)
    health_response.raise_for_status()
    health = health_response.json()

    if health.get("status") != "online":
        raise RuntimeError("API is not online")

except Exception:
    st.sidebar.error("API Offline — please start the backend.")
    st.error("The PricePulse API is unavailable. Start the backend using run.bat, then refresh this page.")
    st.stop()

st.sidebar.success("API Connection Online")
st.sidebar.header("Product inputs")

category = st.sidebar.selectbox(
    "Product category",
    ["Electronics", "Fashion", "Home", "Beauty", "Sports"],
)

base = st.sidebar.number_input(
    "Current/base price (₹)",
    min_value=10.0,
    value=999.0,
    step=50.0,
)

cost = st.sidebar.number_input(
    "Unit cost (₹)",
    min_value=1.0,
    value=600.0,
    step=25.0,
)

demand = st.sidebar.slider("Demand index", 0, 100, 65)

stock = st.sidebar.number_input(
    "Available inventory",
    min_value=0,
    value=75,
    step=5,
)

competitor = st.sidebar.number_input(
    "Competitor price (₹)",
    min_value=1.0,
    value=949.0,
    step=25.0,
)

season = st.sidebar.slider(
    "Seasonality factor",
    0.5,
    1.8,
    1.0,
    0.05,
)

model_name = st.sidebar.selectbox(
    "Prediction model",
    ["XGBoost", "Random Forest"],
)

payload = {
    "category": category,
    "base_price": base,
    "unit_cost": cost,
    "demand_index": demand,
    "inventory": stock,
    "competitor_price": competitor,
    "seasonality": season,
    "model_name": model_name,
}

try:
    data = pd.read_csv(DATA_PATH)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
except Exception:
    data = pd.DataFrame()
    metrics = {}

tabs = st.tabs(
    [
        "Overview",
        "AI Recommendation",
        "SHAP Explanation",
        "Price Optimizer",
        "Prediction History",
        "Model Comparison",
        "Dataset",
    ]
)

# ---------------------------------------------------------------------
# Overview
# ---------------------------------------------------------------------
with tabs[0]:
    try:
        stats_response = requests.get(f"{API}/stats", timeout=5)
        stats_response.raise_for_status()
        stats = stats_response.json()

        col_a, col_b, col_c, col_d = st.columns(4)

        col_a.metric("Demo dataset", f"{len(data):,} records")
        col_b.metric("Saved predictions", f"{stats['total_predictions']:,}")
        col_c.metric(
            "Average suggested price",
            f"₹{stats['average_recommended_price']:,.0f}",
        )
        col_d.metric("Selected model", metrics.get("selected_model", "—"))

        st.subheader("Product pricing landscape")

        if not data.empty:
            figure = px.scatter(
                data.sample(min(300, len(data)), random_state=7),
                x="base_price",
                y="recommended_price",
                color="category",
                hover_data=["demand_index", "inventory"],
            )
            st.plotly_chart(figure, use_container_width=True)

        st.info(
            "Demonstration data is synthetic. Live marketplace competitor "
            "feeds are not connected."
        )

    except Exception as error:
        st.error(f"Could not load dashboard statistics: {error}")

# ---------------------------------------------------------------------
# AI Recommendation
# ---------------------------------------------------------------------
with tabs[1]:
    st.subheader("AI price recommendation")

    if st.button("Generate recommendation", type="primary"):
        try:
            response = requests.post(
                f"{API}/predict",
                json=payload,
                timeout=30,
            )
            response.raise_for_status()
            st.session_state["latest"] = response.json()
        except Exception as error:
            st.error(f"Prediction failed: {error}")

    result = st.session_state.get("latest")

    if result:
        st.success(f"Prediction #{result['prediction_id']} saved")

        col_x, col_y, col_z = st.columns(3)

        col_x.metric(
            "Recommended price",
            f"₹{result['recommended_price']:,.2f}",
            f"{result['price_change_pct']:+.2f}%",
        )
        col_y.metric(
            "Estimated unit margin",
            f"₹{result['estimated_margin']:,.2f}",
        )
        col_z.metric(
            "Margin rate",
            f"{result['margin_rate_pct']:.2f}%",
        )

        st.caption(
            f"Model: {result['model_name']} | {result['note']}"
        )

# ---------------------------------------------------------------------
# SHAP Explanation
# ---------------------------------------------------------------------
with tabs[2]:
    st.subheader("Why did the model recommend this price?")

    if st.button("Explain this product with SHAP"):
        try:
            response = requests.post(
                f"{API}/explain",
                json=payload,
                timeout=90,
            )
            response.raise_for_status()
            st.session_state["shap_result"] = response.json()
        except Exception as error:
            st.error(f"Explanation failed: {error}")

    explanation = st.session_state.get("shap_result")

    if explanation:
        shap_df = pd.DataFrame(explanation["feature_impacts"])

        figure = px.bar(
            shap_df.sort_values("impact"),
            x="impact",
            y="feature",
            color="direction",
            title="SHAP feature contributions",
            orientation="h",
        )
        st.plotly_chart(figure, use_container_width=True)
        st.dataframe(shap_df, use_container_width=True, hide_index=True)

        st.caption(
            "Positive SHAP values push the model estimate upward; "
            "negative values push it downward."
        )

# ---------------------------------------------------------------------
# Price Optimizer
# ---------------------------------------------------------------------
with tabs[3]:
    st.subheader("Scenario-based price and revenue simulator")

    elasticity = st.slider(
        "Illustrative price elasticity",
        min_value=-3.0,
        max_value=-0.1,
        value=-1.2,
        step=0.1,
    )

    expected_units = st.number_input(
        "Estimated units at current price",
        min_value=1,
        value=100,
    )

    scenarios = []

    for price in [
        base * factor
        for factor in [0.80, 0.85, 0.90, 0.95, 1.0, 1.05, 1.10, 1.15, 1.20]
    ]:
        units = expected_units * (price / base) ** elasticity
        revenue = price * units
        profit = (price - cost) * units

        scenarios.append(
            {
                "price": round(price, 2),
                "estimated_units": round(units, 1),
                "revenue": round(revenue, 2),
                "gross_profit_estimate": round(profit, 2),
            }
        )

    optimizer_df = pd.DataFrame(scenarios)

    figure = px.line(
        optimizer_df,
        x="price",
        y=["revenue", "gross_profit_estimate"],
        title="Illustrative revenue and gross-profit scenarios",
    )
    st.plotly_chart(figure, use_container_width=True)

    best_scenario = optimizer_df.loc[
        optimizer_df["gross_profit_estimate"].idxmax()
    ]

    st.metric(
        "Best scenario in this illustrative grid",
        f"₹{best_scenario['price']:,.2f}",
        f"Estimated gross profit ₹{best_scenario['gross_profit_estimate']:,.0f}",
    )

    st.dataframe(
        optimizer_df,
        use_container_width=True,
        hide_index=True,
    )

    st.warning(
        "This is a scenario calculator using your assumed elasticity and "
        "unit volume, not a validated demand forecast."
    )

# ---------------------------------------------------------------------
# Prediction History
# ---------------------------------------------------------------------
with tabs[4]:
    try:
        history_response = requests.get(
            f"{API}/history?limit=200",
            timeout=10,
        )
        history_response.raise_for_status()

        history = history_response.json()
        history_df = pd.DataFrame(history["items"])

        if history_df.empty:
            st.info("No predictions saved yet.")
        else:
            st.metric("Saved predictions", history["count"])
            st.dataframe(
                history_df,
                use_container_width=True,
                hide_index=True,
            )
            st.download_button(
                "Download history CSV",
                history_df.to_csv(index=False),
                "pricepulse_history.csv",
                "text/csv",
            )

    except Exception as error:
        st.error(f"Could not load prediction history: {error}")

# ---------------------------------------------------------------------
# Model Comparison
# ---------------------------------------------------------------------
with tabs[5]:
    st.subheader("Random Forest vs XGBoost")

    model_report = metrics.get("models", {})

    if model_report:
        comparison_df = (
            pd.DataFrame(model_report)
            .T
            .reset_index(names="model")
        )

        st.dataframe(
            comparison_df,
            use_container_width=True,
            hide_index=True,
        )

        figure = px.bar(
            comparison_df,
            x="model",
            y=["MAE", "RMSE"],
            barmode="group",
            title="Error comparison (lower is better)",
        )
        st.plotly_chart(figure, use_container_width=True)

        st.success(
            f"Lowest test MAE: {metrics.get('selected_model')}"
        )

        st.caption(
            "Metrics are from a held-out split of synthetic demonstration data."
        )
    else:
        st.warning("Model comparison metrics are not available.")

# ---------------------------------------------------------------------
# Dataset Explorer
# ---------------------------------------------------------------------
with tabs[6]:
    st.subheader("Synthetic dataset explorer")

    if not data.empty:
        st.dataframe(
            data.head(100),
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            "Download demo dataset",
            data.to_csv(index=False),
            "pricepulse_demo.csv",
            "text/csv",
        )
    else:
        st.warning("The demo dataset could not be loaded.")
