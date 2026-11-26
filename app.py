"""
RetailAI — Streamlit MVP Dashboard
AI-Powered Intelligent Retail Demand Forecasting & Inventory Risk Prediction
"""

from typing import Optional, Tuple

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_generator import generate_sample_data
from src.forecasting import forecast_moving_average
from src.inventory_risk import evaluate_portfolio_risk, get_latest_product_inventory
from src.sentiment import analyze_reviews


st.set_page_config(
    page_title="RetailAI — Demand & Inventory Risk MVP",
    page_icon="📦",
    layout="wide",
)

RISK_COLORS = {
    "Healthy": "#2E7D32",
    "Understock Risk": "#D32F2F",
    "Overstock Risk": "#ED6C02",
    "Potential Obsolescence": "#6A1B9A",
}

REQUIRED_SALES_COLS = {"date", "product_id", "units_sold"}


@st.cache_data
def load_default_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load cached 90-day synthetic retail dataset."""
    return generate_sample_data(days=90, seed=42)


def normalize_uploaded_sales(df: pd.DataFrame) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """
    Validate and normalize an uploaded sales CSV without blindly converting
    missing values into zero sales.
    """
    cleaned = df.copy()
    cleaned.columns = [
        str(c).strip().lower().replace(" ", "_").replace("-", "_")
        for c in cleaned.columns
    ]

    # Map common inventory column aliases to `current_inventory`
    if "current_inventory" not in cleaned.columns:
        inventory_aliases = [
            "inventory",
            "stock",
            "current_stock",
            "inventory_quantity",
            "inventory_qty",
            "stock_quantity",
            "stock_level",
            "qty_on_hand",
            "on_hand",
            "available_stock",
        ]
        for alias in inventory_aliases:
            if alias in cleaned.columns:
                cleaned["current_inventory"] = cleaned[alias]
                break

    missing_cols = REQUIRED_SALES_COLS - set(cleaned.columns)
    if missing_cols:
        return None, (
            f"Uploaded sales CSV is missing required column(s): {', '.join(sorted(missing_cols))}. "
            "Required columns are: date, product_id, units_sold."
        )

    cleaned["product_id"] = cleaned["product_id"].astype(str).str.strip()
    cleaned = cleaned[cleaned["product_id"] != ""].copy()

    if "product_name" not in cleaned.columns:
        cleaned["product_name"] = cleaned["product_id"]
    else:
        cleaned["product_name"] = cleaned["product_name"].fillna(cleaned["product_id"]).astype(str)

    if "category" not in cleaned.columns:
        cleaned["category"] = "General"
    else:
        cleaned["category"] = cleaned["category"].fillna("General").astype(str)

    if "price" not in cleaned.columns:
        cleaned["price"] = 0.0
    if "current_inventory" not in cleaned.columns:
        cleaned["current_inventory"] = 0.0
    else:
        cleaned["current_inventory"] = pd.to_numeric(
            cleaned["current_inventory"].astype(str).str.replace(",", "", regex=False).str.strip(),
            errors="coerce",
        )
    if "lead_time_days" not in cleaned.columns:
        cleaned["lead_time_days"] = 7

    # Parse dates; drop rows with unparseable dates
    cleaned["date"] = pd.to_datetime(cleaned["date"], errors="coerce")
    cleaned = cleaned.dropna(subset=["date"])
    if cleaned.empty:
        return None, "Uploaded sales CSV has no valid date rows."

    # Keep units_sold NaN as NaN (missing) rather than converting to 0
    cleaned["units_sold"] = pd.to_numeric(cleaned["units_sold"], errors="coerce")
    cleaned["date"] = cleaned["date"].dt.strftime("%Y-%m-%d")

    return cleaned, None


def render_risk_banner(risk_row: pd.Series) -> None:
    """Display a clear product-level risk alert, explanation, and recommendation."""
    primary = risk_row["primary_risk"]
    secondary = risk_row["secondary_risks"]
    explanation = risk_row["explanation"]
    recommendation = risk_row["recommendation"]

    sec_text = f" | **Secondary indicator(s):** {secondary}" if secondary != "None" else ""
    body = (
        f"**Primary Risk:** {primary}{sec_text}\n\n"
        f"**Why it was flagged:** {explanation}\n\n"
        f"**Recommendation:** {recommendation}"
    )

    if primary in ("Potential Obsolescence", "Understock Risk"):
        st.error(body)
    elif primary == "Overstock Risk":
        st.warning(body)
    else:
        st.success(body)


def build_sales_forecast_chart(
    history_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    product_name: str,
) -> go.Figure:
    """Create a Plotly chart clearly distinguishing actual history from baseline forecast."""
    fig = go.Figure()

    # Actual historical sales (connectgaps=False preserves missing-date gaps honestly)
    fig.add_trace(
        go.Scatter(
            x=history_df["date"],
            y=history_df["units_sold"],
            mode="lines+markers",
            name="Actual Historical Sales",
            line=dict(color="#1565C0", width=2.5),
            marker=dict(size=5, color="#1565C0"),
            connectgaps=False,
        )
    )

    # 7-Day Moving Average Baseline Forecast
    if not forecast_df.empty:
        # Connect smoothly from last valid or last historical point for visual continuity
        fig.add_trace(
            go.Scatter(
                x=forecast_df["date"],
                y=forecast_df["forecast_units"],
                mode="lines+markers",
                name="7-Day Moving Average Forecast (Baseline)",
                line=dict(color="#EF6C00", width=2.5, dash="dash"),
                marker=dict(size=7, symbol="diamond", color="#EF6C00"),
            )
        )

        last_hist_date = history_df["date"].max()
        fig.add_vline(
            x=last_hist_date,
            line_width=1.5,
            line_dash="dot",
            line_color="#757575",
        )
        fig.add_annotation(
            x=last_hist_date,
            y=1.05,
            yref="paper",
            text="Forecast Horizon (Baseline)",
            showarrow=False,
            xanchor="left",
            font=dict(size=11, color="#555555"),
        )

    fig.update_layout(
        title=f"Daily Sales History & 7-Day Baseline Forecast — {product_name}",
        xaxis_title="Date",
        yaxis_title="Units Sold",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=60, b=20),
        height=380,
    )
    return fig


def build_sentiment_chart(sentiment_summary: dict, product_name: str) -> go.Figure:
    """Create a Plotly bar chart for VADER sentiment distribution."""
    sent_df = pd.DataFrame(
        {
            "Sentiment": ["Positive", "Neutral", "Negative"],
            "Reviews": [
                sentiment_summary["positive_count"],
                sentiment_summary["neutral_count"],
                sentiment_summary["negative_count"],
            ],
            "Percentage": [
                sentiment_summary["positive_pct"],
                sentiment_summary["neutral_pct"],
                sentiment_summary["negative_pct"],
            ],
        }
    )

    fig = px.bar(
        sent_df,
        x="Sentiment",
        y="Reviews",
        text=sent_df.apply(lambda r: f"{int(r['Reviews'])} ({r['Percentage']}%)", axis=1),
        color="Sentiment",
        color_discrete_map={
            "Positive": "#2E7D32",
            "Neutral": "#78909C",
            "Negative": "#C62828",
        },
        title=f"Customer Sentiment (VADER) — {product_name}",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        showlegend=False,
        yaxis_title="Number of Reviews",
        xaxis_title="",
        margin=dict(l=20, r=20, t=55, b=20),
        height=380,
    )
    return fig


def main() -> None:
    st.title("📦 RetailAI: Demand Forecasting & Inventory Risk MVP")
    st.caption(
        "Combines a **7-Day Moving Average Baseline** with **VADER Customer Sentiment** "
        "and transparent rule-based inventory risk alerts."
    )

    default_sales, default_reviews = load_default_data()

    # ---------------- Sidebar ----------------
    with st.sidebar:
        st.header("Data Source")
        uploaded_sales = st.file_uploader(
            "Upload Sales CSV (optional)",
            type=["csv"],
            help="Required columns: date, product_id, units_sold. Optional: product_name, category, price, current_inventory, lead_time_days.",
        )
        uploaded_reviews = st.file_uploader(
            "Upload Customer Reviews CSV (optional)",
            type=["csv"],
            help="Required columns: product_id, review_text. Optional: review_date.",
        )

        st.download_button(
            label="Download Sample Sales CSV",
            data=default_sales.to_csv(index=False).encode("utf-8"),
            file_name="sample_retail_sales.csv",
            mime="text/csv",
        )

    # Resolve active datasets
    if uploaded_sales is not None:
        raw_sales = pd.read_csv(uploaded_sales)
        sales_df, err = normalize_uploaded_sales(raw_sales)
        if err:
            st.error(err)
            st.info("Falling back to the built-in 90-day sample dataset.")
            sales_df = default_sales
        else:
            st.sidebar.success(f"Loaded {len(sales_df):,} sales rows from CSV.")
    else:
        sales_df = default_sales
        st.sidebar.info("Using built-in 90-day sample dataset (12 products).")

    if uploaded_reviews is not None:
        reviews_df = pd.read_csv(uploaded_reviews)
        reviews_df.columns = [str(c).strip().lower() for c in reviews_df.columns]
    elif uploaded_sales is not None:
        # When custom sales CSV is uploaded without reviews CSV, don't mismatch sample reviews
        reviews_df = pd.DataFrame(columns=["product_id", "review_date", "review_text"])
    else:
        reviews_df = default_reviews

    # Evaluate portfolio risk
    portfolio_df = evaluate_portfolio_risk(sales_df, reviews_df)
    if portfolio_df.empty:
        st.warning("No product records available to analyze.")
        return

    # Product selector in sidebar
    with st.sidebar:
        st.header("Product Filter")
        product_options = {
            f"{row['product_id']} — {row['product_name']} ({row['primary_risk']})": row["product_id"]
            for _, row in portfolio_df.iterrows()
        }
        selected_label = st.selectbox("Select a product", list(product_options.keys()))
        selected_pid = product_options[selected_label]

    # ---------------- Top KPI Cards ----------------
    total_products = len(portfolio_df)
    total_sales = int(pd.to_numeric(sales_df["units_sold"], errors="coerce").fillna(0).clip(lower=0).sum())
    total_inventory = int(portfolio_df["current_inventory"].sum())
    high_risk_count = int(portfolio_df["is_high_risk"].sum())
    overstock_count = int((portfolio_df["primary_risk"] == "Overstock Risk").sum())

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric("Total Products", f"{total_products}")
    kpi2.metric("Total Sales (Units)", f"{total_sales:,}")
    kpi3.metric("Current Inventory (Units)", f"{total_inventory:,}")
    kpi4.metric(
        "High-Risk Products",
        f"{high_risk_count}",
        delta=f"{overstock_count} overstocked" if overstock_count else "0 overstocked",
        delta_color="off",
    )

    st.divider()

    # ---------------- Product Deep-Dive ----------------
    selected_risk = portfolio_df[portfolio_df["product_id"] == selected_pid].iloc[0]
    selected_current_stock = get_latest_product_inventory(sales_df, selected_pid)
    forecast_res = forecast_moving_average(sales_df, selected_pid, window=7, horizon=7)
    scored_reviews, sentiment_sum = analyze_reviews(reviews_df, product_id=selected_pid)

    st.subheader(f"Product Analysis: {selected_risk['product_name']} (`{selected_pid}`)")
    render_risk_banner(selected_risk)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Current Stock", f"{selected_current_stock:,} units")
    m2.metric("Supplier Lead Time", f"{selected_risk['lead_time_days']} days")
    m3.metric("Baseline Demand / Day", f"{forecast_res['avg_daily_demand']:.2f} units")
    m4.metric("Stock Coverage", selected_risk["stock_coverage_display"])
    m5.metric("Reorder Point", f"{selected_risk['reorder_point']:.0f} units")

    chart_col1, chart_col2 = st.columns([2, 1])

    with chart_col1:
        st.plotly_chart(
            build_sales_forecast_chart(
                forecast_res["history_df"],
                forecast_res["forecast_df"],
                selected_risk["product_name"],
            ),
            use_container_width=True,
        )
        dq = forecast_res["data_quality"]
        mae_text = (
            f"{forecast_res['baseline_mae']:.2f} units/day"
            if forecast_res["baseline_mae"] is not None
            else "N/A (insufficient history)"
        )
        st.caption(
            f"**Model:** {forecast_res['model_label']} | "
            f"**Rolling 7d Baseline Check (MAE):** {mae_text} | "
            f"**Data Quality:** {dq['valid_records']} valid days, "
            f"{dq['zero_sales_days']} zero-sales days, "
            f"{dq['missing_value_count']} missing values, "
            f"{dq['missing_date_count']} unrecorded dates."
        )

    with chart_col2:
        if sentiment_sum["total_reviews"] > 0:
            st.plotly_chart(
                build_sentiment_chart(sentiment_sum, selected_risk["product_name"]),
                use_container_width=True,
            )
            st.caption(
                f"**Overall VADER Sentiment:** {sentiment_sum['overall_label']} "
                f"(Avg Compound: {sentiment_sum['avg_compound']:+.3f} across "
                f"{sentiment_sum['total_reviews']} reviews)"
            )
        else:
            st.info("No customer reviews available for this product.")

    if not scored_reviews.empty:
        with st.expander("View Customer Reviews & VADER Scores"):
            display_rev = scored_reviews[["review_date", "sentiment", "compound", "review_text"]].copy()
            st.dataframe(display_rev, use_container_width=True, hide_index=True)

    st.divider()

    # ---------------- Portfolio-Wide Inventory Risk ----------------
    st.subheader("Portfolio-Wide Inventory Risk Overview")
    p_col1, p_col2 = st.columns(2)

    with p_col1:
        risk_counts = (
            portfolio_df["primary_risk"]
            .value_counts()
            .rename_axis("Risk Category")
            .reset_index(name="Products")
        )
        fig_risk = px.bar(
            risk_counts,
            x="Risk Category",
            y="Products",
            color="Risk Category",
            color_discrete_map=RISK_COLORS,
            text="Products",
            title="Products by Primary Inventory Risk",
        )
        fig_risk.update_traces(textposition="outside")
        fig_risk.update_layout(showlegend=False, height=360, margin=dict(l=20, r=20, t=55, b=20))
        st.plotly_chart(fig_risk, use_container_width=True)

    with p_col2:
        cov_df = portfolio_df.sort_values("stock_coverage_days", ascending=True).copy()
        cov_df["capped_coverage"] = cov_df["stock_coverage_days"].clip(upper=120)
        fig_cov = px.bar(
            cov_df,
            x="capped_coverage",
            y="product_name",
            orientation="h",
            color="primary_risk",
            color_discrete_map=RISK_COLORS,
            title="Stock Coverage (Days, capped at 120d for readability)",
            labels={"capped_coverage": "Coverage (Days)", "product_name": "Product", "primary_risk": "Primary Risk"},
        )
        fig_cov.update_layout(height=360, margin=dict(l=20, r=20, t=55, b=20))
        st.plotly_chart(fig_cov, use_container_width=True)

    st.markdown("#### Product-Level Risk Alerts & Recommendations")
    table_cols = [
        "product_id",
        "product_name",
        "category",
        "current_inventory",
        "avg_daily_demand",
        "stock_coverage_display",
        "reorder_point",
        "avg_sentiment",
        "primary_risk",
        "secondary_risks",
        "explanation",
        "recommendation",
    ]
    st.dataframe(
        portfolio_df[table_cols].rename(
            columns={
                "product_id": "ID",
                "product_name": "Product",
                "category": "Category",
                "current_inventory": "Inventory",
                "avg_daily_demand": "7d Avg Demand/Day",
                "stock_coverage_display": "Stock Coverage",
                "reorder_point": "Reorder Point",
                "avg_sentiment": "VADER Avg",
                "primary_risk": "Primary Risk",
                "secondary_risks": "Secondary Indicators",
                "explanation": "Risk Explanation",
                "recommendation": "Recommendation",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )


if __name__ == "__main__":
    main()
