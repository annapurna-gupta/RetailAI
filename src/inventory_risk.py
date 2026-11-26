"""
Inventory risk & recommendation engine for the RetailAI MVP.

Computes stock coverage, reorder points, and transparent rule-based risk
classifications. Assigns one primary risk category per product while
preserving any secondary risk indicators in the explanation.
"""

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.forecasting import forecast_moving_average
from src.sentiment import analyze_reviews


SAFETY_STOCK_DAYS = 3
OVERSTOCK_COVERAGE_THRESHOLD_DAYS = 60.0
OBSOLESCENCE_DEMAND_THRESHOLD = 0.8
OBSOLESCENCE_TREND_DROP_RATIO = 0.6


def evaluate_product_risk(
    product_meta: Dict[str, Any],
    forecast_result: Dict[str, Any],
    sentiment_summary: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Evaluate inventory metrics and transparent risk rules for a single product.
    Assigns one primary risk category and preserves secondary indicators.
    """
    product_id = product_meta["product_id"]
    product_name = product_meta["product_name"]
    category = product_meta.get("category", "General")
    price = float(product_meta.get("price", 0.0))
    current_inventory = float(product_meta.get("current_inventory", 0.0))
    lead_time_days = float(product_meta.get("lead_time_days", 7.0))

    avg_daily_demand = float(forecast_result.get("avg_daily_demand", 0.0))
    recent_30d_avg = float(forecast_result.get("recent_30d_avg", 0.0))
    prior_avg = float(forecast_result.get("prior_avg", 0.0))

    # Stock coverage and reorder point
    if avg_daily_demand > 0:
        stock_coverage_days = round(current_inventory / avg_daily_demand, 1)
    elif current_inventory > 0:
        stock_coverage_days = float("inf")
    else:
        stock_coverage_days = 0.0

    safety_stock = avg_daily_demand * SAFETY_STOCK_DAYS
    reorder_point = round((avg_daily_demand * lead_time_days) + safety_stock, 1)

    sales_trend_ratio = (recent_30d_avg / prior_avg) if prior_avg > 0 else 1.0

    total_reviews = int(sentiment_summary.get("total_reviews", 0))
    avg_compound = float(sentiment_summary.get("avg_compound", 0.0))
    negative_pct = float(sentiment_summary.get("negative_pct", 0.0))
    has_negative_sentiment = total_reviews > 0 and (
        avg_compound <= -0.05 or negative_pct >= 40.0
    )

    # Evaluate each risk rule independently
    triggered_risks: List[str] = []
    reasons: List[str] = []

    is_obsolete = (
        current_inventory > 0
        and has_negative_sentiment
        and (
            avg_daily_demand < OBSOLESCENCE_DEMAND_THRESHOLD
            or sales_trend_ratio < OBSOLESCENCE_TREND_DROP_RATIO
        )
    )
    if is_obsolete:
        triggered_risks.append("Potential Obsolescence")
        reasons.append(
            f"Recent demand is low/declining ({avg_daily_demand:.2f} units/day; "
            f"30d vs. prior ratio {sales_trend_ratio:.2f}) alongside negative customer "
            f"sentiment (avg VADER {avg_compound:+.2f}, {negative_pct:.0f}% negative) "
            f"with {int(current_inventory)} units still in stock."
        )

    is_understock = avg_daily_demand > 0 and (
        current_inventory <= reorder_point or stock_coverage_days < lead_time_days
    )
    if is_understock:
        triggered_risks.append("Understock Risk")
        reasons.append(
            f"Current stock ({int(current_inventory)} units) covers {stock_coverage_days:.1f} days, "
            f"which is at or below the reorder point ({reorder_point:.0f} units) "
            f"or the {int(lead_time_days)}-day supplier lead time."
        )

    is_overstock = (
        stock_coverage_days > OVERSTOCK_COVERAGE_THRESHOLD_DAYS
        or (avg_daily_demand == 0 and current_inventory > 0)
    )
    if is_overstock:
        triggered_risks.append("Overstock Risk")
        cov_text = (
            "no recent daily demand"
            if np.isinf(stock_coverage_days)
            else f"{stock_coverage_days:.1f} days of coverage (>{int(OVERSTOCK_COVERAGE_THRESHOLD_DAYS)} days)"
        )
        reasons.append(
            f"Inventory of {int(current_inventory)} units represents {cov_text}."
        )

    # Primary risk precedence: Potential Obsolescence > Understock Risk > Overstock Risk > Healthy
    if not triggered_risks:
        primary_risk = "Healthy"
        secondary_risks: List[str] = []
        explanation = (
            f"Inventory ({int(current_inventory)} units, {stock_coverage_days:.1f} days coverage) "
            f"is above the reorder point ({reorder_point:.0f} units) and within healthy bounds."
        )
        recommendation = "Maintain current replenishment schedule and monitor weekly."
    else:
        primary_risk = triggered_risks[0]
        secondary_risks = triggered_risks[1:]
        explanation = reasons[0]
        if secondary_risks:
            explanation += f" Secondary indicator(s): {', '.join(secondary_risks)} — " + " ".join(reasons[1:])

        if primary_risk == "Potential Obsolescence":
            recommendation = (
                "Pause reorders immediately, review negative customer feedback, and consider "
                "a markdown or clearance bundle to recover tied-up capital."
            )
        elif primary_risk == "Understock Risk":
            suggested_order = max(1, int(round((avg_daily_demand * (lead_time_days + 14)) - current_inventory)))
            recommendation = (
                f"Place a replenishment order soon (suggested ~{suggested_order} units to cover "
                f"lead time plus 2 weeks of demand)."
            )
        else:  # Overstock Risk
            recommendation = (
                "Hold new purchase orders and consider targeted promotions or bundling "
                "to bring stock coverage below 60 days."
            )

    coverage_display = "No recent demand" if np.isinf(stock_coverage_days) else f"{stock_coverage_days:.1f} days"
    coverage_numeric = 999.0 if np.isinf(stock_coverage_days) else stock_coverage_days

    return {
        "product_id": product_id,
        "product_name": product_name,
        "category": category,
        "price": price,
        "current_inventory": int(current_inventory),
        "lead_time_days": int(lead_time_days),
        "avg_daily_demand": avg_daily_demand,
        "reorder_point": reorder_point,
        "stock_coverage_days": coverage_numeric,
        "stock_coverage_display": coverage_display,
        "avg_sentiment": avg_compound,
        "negative_pct": negative_pct,
        "primary_risk": primary_risk,
        "secondary_risks": ", ".join(secondary_risks) if secondary_risks else "None",
        "is_high_risk": primary_risk in ("Understock Risk", "Potential Obsolescence"),
        "explanation": explanation,
        "recommendation": recommendation,
    }


def _safe_float(value: Any, default: float) -> float:
    """Convert a value to float safely, returning `default` if NaN or invalid."""
    if isinstance(value, str):
        value = value.replace(",", "").strip()
    num = pd.to_numeric(value, errors="coerce")
    if pd.isna(num):
        return default
    return float(num)


def get_latest_product_inventory(sales_df: pd.DataFrame, product_id: str) -> int:
    """
    Return the current inventory for `product_id` from its latest date record.
    If the latest date record has a missing inventory value, falls back to the
    most recent valid non-null inventory record for that product (or 0).
    """
    if sales_df is None or sales_df.empty or "current_inventory" not in sales_df.columns:
        return 0

    prod_df = sales_df[sales_df["product_id"].astype(str).str.strip() == str(product_id).strip()].copy()
    if prod_df.empty:
        return 0

    prod_df["_parsed_date"] = pd.to_datetime(prod_df["date"], errors="coerce")
    prod_df = prod_df.sort_values("_parsed_date", kind="mergesort")

    inv_series = (
        prod_df["current_inventory"]
        .astype(str)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    prod_df["_inv_num"] = pd.to_numeric(inv_series, errors="coerce")

    valid_inv = prod_df["_inv_num"].dropna()
    if valid_inv.empty:
        return 0

    latest_val = float(valid_inv.iloc[-1])
    return int(round(max(0.0, latest_val)))


def evaluate_portfolio_risk(
    sales_df: pd.DataFrame,
    reviews_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Evaluate inventory risk across all products in `sales_df`.
    """
    if sales_df is None or sales_df.empty:
        return pd.DataFrame()

    # Sort by parsed date so `.last()` always reflects the latest date record
    sorted_df = sales_df.copy()
    sorted_df["_parsed_date"] = pd.to_datetime(sorted_df["date"], errors="coerce")
    sorted_df = sorted_df.sort_values("_parsed_date", kind="mergesort")

    meta_df = sorted_df.groupby("product_id", as_index=False).last()

    results = []
    for _, row in meta_df.iterrows():
        pid = row["product_id"]
        meta = {
            "product_id": pid,
            "product_name": row.get("product_name", pid),
            "category": row.get("category", "General"),
            "price": _safe_float(row.get("price", 0.0), 0.0),
            "current_inventory": float(get_latest_product_inventory(sorted_df, pid)),
            "lead_time_days": _safe_float(row.get("lead_time_days", 7.0), 7.0),
        }
        forecast_res = forecast_moving_average(sales_df, pid)
        _, sentiment_sum = analyze_reviews(reviews_df, product_id=pid)
        results.append(evaluate_product_risk(meta, forecast_res, sentiment_sum))

    return pd.DataFrame(results)
