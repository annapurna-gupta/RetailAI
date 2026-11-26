"""
Baseline demand forecasting module for the RetailAI MVP.

Implements a 7-day Moving Average baseline forecast.
Carefully distinguishes between genuinely missing records / NaN values and
recorded zero-sales days so uploaded real-world CSVs are handled honestly.
"""

from typing import Any, Dict

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error


BASELINE_MODEL_LABEL = "7-Day Moving Average (Baseline)"


def prepare_product_series(sales_df: pd.DataFrame, product_id: str) -> Dict[str, Any]:
    """
    Prepare a clean daily time series for a single product without blindly
    converting missing records or NaN values into zero sales.

    Returns a dictionary containing:
        - series_df: DataFrame with columns ['date', 'units_sold', 'is_missing']
          spanning min_date..max_date, where recorded zeros stay 0.0 and
          missing values / unrecorded dates stay NaN.
        - data_quality: counts of total calendar days, valid records,
          recorded zero-sales days, missing values (NaN), and missing dates.
    """
    empty_quality = {
        "total_calendar_days": 0,
        "valid_records": 0,
        "zero_sales_days": 0,
        "missing_value_count": 0,
        "missing_date_count": 0,
    }

    if sales_df is None or sales_df.empty:
        return {
            "series_df": pd.DataFrame(columns=["date", "units_sold", "is_missing"]),
            "data_quality": empty_quality,
        }

    prod_df = sales_df[sales_df["product_id"] == product_id].copy()
    if prod_df.empty:
        return {
            "series_df": pd.DataFrame(columns=["date", "units_sold", "is_missing"]),
            "data_quality": empty_quality,
        }

    prod_df["date"] = pd.to_datetime(prod_df["date"], errors="coerce")
    prod_df = prod_df.dropna(subset=["date"])
    if prod_df.empty:
        return {
            "series_df": pd.DataFrame(columns=["date", "units_sold", "is_missing"]),
            "data_quality": empty_quality,
        }

    # Coerce units_sold to numeric; keep invalid/blank entries as NaN
    prod_df["units_sold"] = pd.to_numeric(prod_df["units_sold"], errors="coerce")
    # Clip negative values to 0 while preserving NaN as NaN
    prod_df["units_sold"] = prod_df["units_sold"].where(
        prod_df["units_sold"].isna(), prod_df["units_sold"].clip(lower=0)
    )

    # Aggregate multiple rows on the same date: sum valid values, keep NaN if all are NaN
    daily_agg = (
        prod_df.groupby("date", as_index=False)["units_sold"]
        .agg(lambda s: np.nan if s.isna().all() else s.sum(min_count=1))
        .sort_values("date")
    )

    missing_value_count = int(daily_agg["units_sold"].isna().sum())

    # Build full calendar index to detect unrecorded dates without filling them with 0
    full_dates = pd.date_range(start=daily_agg["date"].min(), end=daily_agg["date"].max(), freq="D")
    calendar_df = pd.DataFrame({"date": full_dates}).merge(daily_agg, on="date", how="left")
    calendar_df["is_missing"] = calendar_df["units_sold"].isna()

    total_calendar_days = len(calendar_df)
    recorded_dates_count = len(daily_agg)
    missing_date_count = int(total_calendar_days - recorded_dates_count)
    valid_series = calendar_df["units_sold"].dropna()
    valid_records = int(len(valid_series))
    zero_sales_days = int((valid_series == 0).sum())

    return {
        "series_df": calendar_df,
        "data_quality": {
            "total_calendar_days": total_calendar_days,
            "valid_records": valid_records,
            "zero_sales_days": zero_sales_days,
            "missing_value_count": missing_value_count,
            "missing_date_count": missing_date_count,
        },
    }


def forecast_moving_average(
    sales_df: pd.DataFrame,
    product_id: str,
    window: int = 7,
    horizon: int = 7,
) -> Dict[str, Any]:
    """
    Forecast the next `horizon` days using a moving average baseline over the
    most recent `window` valid (non-missing) sales observations.
    """
    prepared = prepare_product_series(sales_df, product_id)
    series_df = prepared["series_df"]
    data_quality = prepared["data_quality"]

    valid_df = series_df.dropna(subset=["units_sold"]).copy()

    if valid_df.empty:
        avg_daily_demand = 0.0
        forecast_df = pd.DataFrame(columns=["date", "forecast_units"])
        return {
            "model_label": BASELINE_MODEL_LABEL,
            "history_df": series_df,
            "forecast_df": forecast_df,
            "avg_daily_demand": avg_daily_demand,
            "recent_30d_avg": 0.0,
            "prior_avg": 0.0,
            "baseline_mae": None,
            "data_quality": data_quality,
        }

    recent_valid = valid_df.tail(window)["units_sold"]
    avg_daily_demand = float(recent_valid.mean())

    # Recent 30 valid days vs. earlier valid days for trend detection
    recent_30d_avg = float(valid_df.tail(30)["units_sold"].mean())
    if len(valid_df) > 30:
        prior_avg = float(valid_df.iloc[:-30]["units_sold"].mean())
    else:
        prior_avg = recent_30d_avg

    # Honest in-sample rolling baseline check on the last `window` valid days
    baseline_mae = None
    if len(valid_df) >= window * 2:
        rolling_pred = valid_df["units_sold"].shift(1).rolling(window=window, min_periods=1).mean()
        eval_slice = valid_df.tail(window)
        pred_slice = rolling_pred.loc[eval_slice.index].dropna()
        if not pred_slice.empty:
            baseline_mae = float(
                mean_absolute_error(eval_slice.loc[pred_slice.index, "units_sold"], pred_slice)
            )

    last_date = series_df["date"].max()
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=horizon, freq="D")
    forecast_df = pd.DataFrame(
        {
            "date": future_dates,
            "forecast_units": [round(avg_daily_demand, 2)] * horizon,
        }
    )

    return {
        "model_label": BASELINE_MODEL_LABEL,
        "history_df": series_df,
        "forecast_df": forecast_df,
        "avg_daily_demand": round(avg_daily_demand, 2),
        "recent_30d_avg": round(recent_30d_avg, 2),
        "prior_avg": round(prior_avg, 2),
        "baseline_mae": round(baseline_mae, 2) if baseline_mae is not None else None,
        "data_quality": data_quality,
    }
