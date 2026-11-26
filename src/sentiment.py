"""
Customer sentiment analysis module using VADER for the RetailAI MVP.
"""

from typing import Any, Dict, Optional, Tuple

import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


_ANALYZER = SentimentIntensityAnalyzer()


def classify_compound(compound: float) -> str:
    """Classify a VADER compound score into Positive, Neutral, or Negative."""
    if compound >= 0.05:
        return "Positive"
    if compound <= -0.05:
        return "Negative"
    return "Neutral"


def analyze_reviews(
    reviews_df: Optional[pd.DataFrame],
    product_id: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Score customer reviews using VADER and return per-review scores plus
    an aggregated summary dictionary.
    """
    empty_summary = {
        "total_reviews": 0,
        "positive_count": 0,
        "neutral_count": 0,
        "negative_count": 0,
        "positive_pct": 0.0,
        "neutral_pct": 0.0,
        "negative_pct": 0.0,
        "avg_compound": 0.0,
        "overall_label": "No Reviews",
    }

    if reviews_df is None or reviews_df.empty:
        return pd.DataFrame(columns=["product_id", "review_date", "review_text", "compound", "sentiment"]), empty_summary

    df = reviews_df.copy()
    if product_id is not None and "product_id" in df.columns:
        df = df[df["product_id"] == product_id].copy()

    if "review_text" not in df.columns:
        return pd.DataFrame(columns=["product_id", "review_date", "review_text", "compound", "sentiment"]), empty_summary

    # Drop missing or blank review texts safely
    df["review_text"] = df["review_text"].fillna("").astype(str).str.strip()
    df = df[df["review_text"] != ""].copy()

    if df.empty:
        return pd.DataFrame(columns=["product_id", "review_date", "review_text", "compound", "sentiment"]), empty_summary

    scores = df["review_text"].apply(lambda text: _ANALYZER.polarity_scores(text)["compound"])
    df["compound"] = scores.round(3)
    df["sentiment"] = df["compound"].apply(classify_compound)

    total = len(df)
    pos_count = int((df["sentiment"] == "Positive").sum())
    neu_count = int((df["sentiment"] == "Neutral").sum())
    neg_count = int((df["sentiment"] == "Negative").sum())
    avg_compound = float(df["compound"].mean())

    summary = {
        "total_reviews": total,
        "positive_count": pos_count,
        "neutral_count": neu_count,
        "negative_count": neg_count,
        "positive_pct": round((pos_count / total) * 100, 1),
        "neutral_pct": round((neu_count / total) * 100, 1),
        "negative_pct": round((neg_count / total) * 100, 1),
        "avg_compound": round(avg_compound, 3),
        "overall_label": classify_compound(avg_compound),
    }

    return df, summary


def summarize_all_products(
    reviews_df: Optional[pd.DataFrame],
    product_ids: list[str],
) -> pd.DataFrame:
    """Return a summary DataFrame of VADER sentiment metrics for all product IDs."""
    rows = []
    for pid in product_ids:
        _, summary = analyze_reviews(reviews_df, product_id=pid)
        summary["product_id"] = pid
        rows.append(summary)
    return pd.DataFrame(rows)
