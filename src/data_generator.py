"""
Sample retail dataset generator for the RetailAI MVP.

Generates 12 products across 90 days of sales history, inventory levels,
supplier lead times, prices, and customer reviews. Intentionally includes
products representing all four risk categories:
- Healthy
- Understock Risk (fast-moving, low inventory)
- Overstock Risk (slow-moving, high inventory)
- Potential Obsolescence (declining sales, negative reviews, high inventory)
"""

from datetime import datetime, timedelta
from typing import Tuple

import numpy as np
import pandas as pd


PRODUCT_CATALOG = [
    # Healthy products
    {
        "product_id": "P001",
        "product_name": "Wireless Ergonomic Mouse",
        "category": "Electronics",
        "price": 34.99,
        "current_inventory": 150,
        "lead_time_days": 5,
        "archetype": "healthy",
        "base_demand": 6.0,
    },
    {
        "product_id": "P002",
        "product_name": "Stainless Steel Water Bottle",
        "category": "Home & Kitchen",
        "price": 22.50,
        "current_inventory": 210,
        "lead_time_days": 6,
        "archetype": "healthy",
        "base_demand": 8.0,
    },
    {
        "product_id": "P003",
        "product_name": "Cotton Crewneck T-Shirt",
        "category": "Apparel",
        "price": 19.99,
        "current_inventory": 260,
        "lead_time_days": 7,
        "archetype": "healthy",
        "base_demand": 9.5,
    },
    {
        "product_id": "P004",
        "product_name": "Desk LED Task Lamp",
        "category": "Home & Kitchen",
        "price": 45.00,
        "current_inventory": 115,
        "lead_time_days": 5,
        "archetype": "healthy",
        "base_demand": 4.2,
    },
    # Understocked fast-moving products
    {
        "product_id": "P005",
        "product_name": "USB-C Fast Charger 65W",
        "category": "Electronics",
        "price": 29.99,
        "current_inventory": 32,
        "lead_time_days": 7,
        "archetype": "understock",
        "base_demand": 11.5,
    },
    {
        "product_id": "P006",
        "product_name": "Noise-Canceling Earbuds",
        "category": "Electronics",
        "price": 79.99,
        "current_inventory": 24,
        "lead_time_days": 10,
        "archetype": "understock",
        "base_demand": 8.5,
    },
    {
        "product_id": "P007",
        "product_name": "Running Ankle Socks (3-Pack)",
        "category": "Apparel",
        "price": 14.99,
        "current_inventory": 40,
        "lead_time_days": 6,
        "archetype": "understock",
        "base_demand": 10.0,
    },
    # Overstocked slow-moving products
    {
        "product_id": "P008",
        "product_name": "Ceramic Decorative Vase",
        "category": "Home & Kitchen",
        "price": 39.00,
        "current_inventory": 320,
        "lead_time_days": 5,
        "archetype": "overstock",
        "base_demand": 1.3,
    },
    {
        "product_id": "P009",
        "product_name": "Leather Laptop Sleeve 15-inch",
        "category": "Accessories",
        "price": 49.50,
        "current_inventory": 290,
        "lead_time_days": 7,
        "archetype": "overstock",
        "base_demand": 1.6,
    },
    {
        "product_id": "P010",
        "product_name": "Mechanical Keyboard Wrist Rest",
        "category": "Accessories",
        "price": 24.00,
        "current_inventory": 240,
        "lead_time_days": 4,
        "archetype": "overstock",
        "base_demand": 1.1,
    },
    # Potentially obsolete products (declining sales + negative reviews + high inventory)
    {
        "product_id": "P011",
        "product_name": "Micro-USB Braided Cable 1m",
        "category": "Electronics",
        "price": 9.99,
        "current_inventory": 410,
        "lead_time_days": 5,
        "archetype": "obsolete",
        "base_demand": 4.5,
    },
    {
        "product_id": "P012",
        "product_name": "Gen-1 Fitness Tracker Band",
        "category": "Electronics",
        "price": 59.00,
        "current_inventory": 185,
        "lead_time_days": 8,
        "archetype": "obsolete",
        "base_demand": 3.8,
    },
]

REVIEW_TEMPLATES = {
    "positive": [
        "Works great right out of the box and feels very reliable.",
        "Excellent quality for the price. Would definitely buy again!",
        "Fast delivery and solid build quality. Very happy with it.",
        "Super comfortable and does exactly what I needed.",
        "Great value! Exceeded my expectations.",
    ],
    "neutral": [
        "It is okay, does the job as described.",
        "Average quality. Nothing special, nothing terrible.",
        "Works fine so far, packaging was standard.",
        "Decent product for everyday use.",
    ],
    "negative": [
        "Stopped working after two weeks. Very disappointed.",
        "Feels cheap and outdated compared to newer models.",
        "Poor battery life and frustrating to use. Do not recommend.",
        "Quality is terrible and it broke almost immediately.",
        "Overpriced and unreliable. Regret this purchase.",
    ],
}


def generate_sample_data(
    days: int = 90,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generate synthetic retail sales/inventory history and customer reviews.

    Returns:
        sales_df: DataFrame with columns
            [date, product_id, product_name, category, units_sold, price,
             current_inventory, lead_time_days]
        reviews_df: DataFrame with columns
            [product_id, product_name, review_date, review_text]
    """
    rng = np.random.default_rng(seed)
    end_date = datetime(2026, 11, 25)
    start_date = end_date - timedelta(days=days - 1)
    dates = [start_date + timedelta(days=i) for i in range(days)]

    sales_rows = []
    review_rows = []

    for prod in PRODUCT_CATALOG:
        archetype = prod["archetype"]
        base = prod["base_demand"]

        for day_idx, current_date in enumerate(dates):
            # Weekend boost for healthy/understock items
            is_weekend = current_date.weekday() >= 5
            weekend_factor = 1.18 if (is_weekend and archetype in ("healthy", "understock")) else 1.0

            if archetype == "healthy":
                mean_units = base * weekend_factor
                units = int(rng.poisson(lam=max(0.2, mean_units)))
            elif archetype == "understock":
                # Slight upward trend in demand
                growth = 1.0 + 0.35 * (day_idx / max(1, days - 1))
                mean_units = base * growth * weekend_factor
                units = int(rng.poisson(lam=max(0.5, mean_units)))
            elif archetype == "overstock":
                # Slow-moving with occasional zero-sales days
                units = int(rng.poisson(lam=max(0.1, base)))
                if rng.random() < 0.25:
                    units = 0
            else:  # obsolete
                # Declines sharply in the second half of the 90-day window
                progress = day_idx / max(1, days - 1)
                if progress < 0.45:
                    mean_units = base
                elif progress < 0.70:
                    mean_units = base * 0.35
                else:
                    mean_units = 0.25
                units = int(rng.poisson(lam=max(0.05, mean_units)))

            sales_rows.append(
                {
                    "date": current_date.strftime("%Y-%m-%d"),
                    "product_id": prod["product_id"],
                    "product_name": prod["product_name"],
                    "category": prod["category"],
                    "units_sold": max(0, units),
                    "price": prod["price"],
                    "current_inventory": prod["current_inventory"],
                    "lead_time_days": prod["lead_time_days"],
                }
            )

        # Generate 12 customer reviews per product aligned with its archetype
        if archetype in ("healthy", "understock"):
            sent_probs = [0.70, 0.20, 0.10]  # pos, neu, neg
        elif archetype == "overstock":
            sent_probs = [0.35, 0.40, 0.25]
        else:  # obsolete
            sent_probs = [0.10, 0.15, 0.75]

        num_reviews = 12
        for _ in range(num_reviews):
            sentiment_bucket = rng.choice(["positive", "neutral", "negative"], p=sent_probs)
            review_text = str(rng.choice(REVIEW_TEMPLATES[sentiment_bucket]))
            offset_days = int(rng.integers(0, days))
            review_date = (start_date + timedelta(days=offset_days)).strftime("%Y-%m-%d")
            review_rows.append(
                {
                    "product_id": prod["product_id"],
                    "product_name": prod["product_name"],
                    "review_date": review_date,
                    "review_text": review_text,
                }
            )

    sales_df = pd.DataFrame(sales_rows)
    reviews_df = pd.DataFrame(review_rows)
    return sales_df, reviews_df
