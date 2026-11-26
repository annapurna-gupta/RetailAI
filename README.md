# RetailAI — Demand Forecasting & Inventory Risk Prediction (MVP)

An MVP final-year project that combines historical sales data with VADER customer sentiment analysis to forecast short-term demand and flag inventory risks.

## Features
- **Synthetic Retail Dataset**: 12 products, 90 days of sales history, inventory levels, prices, supplier lead times, and customer reviews covering Healthy, Understock, Overstock, and Potential Obsolescence scenarios.
- **CSV Upload**: Upload custom sales (and optional review) CSVs, with safe handling of missing values vs. recorded zero-sales days.
- **Baseline Demand Forecast**: 7-day Moving Average baseline forecast with clear visual separation between actual historical sales and forecasted demand.
- **Customer Sentiment Analysis**: VADER sentiment scoring (Positive, Neutral, Negative) aggregated per product.
- **Transparent Inventory Risk Rules**: Stock coverage, reorder points, primary risk classification, preserved secondary risk indicators, and human-readable explanations and recommendations.

## Project Structure
```text
RetailAI/
├── requirements.txt
├── README.md
├── app.py
└── src/
    ├── __init__.py
    ├── data_generator.py
    ├── forecasting.py
    ├── sentiment.py
    └── inventory_risk.py
```

## Setup & Run Locally

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run the Streamlit dashboard:
```bash
streamlit run app.py
```
