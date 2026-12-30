# Supply Chain Analytics & Late Delivery Prediction

A complete end-to-end **Logistics Control Tower** built on the **DataCo Smart Supply Chain for Big Data Analysis** dataset. This project combines SQL business analytics, a dark-themed interactive Streamlit operations dashboard, and a leakage-free machine learning pipeline that predicts late delivery risk at order placement.

![Operations Overview](screenshots/operations_overview.png)

---

## 1. Project Overview

Late deliveries erode customer satisfaction, drive support costs, and disrupt downstream fulfillment. This project delivers:
- **Executive & Operational Analytics:** Interactive KPI tracking distinguishing order-item line records from unique customer orders.
- **SQL Business Analysis:** 10 reusable SQL queries executed against a local SQLite database.
- **Interactive Dark Control Tower:** 7-page Streamlit dashboard styled with a modern logistics theme (Deep Navy `#101827`, Slate `#1E293B`, Teal `#20C9B0`, Orange `#FF9F43`, Coral `#FF6B6B`, Electric Blue `#5599FF`).
- **Leakage-Free ML Risk Scoring:** Chronologically validated classifiers predicting `Late_delivery_risk` using strictly pre-delivery order-placement features.

## 2. Business Problem

Operations teams need to identify orders at high risk of missing their promised delivery SLA **before dispatch**, rather than reacting after a delivery is already late. Across `180,519` order-item records (`65,752` unique orders), **54.83%** carry a late delivery risk—creating an opportunity for proactive triage and SLA recalibration.

## 3. Dataset Information

- **Source:** [DataCo Smart Supply Chain for Big Data Analysis (Kaggle)](https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis)
- **Raw Dimensions:** `180,519` rows × `53` columns
- **Date Range:** `2015-01-01` to `2018-01-31`
- **Granularity:** One row per order line item (`Order Item Id`), grouped into `65,752` unique orders (`Order Id`)
- **Coverage:** `5` markets, `23` regions, `164` destination countries, `50` product categories

### Download Instructions

Large raw CSV files are excluded from GitHub (`.gitignore`). To reproduce the full pipeline locally:
1. Download `archive.zip` from the Kaggle link above.
2. Extract `DataCoSupplyChainDataset.csv` into `data/raw/`.
3. Run:
   ```bash
   python src/data_cleaning.py
   python src/run_sql_analysis.py
   python src/train_model.py
   ```
*Note:* The Streamlit dashboard ships with compact, anonymized pre-aggregated summaries in `data/processed/agg/` and the trained model bundle in `models/delivery_risk_model.pkl`, so **`streamlit run app.py` works out of the box** without needing the 95 MB raw CSV.

## 4. Technology Stack

- **Data & Analytics:** Python, Pandas, NumPy, SQLite / ANSI SQL
- **Machine Learning:** SciPy, NumPy (portable L2 Logistic Regression, Bagged Gini Random Forest, 2nd-order Newton Gradient Boosted Trees), Joblib
- **Visualization & UI:** Streamlit, Plotly, Matplotlib, Seaborn

## 5. Data Cleaning & Privacy Decisions

Implemented in `src/data_cleaning.py`:
- **Removed PII & irrelevant metadata:** `Customer Email`, `Customer Fname`, `Customer Lname`, `Customer Password`, `Customer Street`, `Product Image`.
- **Removed low-quality / constant columns:** `Product Description` (100% missing), `Order Zipcode` (86.24% missing), `Product Status` (constant `0`).
- **Removed 6 exact duplicate columns** verified programmatically (`Order Profit Per Order`, `Order Item Total`, `Order Item Product Price`, `Order Customer Id`, `Order Item Cardprod Id`, `Product Category Id`).
- **Standardized geographic names:** Translated all 164 Spanish `Order Country` names to English for accurate Plotly choropleth mapping and normalized whitespace in `Order Region`.
- **Handled minor missing values:** Imputed 3 missing `Customer Zipcode` entries as `"Unknown"`. Raw duplicate rows: `0`.

## 6. Exploratory & Business Insights

![Regions, Products & Discounts](screenshots/regions_products_discounts.png)

- **Key Metrics:** `180,519` order items | `65,752` unique orders | `54.83%` late rate | `$36.78M` total sales | `$3.97M` total profit (`10.78%` margin).
- **Shipping Mode SLA Gap:** First Class (`95.3%` late, 1-day SLA) and Second Class (`76.6%` late, 2-day SLA) drive the highest breach rates, whereas Standard Class (`38.1%` late, 4-day SLA) performs dramatically better.
- **Regional Hotspots:** Central Africa (`58.0%`), South Asia (`56.3%`), East Africa (`55.9%`), and Western Europe (`55.9%`) lead late delivery rates.
- **Discount Impact:** Deeper discount bands compress margins and elevate loss-making order frequency.

## 7. Machine Learning Methodology & Leakage Prevention

**Prediction Point:** Order placement (checkout completion).

### Strict Target-Leakage Audit
The following columns were **explicitly excluded** from modeling because they encode or reveal post-delivery outcomes:
- `Days for shipping (real)` — actual transit time (post-delivery)
- `Delivery Status` — directly encodes `Late_delivery_risk` (`Late delivery == 98,977 == target 1`)
- `shipping_date` — reveals actual shipping duration relative to `order_date`
- `delay_days_actual` — derived from real minus scheduled days
- `Order Status`, `Benefit per order`, `Order Item Profit Ratio`, `is_profitable` — post-order lifecycle/financial outcomes
- Entity identifiers (`Order Id`, `Order Item Id`, `Customer Id`, `Product Card Id`)

### Validation Strategy
- **Chronological Time-Based Split** at `2017-07-01` (mirroring real production forecasting):
  - **Train:** `156,150` rows (`52,082` unique orders)
  - **Test:** `24,369` rows (`13,670` unique orders)
  - **Order ID overlap:** `0`
- **5-Fold Stratified CV (Training Set, Logistic Regression):** ROC-AUC = `0.7439 ± 0.0023`.

### Implementation Note
All three model families (L2 Logistic Regression via L-BFGS-B, Bagged Gini Random Forest, and XGBoost-style 2nd-order Newton Gradient Boosted Trees) are implemented in portable NumPy/SciPy (`src/ml_models.py`) so the pipeline runs reliably on restricted Windows environments where compiled C-extension DLLs may be blocked by Application Control policies, as well as on Linux/Streamlit Community Cloud.

## 8. Model Performance (Held-Out Future Test Set, Threshold = 0.50)

![ML Model Evaluation](screenshots/ml_model_evaluation.png)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Selected |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.7102 | 0.8544 | 0.5715 | 0.6849 | 0.7523 | |
| **Random Forest** | **0.7245** | **0.8575** | **0.5997** | **0.7058** | **0.7789** | **BEST** |
| Gradient Boosted Trees (XGBoost-style) | 0.7245 | 0.8575 | 0.5998 | 0.7058 | 0.7783 | |

*Business Note:* Threshold tuning trade-offs (0.35 to 0.65) are built into the dashboard's **Model Evaluation** tab so operations leaders can raise **Recall** when proactive carrier intervention capacity is available.

## 9. Project Structure

```text
supply-chain-analytics/
├── .streamlit/
│   └── config.toml
├── data/
│   ├── raw/                     # Place DataCoSupplyChainDataset.csv here (gitignored)
│   └── processed/
│       ├── agg/                 # Compact anonymized aggregates for dashboard
│       ├── cleaning_report.json
│       └── sql_results.json
├── models/
│   ├── delivery_risk_model.pkl
│   └── model_metrics.json
├── notebooks/
│   └── exploratory_analysis.ipynb
├── screenshots/
│   ├── operations_overview.png
│   ├── regions_products_discounts.png
│   └── ml_model_evaluation.png
├── sql/
│   └── business_analysis.sql
├── src/
│   ├── dashboard_data.py
│   ├── data_cleaning.py
│   ├── evaluation.py
│   ├── feature_engineering.py
│   ├── generate_charts.py
│   ├── ml_models.py
│   ├── prediction.py
│   ├── preprocessing.py
│   ├── run_sql_analysis.py
│   └── train_model.py
├── app.py
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

## 10. Running Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL displayed in your terminal (default `http://localhost:8501`).

## 11. Deployment (Streamlit Community Cloud)

1. Push this repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and connect your GitHub account.
3. Select repository `supply-chain-analytics-delivery-prediction`, branch `main`, and entry file `app.py`.
4. Click **Deploy**. No external secrets or large raw CSV uploads are required.

## 12. Limitations

- Dataset `Latitude`/`Longitude` represent store/purchase origin locations (primarily US & Puerto Rico), not order destination coordinates.
- No carrier ID, weather, traffic, or customs-delay variables exist in the dataset, creating a realistic ceiling on order-placement ROC-AUC (~0.78).
- Historical data ends in January 2018; retrain with current operational logs before production use.

## License

MIT License — see [LICENSE](LICENSE).
