"""Data cleaning and preparation pipeline for the DataCo Supply Chain dataset.

Key responsibilities:
1. Load the raw DataCoSupplyChainDataset.csv (latin-1 encoded).
2. Remove sensitive PII columns (email, names, password, street address, product image URL).
3. Remove constant or overwhelmingly missing columns (Product Description, Product Status, Order Zipcode).
4. Remove duplicate identifier copies (keep clear canonical keys).
5. Standardize country names from Spanish to English for accurate choropleth mapping.
6. Parse order/shipping timestamps and derive calendar & historical delay columns.
7. Separate historical-only outcome fields from pre-delivery predictive features.
8. Save cleaned dataset, JSON cleaning report, and anonymized pre-aggregated summaries
   (suitable for fast dashboard loading and lightweight Streamlit Cloud deployment).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "DataCoSupplyChainDataset.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
AGG_DIR = PROCESSED_DIR / "agg"
CLEAN_DATA_PATH = PROCESSED_DIR / "supply_chain_clean.csv"
REPORT_PATH = PROCESSED_DIR / "cleaning_report.json"

# Columns containing PII or non-analytical metadata
PII_AND_IRRELEVANT_COLS = [
    "Customer Email",
    "Customer Fname",
    "Customer Lname",
    "Customer Password",
    "Customer Street",
    "Product Image",
]

# Columns with 100% / >85% missing values or constant values
DROP_QUALITY_COLS = [
    "Product Description",  # 100% missing (180,519 / 180,519)
    "Order Zipcode",        # 86.24% missing (155,679 / 180,519)
    "Product Status",       # Constant (0 for all rows)
]

# Exact duplicate columns in the raw dataset (verified in EDA)
REDUNDANT_COLS = [
    "Order Profit Per Order",   # Identical to Benefit per order
    "Order Item Total",         # Identical to Sales per customer
    "Order Item Product Price", # Identical to Product Price
    "Order Customer Id",        # Identical to Customer Id
    "Order Item Cardprod Id",   # Identical to Product Card Id
    "Product Category Id",      # Identical to Category Id
]

# Spanish -> English mapping for all 164 Order Country values in DataCo
COUNTRY_ES_TO_EN: Dict[str, str] = {
    "Afganistán": "Afghanistan",
    "Albania": "Albania",
    "Alemania": "Germany",
    "Angola": "Angola",
    "Arabia Saudí": "Saudi Arabia",
    "Argelia": "Algeria",
    "Argentina": "Argentina",
    "Armenia": "Armenia",
    "Australia": "Australia",
    "Austria": "Austria",
    "Azerbaiyán": "Azerbaijan",
    "Bangladés": "Bangladesh",
    "Barbados": "Barbados",
    "Baréin": "Bahrain",
    "Belice": "Belize",
    "Benín": "Benin",
    "Bielorrusia": "Belarus",
    "Bolivia": "Bolivia",
    "Bosnia y Herzegovina": "Bosnia and Herzegovina",
    "Botsuana": "Botswana",
    "Brasil": "Brazil",
    "Bulgaria": "Bulgaria",
    "Burkina Faso": "Burkina Faso",
    "Burundi": "Burundi",
    "Bután": "Bhutan",
    "Bélgica": "Belgium",
    "Camboya": "Cambodia",
    "Camerún": "Cameroon",
    "Canada": "Canada",
    "Chad": "Chad",
    "Chile": "Chile",
    "China": "China",
    "Chipre": "Cyprus",
    "Colombia": "Colombia",
    "Corea del Sur": "South Korea",
    "Costa Rica": "Costa Rica",
    "Costa de Marfil": "Ivory Coast",
    "Croacia": "Croatia",
    "Cuba": "Cuba",
    "Dinamarca": "Denmark",
    "Ecuador": "Ecuador",
    "Egipto": "Egypt",
    "El Salvador": "El Salvador",
    "Emiratos Árabes Unidos": "United Arab Emirates",
    "Eritrea": "Eritrea",
    "Eslovaquia": "Slovakia",
    "Eslovenia": "Slovenia",
    "España": "Spain",
    "Estados Unidos": "United States",
    "Estonia": "Estonia",
    "Etiopía": "Ethiopia",
    "Filipinas": "Philippines",
    "Finlandia": "Finland",
    "Francia": "France",
    "Gabón": "Gabon",
    "Georgia": "Georgia",
    "Ghana": "Ghana",
    "Grecia": "Greece",
    "Guadalupe": "Guadeloupe",
    "Guatemala": "Guatemala",
    "Guayana Francesa": "French Guiana",
    "Guinea": "Guinea",
    "Guinea Ecuatorial": "Equatorial Guinea",
    "Guinea-Bissau": "Guinea-Bissau",
    "Guyana": "Guyana",
    "Haití": "Haiti",
    "Honduras": "Honduras",
    "Hong Kong": "Hong Kong",
    "Hungría": "Hungary",
    "India": "India",
    "Indonesia": "Indonesia",
    "Irak": "Iraq",
    "Irlanda": "Ireland",
    "Irán": "Iran",
    "Israel": "Israel",
    "Italia": "Italy",
    "Jamaica": "Jamaica",
    "Japón": "Japan",
    "Jordania": "Jordan",
    "Kazajistán": "Kazakhstan",
    "Kenia": "Kenya",
    "Kirguistán": "Kyrgyzstan",
    "Kuwait": "Kuwait",
    "Laos": "Laos",
    "Lesoto": "Lesotho",
    "Liberia": "Liberia",
    "Libia": "Libya",
    "Lituania": "Lithuania",
    "Luxemburgo": "Luxembourg",
    "Líbano": "Lebanon",
    "Macedonia": "North Macedonia",
    "Madagascar": "Madagascar",
    "Malasia": "Malaysia",
    "Mali": "Mali",
    "Marruecos": "Morocco",
    "Martinica": "Martinique",
    "Mauritania": "Mauritania",
    "Moldavia": "Moldova",
    "Mongolia": "Mongolia",
    "Montenegro": "Montenegro",
    "Mozambique": "Mozambique",
    "Myanmar (Birmania)": "Myanmar",
    "México": "Mexico",
    "Namibia": "Namibia",
    "Nepal": "Nepal",
    "Nicaragua": "Nicaragua",
    "Nigeria": "Nigeria",
    "Noruega": "Norway",
    "Nueva Zelanda": "New Zealand",
    "Níger": "Niger",
    "Omán": "Oman",
    "Pakistán": "Pakistan",
    "Panamá": "Panama",
    "Papúa Nueva Guinea": "Papua New Guinea",
    "Paraguay": "Paraguay",
    "Países Bajos": "Netherlands",
    "Perú": "Peru",
    "Polonia": "Poland",
    "Portugal": "Portugal",
    "Qatar": "Qatar",
    "Reino Unido": "United Kingdom",
    "República Centroafricana": "Central African Republic",
    "República Checa": "Czech Republic",
    "República Democrática del Congo": "Democratic Republic of the Congo",
    "República Dominicana": "Dominican Republic",
    "República de Gambia": "Gambia",
    "República del Congo": "Republic of the Congo",
    "Ruanda": "Rwanda",
    "Rumania": "Romania",
    "Rusia": "Russia",
    "Senegal": "Senegal",
    "Serbia": "Serbia",
    "Sierra Leona": "Sierra Leone",
    "Singapur": "Singapore",
    "Siria": "Syria",
    "Somalia": "Somalia",
    "Sri Lanka": "Sri Lanka",
    "Suazilandia": "Eswatini",
    "SudAfrica": "South Africa",
    "Sudán": "Sudan",
    "Sudán del Sur": "South Sudan",
    "Suecia": "Sweden",
    "Suiza": "Switzerland",
    "Surinam": "Suriname",
    "Sáhara Occidental": "Western Sahara",
    "Tailandia": "Thailand",
    "Taiwán": "Taiwan",
    "Tanzania": "Tanzania",
    "Tayikistán": "Tajikistan",
    "Togo": "Togo",
    "Trinidad y Tobago": "Trinidad and Tobago",
    "Turkmenistán": "Turkmenistan",
    "Turquía": "Turkey",
    "Túnez": "Tunisia",
    "Ucrania": "Ukraine",
    "Uganda": "Uganda",
    "Uruguay": "Uruguay",
    "Uzbekistán": "Uzbekistan",
    "Venezuela": "Venezuela",
    "Vietnam": "Vietnam",
    "Yemen": "Yemen",
    "Yibuti": "Djibouti",
    "Zambia": "Zambia",
    "Zimbabue": "Zimbabwe",
}

CUSTOMER_COUNTRY_MAP = {
    "EE. UU.": "United States",
    "Puerto Rico": "Puerto Rico",
}


def clean_dataset(
    raw_path: Path = RAW_DATA_PATH,
    output_path: Path = CLEAN_DATA_PATH,
    save_aggregates: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Load, audit, clean, and save the DataCo supply chain dataset."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    AGG_DIR.mkdir(parents=True, exist_ok=True)

    df_raw = pd.read_csv(raw_path, encoding="latin1", low_memory=False)
    raw_rows, raw_cols = df_raw.shape
    raw_missing = df_raw.isnull().sum()
    raw_missing_dict = {k: int(v) for k, v in raw_missing[raw_missing > 0].items()}
    duplicate_rows = int(df_raw.duplicated().sum())

    # Verify redundant columns are exact duplicates before dropping
    dropped_redundant = []
    pairs = [
        ("Order Profit Per Order", "Benefit per order"),
        ("Order Item Total", "Sales per customer"),
        ("Order Item Product Price", "Product Price"),
        ("Order Customer Id", "Customer Id"),
        ("Order Item Cardprod Id", "Product Card Id"),
        ("Product Category Id", "Category Id"),
    ]
    for dup_col, keep_col in pairs:
        if dup_col in df_raw.columns and keep_col in df_raw.columns:
            if np.issubdtype(df_raw[dup_col].dtype, np.number):
                same = np.allclose(df_raw[dup_col].fillna(0), df_raw[keep_col].fillna(0), atol=1e-6)
            else:
                same = (df_raw[dup_col].fillna("") == df_raw[keep_col].fillna("")).all()
            if same:
                dropped_redundant.append(dup_col)

    cols_to_drop = [c for c in (PII_AND_IRRELEVANT_COLS + DROP_QUALITY_COLS + dropped_redundant) if c in df_raw.columns]
    df = df_raw.drop(columns=cols_to_drop).copy()

    # Clean whitespace in string columns
    str_cols = df.select_dtypes(include="object").columns
    for c in str_cols:
        df[c] = df[c].astype(str).str.strip().replace({"nan": np.nan, "None": np.nan})

    # Normalize extra internal spaces in Order Region (e.g. "South of  USA")
    df["Order Region"] = df["Order Region"].str.replace(r"\s+", " ", regex=True)

    # Standardize country names to English
    df["Order Country EN"] = df["Order Country"].map(COUNTRY_ES_TO_EN).fillna(df["Order Country"])
    df["Customer Country"] = df["Customer Country"].map(CUSTOMER_COUNTRY_MAP).fillna(df["Customer Country"])

    # Fill minimal missing Customer Zipcode values
    if "Customer Zipcode" in df.columns:
        df["Customer Zipcode"] = df["Customer Zipcode"].fillna("Unknown").astype(str)

    # Parse timestamps
    df["order_date"] = pd.to_datetime(df["order date (DateOrders)"], errors="coerce")
    df["shipping_date"] = pd.to_datetime(df["shipping date (DateOrders)"], errors="coerce")

    # Calendar features from order_date (safe at order placement!)
    df["order_year"] = df["order_date"].dt.year
    df["order_month"] = df["order_date"].dt.month
    df["order_year_month"] = df["order_date"].dt.to_period("M").astype(str)
    df["order_quarter"] = df["order_date"].dt.quarter
    df["order_day_of_week"] = df["order_date"].dt.dayofweek  # 0=Mon, 6=Sun
    df["order_day_name"] = df["order_date"].dt.day_name()
    df["order_hour"] = df["order_date"].dt.hour
    df["is_weekend_order"] = (df["order_day_of_week"] >= 5).astype(int)

    # Historical-only outcome metrics (NEVER use in ML feature matrix!)
    df["delay_days_actual"] = df["Days for shipping (real)"] - df["Days for shipment (scheduled)"]

    # Order-level item count (available at order placement when basket is submitted)
    order_item_counts = df.groupby("Order Id")["Order Item Id"].transform("count")
    df["items_in_order"] = order_item_counts

    # Discount bucket for business analysis
    df["discount_band"] = pd.cut(
        df["Order Item Discount Rate"],
        bins=[-0.001, 0.0, 0.05, 0.10, 0.15, 0.20, 1.0],
        labels=["0%", "1-5%", "6-10%", "11-15%", "16-20%", "21-25%"],
    ).astype(str)

    # Clean numeric profit flag
    df["is_profitable"] = (df["Benefit per order"] > 0).astype(int)

    # Drop raw string date columns after parsing (keep parsed ISO dates)
    df = df.drop(columns=["order date (DateOrders)", "shipping date (DateOrders)"])

    # Sort chronologically for readability and downstream time-based splitting
    df = df.sort_values(["order_date", "Order Id", "Order Item Id"]).reset_index(drop=True)

    # Save cleaned dataset (local only, gitignored)
    df.to_csv(output_path, index=False)

    # Outlier inspection (IQR on key financials)
    outlier_summary = {}
    for col in ["Benefit per order", "Sales", "Order Item Discount", "Product Price"]:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((df[col] < lower) | (df[col] > upper)).sum())
        outlier_summary[col] = {
            "min": round(float(df[col].min()), 2),
            "q1": round(float(q1), 2),
            "median": round(float(df[col].median()), 2),
            "q3": round(float(q3), 2),
            "max": round(float(df[col].max()), 2),
            "iqr_outlier_count": n_out,
            "iqr_outlier_pct": round(100.0 * n_out / len(df), 2),
        }

    report = {
        "raw_rows": raw_rows,
        "raw_columns": raw_cols,
        "clean_rows": int(len(df)),
        "clean_columns": int(df.shape[1]),
        "unique_orders": int(df["Order Id"].nunique()),
        "unique_order_items": int(df["Order Item Id"].nunique()),
        "duplicate_rows_raw": duplicate_rows,
        "raw_missing_values": raw_missing_dict,
        "dropped_pii_columns": [c for c in PII_AND_IRRELEVANT_COLS if c in cols_to_drop],
        "dropped_quality_columns": [c for c in DROP_QUALITY_COLS if c in cols_to_drop],
        "dropped_redundant_columns": dropped_redundant,
        "date_min": str(df["order_date"].min()),
        "date_max": str(df["order_date"].max()),
        "late_delivery_rate": round(float(df["Late_delivery_risk"].mean()), 4),
        "total_sales": round(float(df["Sales"].sum()), 2),
        "total_profit": round(float(df["Benefit per order"].sum()), 2),
        "avg_scheduled_days": round(float(df["Days for shipment (scheduled)"].mean()), 2),
        "avg_actual_days": round(float(df["Days for shipping (real)"].mean()), 2),
        "country_count": int(df["Order Country EN"].nunique()),
        "region_count": int(df["Order Region"].nunique()),
        "category_count": int(df["Category Name"].nunique()),
        "outlier_summary": outlier_summary,
        "notes": [
            "Row granularity is one row per order line item (Order Item Id), NOT one row per order (Order Id).",
            "Multiple order items belong to the same Order Id (180,519 items across 65,752 unique orders).",
            "Negative Benefit per order values represent genuine loss-making orders (e.g., high discounts / refunds) and are retained for business analysis.",
            "All Order Country names were translated from Spanish to English for accurate choropleth mapping.",
            "Latitude/Longitude in DataCo correspond to the store/customer origin locations, not destination cities.",
        ],
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    if save_aggregates:
        build_aggregates(df)

    return df, report


def build_aggregates(df: pd.DataFrame) -> None:
    """Create compact, anonymized CSVs so the Streamlit dashboard loads fast anywhere."""
    # 1. Main multidimensional fact cube (monthly x market x region x mode x segment x category)
    cube = (
        df.groupby(
            ["order_year_month", "Market", "Order Region", "Shipping Mode", "Customer Segment", "Category Name"],
            observed=True,
        )
        .agg(
            order_items=("Order Item Id", "count"),
            unique_orders=("Order Id", "nunique"),
            late_count=("Late_delivery_risk", "sum"),
            sum_scheduled_days=("Days for shipment (scheduled)", "sum"),
            sum_actual_days=("Days for shipping (real)", "sum"),
            total_sales=("Sales", "sum"),
            total_profit=("Benefit per order", "sum"),
            total_quantity=("Order Item Quantity", "sum"),
            total_discount=("Order Item Discount", "sum"),
            sum_discount_rate=("Order Item Discount Rate", "sum"),
            loss_orders=("Benefit per order", lambda s: int((s < 0).sum())),
        )
        .reset_index()
    )
    cube.to_csv(AGG_DIR / "cube_monthly.csv", index=False)

    # 2. Delivery status breakdown by filter dimensions (excluding Category to stay compact)
    status_cube = (
        df.groupby(
            ["order_year_month", "Market", "Order Region", "Shipping Mode", "Customer Segment", "Delivery Status"],
            observed=True,
        )
        .agg(order_items=("Order Item Id", "count"))
        .reset_index()
    )
    status_cube.to_csv(AGG_DIR / "cube_status.csv", index=False)

    # 3. Country-level geographic aggregation
    country_agg = (
        df.groupby(["Order Country EN", "Market", "Order Region"], observed=True)
        .agg(
            order_items=("Order Item Id", "count"),
            unique_orders=("Order Id", "nunique"),
            late_count=("Late_delivery_risk", "sum"),
            total_sales=("Sales", "sum"),
            total_profit=("Benefit per order", "sum"),
            avg_scheduled_days=("Days for shipment (scheduled)", "mean"),
            avg_actual_days=("Days for shipping (real)", "mean"),
        )
        .reset_index()
    )
    country_agg["late_rate"] = country_agg["late_count"] / country_agg["order_items"]
    country_agg.to_csv(AGG_DIR / "geo_countries.csv", index=False)

    # 4. Store origin points (aggregated rounded lat/lon — no street address or PII)
    store_pts = (
        df.assign(lat_r=df["Latitude"].round(2), lon_r=df["Longitude"].round(2))
        .groupby(["lat_r", "lon_r", "Customer Country", "Customer State", "Customer City"], observed=True)
        .agg(
            order_items=("Order Item Id", "count"),
            unique_orders=("Order Id", "nunique"),
            late_count=("Late_delivery_risk", "sum"),
            total_sales=("Sales", "sum"),
        )
        .reset_index()
    )
    store_pts["late_rate"] = store_pts["late_count"] / store_pts["order_items"]
    # Keep top 500 busiest store coordinate clusters for crisp, fast map rendering
    store_pts = store_pts.sort_values("order_items", ascending=False).head(500)
    store_pts.to_csv(AGG_DIR / "geo_store_origins.csv", index=False)

    # 5. Category & product summary
    cat_agg = (
        df.groupby(["Category Name", "Department Name"], observed=True)
        .agg(
            order_items=("Order Item Id", "count"),
            unique_orders=("Order Id", "nunique"),
            late_count=("Late_delivery_risk", "sum"),
            total_sales=("Sales", "sum"),
            total_profit=("Benefit per order", "sum"),
            total_quantity=("Order Item Quantity", "sum"),
            avg_price=("Product Price", "mean"),
            avg_discount_rate=("Order Item Discount Rate", "mean"),
            avg_profit_ratio=("Order Item Profit Ratio", "mean"),
            avg_scheduled_days=("Days for shipment (scheduled)", "mean"),
            avg_actual_days=("Days for shipping (real)", "mean"),
        )
        .reset_index()
    )
    cat_agg["late_rate"] = cat_agg["late_count"] / cat_agg["order_items"]
    cat_agg["profit_margin_pct"] = np.where(
        cat_agg["total_sales"] > 0, 100.0 * cat_agg["total_profit"] / cat_agg["total_sales"], 0.0
    )
    cat_agg.to_csv(AGG_DIR / "product_categories.csv", index=False)

    # 6. Discount impact summary
    disc_agg = (
        df.groupby("discount_band", observed=True)
        .agg(
            order_items=("Order Item Id", "count"),
            unique_orders=("Order Id", "nunique"),
            total_sales=("Sales", "sum"),
            total_profit=("Benefit per order", "sum"),
            avg_profit=("Benefit per order", "mean"),
            avg_profit_ratio=("Order Item Profit Ratio", "mean"),
            late_rate=("Late_delivery_risk", "mean"),
            loss_rate=("is_profitable", lambda s: 1.0 - s.mean()),
        )
        .reset_index()
    )
    disc_agg.to_csv(AGG_DIR / "discount_impact.csv", index=False)

    # 7. Order quantity distribution
    qty_agg = (
        df.groupby("Order Item Quantity", observed=True)
        .agg(
            order_items=("Order Item Id", "count"),
            late_count=("Late_delivery_risk", "sum"),
            total_sales=("Sales", "sum"),
            total_profit=("Benefit per order", "sum"),
        )
        .reset_index()
    )
    qty_agg["late_rate"] = qty_agg["late_count"] / qty_agg["order_items"]
    qty_agg.to_csv(AGG_DIR / "quantity_distribution.csv", index=False)

    # 8. Shipping duration distributions (scheduled vs actual)
    dur_agg = (
        df.groupby(["Shipping Mode", "Days for shipment (scheduled)", "Days for shipping (real)"], observed=True)
        .agg(
            order_items=("Order Item Id", "count"),
            late_count=("Late_delivery_risk", "sum"),
        )
        .reset_index()
    )
    dur_agg.to_csv(AGG_DIR / "shipping_durations.csv", index=False)

    # 9. Category x Region late-risk heatmap
    cat_reg = (
        df.groupby(["Category Name", "Order Region"], observed=True)
        .agg(
            order_items=("Order Item Id", "count"),
            late_count=("Late_delivery_risk", "sum"),
            total_sales=("Sales", "sum"),
            total_profit=("Benefit per order", "sum"),
        )
        .reset_index()
    )
    cat_reg["late_rate"] = cat_reg["late_count"] / cat_reg["order_items"]
    cat_reg.to_csv(AGG_DIR / "category_region_risk.csv", index=False)


if __name__ == "__main__":
    clean_df, report = clean_dataset()
    print(f"Cleaned dataset saved: {CLEAN_DATA_PATH} ({clean_df.shape[0]:,} rows x {clean_df.shape[1]} cols)")
    print(f"Unique orders: {report['unique_orders']:,} | Late rate: {report['late_delivery_rate']*100:.2f}%")
    print(f"Cleaning report saved: {REPORT_PATH}")
    print(f"Aggregates saved in: {AGG_DIR}")
