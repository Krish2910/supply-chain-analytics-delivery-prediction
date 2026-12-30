-- =============================================================================
-- Supply Chain Analytics & Late Delivery Prediction
-- Business Analysis SQL Script (SQLite / ANSI SQL Compatible)
-- Table: supply_chain_orders (1 row per Order Item Id; grouped by Order Id for order-level KPIs)
-- =============================================================================

-- 1. Executive KPI Summary (Distinguishing Order Items vs Unique Orders)
-- name: kpi_summary
SELECT
    COUNT(*) AS total_order_items,
    COUNT(DISTINCT "Order Id") AS total_unique_orders,
    ROUND(100.0 * SUM("Late_delivery_risk") / COUNT(*), 2) AS late_delivery_pct,
    ROUND(100.0 * (COUNT(*) - SUM("Late_delivery_risk")) / COUNT(*), 2) AS non_late_pct,
    ROUND(AVG("Days for shipment (scheduled)"), 2) AS avg_scheduled_days,
    ROUND(AVG("Days for shipping (real)"), 2) AS avg_actual_days,
    ROUND(SUM("Sales"), 2) AS total_sales,
    ROUND(SUM("Benefit per order"), 2) AS total_profit,
    ROUND(100.0 * SUM("Benefit per order") / SUM("Sales"), 2) AS profit_margin_pct
FROM supply_chain_orders;

-- 2. Delivery Performance by Shipping Mode
-- name: shipping_mode_performance
SELECT
    "Shipping Mode" AS shipping_mode,
    COUNT(*) AS order_items,
    COUNT(DISTINCT "Order Id") AS unique_orders,
    SUM("Late_delivery_risk") AS late_items,
    ROUND(100.0 * AVG("Late_delivery_risk"), 2) AS late_delivery_pct,
    ROUND(AVG("Days for shipment (scheduled)"), 2) AS avg_scheduled_days,
    ROUND(AVG("Days for shipping (real)"), 2) AS avg_actual_days,
    ROUND(AVG("Days for shipping (real)" - "Days for shipment (scheduled)"), 2) AS avg_delay_gap_days,
    ROUND(SUM("Sales"), 2) AS total_sales,
    ROUND(SUM("Benefit per order"), 2) AS total_profit
FROM supply_chain_orders
GROUP BY "Shipping Mode"
ORDER BY late_delivery_pct DESC;

-- 3. Late Delivery Risk by Market
-- name: market_performance
SELECT
    "Market" AS market,
    COUNT(*) AS order_items,
    COUNT(DISTINCT "Order Id") AS unique_orders,
    ROUND(100.0 * AVG("Late_delivery_risk"), 2) AS late_delivery_pct,
    ROUND(SUM("Sales"), 2) AS total_sales,
    ROUND(SUM("Benefit per order"), 2) AS total_profit
FROM supply_chain_orders
GROUP BY "Market"
ORDER BY late_delivery_pct DESC;

-- 4. Top 10 Highest-Risk Regions (Minimum 500 Order Items)
-- name: top_risk_regions
SELECT
    "Order Region" AS order_region,
    "Market" AS market,
    COUNT(*) AS order_items,
    COUNT(DISTINCT "Order Id") AS unique_orders,
    ROUND(100.0 * AVG("Late_delivery_risk"), 2) AS late_delivery_pct,
    ROUND(AVG("Days for shipping (real)" - "Days for shipment (scheduled)"), 2) AS avg_delay_gap_days,
    ROUND(SUM("Sales"), 2) AS total_sales
FROM supply_chain_orders
GROUP BY "Order Region", "Market"
HAVING COUNT(*) >= 500
ORDER BY late_delivery_pct DESC
LIMIT 10;

-- 5. Delivery Status Distribution
-- name: delivery_status_breakdown
SELECT
    "Delivery Status" AS delivery_status,
    COUNT(*) AS order_items,
    COUNT(DISTINCT "Order Id") AS unique_orders,
    ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM supply_chain_orders), 2) AS share_pct
FROM supply_chain_orders
GROUP BY "Delivery Status"
ORDER BY order_items DESC;

-- 6. Customer Segment Performance
-- name: segment_performance
SELECT
    "Customer Segment" AS customer_segment,
    COUNT(*) AS order_items,
    COUNT(DISTINCT "Order Id") AS unique_orders,
    ROUND(100.0 * AVG("Late_delivery_risk"), 2) AS late_delivery_pct,
    ROUND(SUM("Sales"), 2) AS total_sales,
    ROUND(SUM("Benefit per order"), 2) AS total_profit,
    ROUND(AVG("Order Item Discount Rate") * 100, 2) AS avg_discount_pct
FROM supply_chain_orders
GROUP BY "Customer Segment"
ORDER BY total_sales DESC;

-- 7. Top 10 Revenue Product Categories with Profitability & Risk
-- name: top_categories
SELECT
    "Category Name" AS category_name,
    COUNT(*) AS order_items,
    ROUND(SUM("Sales"), 2) AS total_sales,
    ROUND(SUM("Benefit per order"), 2) AS total_profit,
    ROUND(100.0 * SUM("Benefit per order") / SUM("Sales"), 2) AS profit_margin_pct,
    ROUND(100.0 * AVG("Late_delivery_risk"), 2) AS late_delivery_pct
FROM supply_chain_orders
GROUP BY "Category Name"
ORDER BY total_sales DESC
LIMIT 10;

-- 8. Discount Impact on Profitability
-- name: discount_impact
SELECT
    "discount_band",
    COUNT(*) AS order_items,
    ROUND(SUM("Sales"), 2) AS total_sales,
    ROUND(SUM("Benefit per order"), 2) AS total_profit,
    ROUND(AVG("Benefit per order"), 2) AS avg_profit_per_item,
    ROUND(100.0 * AVG(CASE WHEN "Benefit per order" < 0 THEN 1.0 ELSE 0.0 END), 2) AS loss_making_pct,
    ROUND(100.0 * AVG("Late_delivery_risk"), 2) AS late_delivery_pct
FROM supply_chain_orders
GROUP BY "discount_band"
ORDER BY "discount_band";

-- 9. Payment Type vs Late Delivery Risk
-- name: payment_type_risk
SELECT
    "Type" AS payment_type,
    COUNT(*) AS order_items,
    COUNT(DISTINCT "Order Id") AS unique_orders,
    ROUND(100.0 * AVG("Late_delivery_risk"), 2) AS late_delivery_pct,
    ROUND(SUM("Sales"), 2) AS total_sales
FROM supply_chain_orders
GROUP BY "Type"
ORDER BY late_delivery_pct DESC;

-- 10. Monthly Order & Delay Trend
-- name: monthly_trends
SELECT
    "order_year_month" AS year_month,
    COUNT(*) AS order_items,
    COUNT(DISTINCT "Order Id") AS unique_orders,
    ROUND(100.0 * AVG("Late_delivery_risk"), 2) AS late_delivery_pct,
    ROUND(SUM("Sales"), 2) AS total_sales,
    ROUND(SUM("Benefit per order"), 2) AS total_profit
FROM supply_chain_orders
GROUP BY "order_year_month"
ORDER BY "order_year_month";
