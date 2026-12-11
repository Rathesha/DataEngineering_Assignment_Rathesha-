"""
data_pipeline.py
----------------
End-to-end e-commerce data processing and reporting workflow using Python,
Pandas, SQLite, and Matplotlib (no PySpark).

Implements Steps 1-7 of the Data Engineering Practical Assignment:
    Step 1: Data loading & initial inspection
    Step 2: Data cleaning (missing values, duplicates, types, invalid values)
    Step 3: Data transformation (date parsing, order_value, year, month)
    Step 4: Data integration (Pandas merge across 4 tables)
    Step 5: Data analysis & 7 required business reports
    Step 6: SQLite storage & 7 SQL analytical queries
    Step 7: Exporting cleaned/combined CSVs, reports, and charts

Usage:
    python src/data_pipeline.py
"""

from pathlib import Path
import sqlite3
import matplotlib.pyplot as plt
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"
REPORTS_DIR = OUTPUT_DIR / "reports"
CHARTS_DIR = REPORTS_DIR / "charts"
DB_PATH = OUTPUT_DIR / "ecommerce.db"


def step1_load_data(data_dir: Path) -> dict[str, pd.DataFrame]:
    """Step 1: Load all four CSV files and display schema/shape summaries."""
    print("=" * 72)
    print("STEP 1: DATA LOADING & INITIAL INSPECTION")
    print("=" * 72)

    files = {
        "customers": data_dir / "customers.csv",
        "products": data_dir / "products.csv",
        "orders": data_dir / "orders.csv",
        "payments": data_dir / "payments.csv",
    }
    datasets: dict[str, pd.DataFrame] = {}

    for name, path in files.items():
        df = pd.read_csv(path)
        datasets[name] = df
        print(f"\n--- {name}.csv ({path.name}) ---")
        print(f"Records: {len(df)} rows x {df.shape[1]} columns")
        print(f"Columns: {list(df.columns)}")
        print("Data types:")
        for col, dtype in df.dtypes.items():
            print(f"  - {col}: {dtype}")
        print("First 3 rows:")
        print(df.head(3).to_string(index=False))

    return datasets


def step2_clean_data(datasets: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Step 2: Identify and resolve missing values, duplicates, types, and invalid values."""
    print("\n" + "=" * 72)
    print("STEP 2: DATA CLEANING")
    print("=" * 72)

    customers = datasets["customers"].copy()
    products = datasets["products"].copy()
    orders = datasets["orders"].copy()
    payments = datasets["payments"].copy()

    # --- Customers ---
    print("\n[Cleaning customers.csv]")
    print("Missing values before:\n", customers.isnull().sum().to_dict())
    dup_cust = customers.duplicated(subset=["customer_id"]).sum()
    print(f"Duplicate customer_id rows removed: {dup_cust}")
    customers = customers.drop_duplicates(subset=["customer_id"], keep="first").copy()
    customers["city"] = customers["city"].fillna("Unknown").astype(str).str.strip().str.title()
    customers["state"] = customers["state"].fillna("NA").astype(str).str.strip().str.upper()
    customers["customer_name"] = customers["customer_name"].astype(str).str.strip()

    # --- Products ---
    print("\n[Cleaning products.csv]")
    print("Missing values before:\n", products.isnull().sum().to_dict())
    dup_prod = products.duplicated(subset=["product_id"]).sum()
    print(f"Duplicate product_id rows removed: {dup_prod}")
    products = products.drop_duplicates(subset=["product_id"], keep="first").copy()
    # Fill missing category with 'Uncategorized' rather than dropping valid products
    missing_cat = products["category"].isna().sum()
    products["category"] = products["category"].fillna("Uncategorized").astype(str).str.strip()
    products["weight_g"] = pd.to_numeric(products["weight_g"], errors="coerce")
    products["weight_g"] = products["weight_g"].fillna(products["weight_g"].median())
    print(f"Filled {missing_cat} missing product categories with 'Uncategorized'.")

    # --- Orders ---
    print("\n[Cleaning orders.csv]")
    print("Missing values before:\n", orders.isnull().sum().to_dict())
    dup_ord = orders.duplicated(subset=["order_id"]).sum()
    print(f"Duplicate order_id rows removed: {dup_ord}")
    orders = orders.drop_duplicates(subset=["order_id"], keep="first").copy()

    # Fix incorrect data types (e.g., '$129.90', whitespace strings, mixed date strings)
    orders["unit_price"] = (
        orders["unit_price"]
        .astype(str)
        .str.replace("$", "", regex=False)
        .str.strip()
    )
    orders["unit_price"] = pd.to_numeric(orders["unit_price"], errors="coerce")
    orders["quantity"] = pd.to_numeric(orders["quantity"].astype(str).str.strip(), errors="coerce")

    # Remove invalid quantities or unit_prices (<= 0 or NaN)
    invalid_mask = (
        orders["quantity"].isna()
        | orders["unit_price"].isna()
        | (orders["quantity"] <= 0)
        | (orders["unit_price"] <= 0)
    )
    invalid_count = int(invalid_mask.sum())
    print(f"Removed {invalid_count} orders with invalid/non-positive quantity or unit_price:")
    if invalid_count > 0:
        print(
            orders.loc[invalid_mask, ["order_id", "quantity", "unit_price"]]
            .to_string(index=False)
        )
    orders = orders.loc[~invalid_mask].copy()
    orders["quantity"] = orders["quantity"].astype(int)
    orders["unit_price"] = orders["unit_price"].round(2)

    # --- Payments ---
    print("\n[Cleaning payments.csv]")
    print("Missing values before:\n", payments.isnull().sum().to_dict())
    dup_pay = payments.duplicated(subset=["order_id"]).sum()
    payments = payments.drop_duplicates(subset=["order_id"], keep="first").copy()
    missing_pm = payments["payment_method"].isna().sum()
    payments["payment_method"] = payments["payment_method"].fillna("Unknown").astype(str).str.strip()
    payments["payment_status"] = payments["payment_status"].fillna("Failed").astype(str).str.strip()
    payments["payment_installments"] = pd.to_numeric(
        payments["payment_installments"], errors="coerce"
    ).fillna(1).astype(int)
    payments["payment_amount"] = pd.to_numeric(payments["payment_amount"], errors="coerce").round(2)
    print(f"Duplicate payment rows removed: {dup_pay}; missing payment_method filled: {missing_pm}")

    print("\nPost-cleaning record counts:")
    print(
        f"  customers={len(customers)}, products={len(products)}, "
        f"orders={len(orders)}, payments={len(payments)}"
    )

    return {
        "customers": customers.reset_index(drop=True),
        "products": products.reset_index(drop=True),
        "orders": orders.reset_index(drop=True),
        "payments": payments.reset_index(drop=True),
    }


def step3_transform_data(orders: pd.DataFrame) -> pd.DataFrame:
    """Step 3: Parse order_date, compute order_value, and extract year and month."""
    print("\n" + "=" * 72)
    print("STEP 3: DATA TRANSFORMATION")
    print("=" * 72)

    df = orders.copy()
    df["order_date"] = pd.to_datetime(df["order_date"], format="mixed", errors="raise")
    df["order_value"] = (df["quantity"] * df["unit_price"]).round(2)
    df["year"] = df["order_date"].dt.year
    df["month"] = df["order_date"].dt.month
    df["year_month"] = df["order_date"].dt.to_period("M").astype(str)

    print("Added derived columns: order_value (= quantity * unit_price), year, month, year_month")
    print(df[["order_id", "order_date", "quantity", "unit_price", "order_value", "year", "month"]].head(5).to_string(index=False))
    return df


def step4_integrate_data(
    orders: pd.DataFrame,
    customers: pd.DataFrame,
    products: pd.DataFrame,
    payments: pd.DataFrame,
) -> pd.DataFrame:
    """Step 4: Combine all four tables via Pandas merge operations."""
    print("\n" + "=" * 72)
    print("STEP 4: DATA INTEGRATION")
    print("=" * 72)
    print("Join strategy:")
    print("  1. orders LEFT JOIN customers ON customer_id")
    print("  2. result LEFT JOIN products  ON product_id")
    print("  3. result LEFT JOIN payments  ON order_id")

    combined = (
        orders.merge(customers, on="customer_id", how="left")
        .merge(products, on="product_id", how="left")
        .merge(payments, on="order_id", how="left")
    )

    # Format order_date cleanly as YYYY-MM-DD HH:MM:SS for CSV/SQLite portability
    combined = combined.sort_values("order_date").reset_index(drop=True)
    print(f"Combined dataset shape: {combined.shape[0]} rows x {combined.shape[1]} columns")
    print("Columns:", list(combined.columns))
    return combined


def step5_generate_reports(combined: pd.DataFrame, reports_dir: Path) -> dict[str, pd.DataFrame]:
    """Step 5: Compute and save all 7 required business reports using Pandas."""
    print("\n" + "=" * 72)
    print("STEP 5: DATA ANALYSIS & REQUIRED REPORTS")
    print("=" * 72)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Successful orders represent realized sales revenue; keep all orders for payment counts
    successful = combined[combined["payment_status"] == "Success"].copy()

    # Report 1: Total sales revenue and total number of orders
    r1 = pd.DataFrame(
        [
            {
                "total_orders": int(combined["order_id"].nunique()),
                "successful_orders": int(successful["order_id"].nunique()),
                "failed_orders": int((combined["payment_status"] == "Failed").sum()),
                "total_sales_revenue": round(float(successful["order_value"].sum()), 2),
                "gross_order_value_all": round(float(combined["order_value"].sum()), 2),
                "average_order_value": round(float(successful["order_value"].mean()), 2),
            }
        ]
    )
    r1.to_csv(reports_dir / "01_total_sales_and_orders.csv", index=False)

    # Report 2: Monthly sales revenue
    r2 = (
        successful.groupby(["year", "month", "year_month"], as_index=False)
        .agg(
            total_orders=("order_id", "count"),
            total_revenue=("order_value", "sum"),
        )
        .sort_values(["year", "month"])
    )
    r2["total_revenue"] = r2["total_revenue"].round(2)
    r2.to_csv(reports_dir / "02_monthly_sales_revenue.csv", index=False)

    # Report 3: Top 5 products by sales revenue
    r3 = (
        successful.groupby(["product_id", "product_name", "category"], as_index=False)
        .agg(
            units_sold=("quantity", "sum"),
            order_count=("order_id", "count"),
            total_revenue=("order_value", "sum"),
        )
        .sort_values("total_revenue", ascending=False)
        .head(5)
    )
    r3["total_revenue"] = r3["total_revenue"].round(2)
    r3.to_csv(reports_dir / "03_top_5_products.csv", index=False)

    # Report 4: Top 5 customers by total purchase value
    r4 = (
        successful.groupby(["customer_id", "customer_name", "city", "state"], as_index=False)
        .agg(
            total_orders=("order_id", "count"),
            total_items=("quantity", "sum"),
            total_purchase_value=("order_value", "sum"),
        )
        .sort_values("total_purchase_value", ascending=False)
        .head(5)
    )
    r4["total_purchase_value"] = r4["total_purchase_value"].round(2)
    r4.to_csv(reports_dir / "04_top_5_customers.csv", index=False)

    # Report 5: Sales grouped by city (and by state/region)
    r5_city = (
        successful.groupby(["city", "state"], as_index=False)
        .agg(
            total_orders=("order_id", "count"),
            total_revenue=("order_value", "sum"),
        )
        .sort_values("total_revenue", ascending=False)
    )
    r5_city["total_revenue"] = r5_city["total_revenue"].round(2)
    r5_city.to_csv(reports_dir / "05_sales_by_city.csv", index=False)

    r5_state = (
        successful.groupby("state", as_index=False)
        .agg(
            total_orders=("order_id", "count"),
            total_revenue=("order_value", "sum"),
        )
        .sort_values("total_revenue", ascending=False)
    )
    r5_state["total_revenue"] = r5_state["total_revenue"].round(2)
    r5_state.to_csv(reports_dir / "05b_sales_by_state.csv", index=False)

    # Report 6: Number of successful and failed payments
    r6 = (
        combined.groupby("payment_status", as_index=False)
        .agg(
            payment_count=("payment_id", "count"),
            total_order_value=("order_value", "sum"),
        )
        .sort_values("payment_count", ascending=False)
    )
    r6["total_order_value"] = r6["total_order_value"].round(2)
    r6.to_csv(reports_dir / "06_payment_status_counts.csv", index=False)

    # Report 7: Sales grouped by payment method
    r7 = (
        successful.groupby("payment_method", as_index=False)
        .agg(
            successful_orders=("order_id", "count"),
            total_revenue=("order_value", "sum"),
            avg_order_value=("order_value", "mean"),
        )
        .sort_values("total_revenue", ascending=False)
    )
    r7["total_revenue"] = r7["total_revenue"].round(2)
    r7["avg_order_value"] = r7["avg_order_value"].round(2)
    r7.to_csv(reports_dir / "07_sales_by_payment_method.csv", index=False)

    reports = {
        "Report 1 - Total Sales Revenue & Orders": r1,
        "Report 2 - Monthly Sales Revenue": r2,
        "Report 3 - Top 5 Products by Revenue": r3,
        "Report 4 - Top 5 Customers by Purchase Value": r4,
        "Report 5 - Top Cities by Sales Revenue (Top 10)": r5_city.head(10),
        "Report 6 - Payment Status Counts": r6,
        "Report 7 - Sales by Payment Method": r7,
    }
    for title, df_rep in reports.items():
        print(f"\n--- {title} ---")
        print(df_rep.to_string(index=False))

    return {
        "r1": r1,
        "r2": r2,
        "r3": r3,
        "r4": r4,
        "r5_city": r5_city,
        "r5_state": r5_state,
        "r6": r6,
        "r7": r7,
    }


def step6_sqlite_queries(
    cleaned: dict[str, pd.DataFrame],
    combined: pd.DataFrame,
    db_path: Path,
    reports_dir: Path,
) -> None:
    """Step 6: Store cleaned & combined tables in SQLite and run 7 SQL queries."""
    print("\n" + "=" * 72)
    print("STEP 6: SQLITE DATABASE & SQL QUERIES")
    print("=" * 72)

    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(db_path)
    try:
        for table_name, df in cleaned.items():
            df_copy = df.copy()
            if "order_date" in df_copy.columns:
                df_copy["order_date"] = df_copy["order_date"].astype(str)
            df_copy.to_sql(table_name, conn, if_exists="replace", index=False)

        combined_sql = combined.copy()
        combined_sql["order_date"] = combined_sql["order_date"].astype(str)
        combined_sql.to_sql("combined_sales", conn, if_exists="replace", index=False)
        print(f"Loaded tables into SQLite database: {db_path}")

        queries = [
            (
                "Q1: Total Successful Orders & Sales Revenue",
                """
                SELECT
                    COUNT(order_id) AS successful_orders,
                    ROUND(SUM(order_value), 2) AS total_sales_revenue,
                    ROUND(AVG(order_value), 2) AS avg_order_value
                FROM combined_sales
                WHERE payment_status = 'Success';
                """,
            ),
            (
                "Q2: Monthly Sales Revenue (Chronological)",
                """
                SELECT
                    year_month,
                    COUNT(order_id) AS order_count,
                    ROUND(SUM(order_value), 2) AS monthly_revenue
                FROM combined_sales
                WHERE payment_status = 'Success'
                GROUP BY year_month
                ORDER BY year_month ASC;
                """,
            ),
            (
                "Q3: Top 5 Product Categories by Revenue",
                """
                SELECT
                    category,
                    SUM(quantity) AS units_sold,
                    ROUND(SUM(order_value), 2) AS category_revenue
                FROM combined_sales
                WHERE payment_status = 'Success'
                GROUP BY category
                ORDER BY category_revenue DESC
                LIMIT 5;
                """,
            ),
            (
                "Q4: Top 5 Customers by Total Purchase Value",
                """
                SELECT
                    customer_id,
                    customer_name,
                    city,
                    COUNT(order_id) AS total_orders,
                    ROUND(SUM(order_value), 2) AS total_spent
                FROM combined_sales
                WHERE payment_status = 'Success'
                GROUP BY customer_id, customer_name, city
                ORDER BY total_spent DESC
                LIMIT 5;
                """,
            ),
            (
                "Q5: Sales by State (Region) with Minimum 2 Orders",
                """
                SELECT
                    state,
                    COUNT(order_id) AS total_orders,
                    ROUND(SUM(order_value), 2) AS total_revenue
                FROM combined_sales
                WHERE payment_status = 'Success'
                GROUP BY state
                HAVING COUNT(order_id) >= 2
                ORDER BY total_revenue DESC;
                """,
            ),
            (
                "Q6: Payment Success vs Failed Counts",
                """
                SELECT
                    payment_status,
                    COUNT(payment_id) AS payment_count,
                    ROUND(SUM(order_value), 2) AS total_order_value
                FROM combined_sales
                GROUP BY payment_status
                ORDER BY payment_count DESC;
                """,
            ),
            (
                "Q7: Revenue Breakdown by Payment Method",
                """
                SELECT
                    payment_method,
                    COUNT(order_id) AS successful_orders,
                    ROUND(SUM(order_value), 2) AS total_revenue,
                    ROUND(AVG(order_value), 2) AS avg_order_value
                FROM combined_sales
                WHERE payment_status = 'Success'
                GROUP BY payment_method
                ORDER BY total_revenue DESC;
                """,
            ),
        ]

        sql_log_lines = []
        for title, sql in queries:
            sql_clean = "\n".join(line.strip() for line in sql.strip().splitlines())
            res = pd.read_sql_query(sql_clean, conn)
            header = f"\n=== {title} ==="
            print(header)
            print(sql_clean)
            print(res.to_string(index=False))
            sql_log_lines.append(header)
            sql_log_lines.append(sql_clean)
            sql_log_lines.append("--- Result ---")
            sql_log_lines.append(res.to_string(index=False))

        (reports_dir / "sql_query_results.txt").write_text(
            "\n".join(sql_log_lines), encoding="utf-8"
        )
    finally:
        conn.close()


def step7_save_outputs_and_charts(
    cleaned_orders: pd.DataFrame,
    combined: pd.DataFrame,
    reports: dict[str, pd.DataFrame],
    output_dir: Path,
    charts_dir: Path,
) -> None:
    """Step 7: Save cleaned_data.csv, combined_data.csv, and Matplotlib report charts."""
    print("\n" + "=" * 72)
    print("STEP 7: SAVING DATASETS & VISUAL CHARTS")
    print("=" * 72)

    output_dir.mkdir(parents=True, exist_ok=True)
    charts_dir.mkdir(parents=True, exist_ok=True)

    cleaned_path = output_dir / "cleaned_data.csv"
    combined_path = output_dir / "combined_data.csv"
    cleaned_orders.to_csv(cleaned_path, index=False)
    combined.to_csv(combined_path, index=False)
    print(f"Saved {cleaned_path} ({len(cleaned_orders)} rows)")
    print(f"Saved {combined_path} ({len(combined)} rows)")

    plt.style.use("seaborn-v0_8-whitegrid")

    # Chart 1: Monthly Sales Revenue
    r2 = reports["r2"]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(r2["year_month"], r2["total_revenue"], marker="o", linewidth=2.2, color="#1f77b4")
    ax.fill_between(r2["year_month"], r2["total_revenue"], alpha=0.15, color="#1f77b4")
    ax.set_title("Monthly Sales Revenue (Successful Orders)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Month")
    ax.set_ylabel("Revenue (BRL)")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    fig.savefig(charts_dir / "monthly_sales_revenue.png", dpi=150)
    plt.close(fig)

    # Chart 2: Top 5 Products & Top 5 Customers
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    r3 = reports["r3"].sort_values("total_revenue", ascending=True)
    axes[0].barh(r3["product_name"], r3["total_revenue"], color="#2ca02c")
    axes[0].set_title("Top 5 Products by Sales Revenue", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Revenue (BRL)")

    r4 = reports["r4"].sort_values("total_purchase_value", ascending=True)
    axes[1].barh(r4["customer_name"], r4["total_purchase_value"], color="#ff7f0e")
    axes[1].set_title("Top 5 Customers by Total Purchase Value", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Purchase Value (BRL)")
    plt.tight_layout()
    fig.savefig(charts_dir / "top_products_and_customers.png", dpi=150)
    plt.close(fig)

    # Chart 3: Payment Status & Payment Methods
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    r6 = reports["r6"]
    colors_status = ["#2ca02c" if s == "Success" else "#d62728" for s in r6["payment_status"]]
    axes[0].bar(r6["payment_status"], r6["payment_count"], color=colors_status)
    axes[0].set_title("Successful vs Failed Payments", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Number of Payments")

    r7 = reports["r7"].sort_values("total_revenue", ascending=False)
    axes[1].bar(r7["payment_method"], r7["total_revenue"], color="#9467bd")
    axes[1].set_title("Sales Revenue by Payment Method", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Revenue (BRL)")
    plt.tight_layout()
    fig.savefig(charts_dir / "payment_analysis.png", dpi=150)
    plt.close(fig)

    print(f"Saved report charts to {charts_dir}")


def main() -> None:
    raw_datasets = step1_load_data(DATA_DIR)
    cleaned = step2_clean_data(raw_datasets)
    cleaned_orders = step3_transform_data(cleaned["orders"])
    cleaned["orders"] = cleaned_orders
    combined = step4_integrate_data(
        cleaned_orders, cleaned["customers"], cleaned["products"], cleaned["payments"]
    )
    reports = step5_generate_reports(combined, REPORTS_DIR)
    step6_sqlite_queries(cleaned, combined, DB_PATH, REPORTS_DIR)
    step7_save_outputs_and_charts(cleaned_orders, combined, reports, OUTPUT_DIR, CHARTS_DIR)
    print("\nPipeline completed successfully!")


if __name__ == "__main__":
    main()
