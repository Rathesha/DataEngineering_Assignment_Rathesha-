"""
prepare_dataset.py
------------------
Builds the four assignment CSV files (customers.csv, products.csv, orders.csv,
payments.csv) from the public Kaggle "Brazilian E-Commerce Public Dataset by Olist"
(dataset slug: olistbr/brazilian-ecommerce).

Usage:
    python src/prepare_dataset.py --raw-dir <path_to_olist_csvs> --out-dir data
    python src/prepare_dataset.py --download --out-dir data
"""

import argparse
import os
from pathlib import Path
import numpy as np
import pandas as pd
import requests

GITHUB_MIRROR_BASE = (
    "https://raw.githubusercontent.com/Ganesh7699/Brazilian-E-Commerce-OList/main/"
)
REQUIRED_RAW_FILES = [
    "olist_customers_dataset.csv",
    "olist_products_dataset.csv",
    "olist_orders_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_order_payments_dataset.csv",
    "product_category_name_translation.csv",
]

FIRST_NAMES = [
    "Lucas", "Mariana", "Gabriel", "Beatriz", "Rafael", "Camila", "Matheus",
    "Larissa", "Bruno", "Juliana", "Felipe", "Amanda", "Gustavo", "Fernanda",
    "Thiago", "Patrícia", "Rodrigo", "Isabela", "Daniel", "Carolina", "Henrique",
    "Letícia", "Eduardo", "Natália", "Leonardo", "Vanessa", "Diego", "Aline",
    "Vinícius", "Renata",
]
LAST_NAMES = [
    "Silva", "Santos", "Oliveira", "Souza", "Rodrigues", "Ferreira", "Alves",
    "Pereira", "Lima", "Gomes", "Costa", "Ribeiro", "Martins", "Carvalho",
    "Almeida", "Lopes", "Soares", "Fernandes", "Vieira", "Barbosa",
]


def download_raw_files(raw_dir: Path) -> None:
    """Download Olist Kaggle CSV files from the public GitHub mirror if absent."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    for filename in REQUIRED_RAW_FILES:
        dest = raw_dir / filename
        if dest.exists() and dest.stat().st_size > 0:
            print(f"[skip] {filename} already exists ({dest.stat().st_size:,} bytes)")
            continue
        url = GITHUB_MIRROR_BASE + filename
        print(f"[download] {url} -> {dest}")
        resp = requests.get(url, timeout=120)
        resp.raise_for_status()
        dest.write_bytes(resp.content)


def deterministic_customer_name(unique_id: str) -> str:
    """Generate a reproducible readable name from an anonymized Olist customer ID."""
    seed = int(unique_id[:8], 16)
    first = FIRST_NAMES[seed % len(FIRST_NAMES)]
    last = LAST_NAMES[(seed // len(FIRST_NAMES)) % len(LAST_NAMES)]
    return f"{first} {last}"


def build_assignment_datasets(raw_dir: Path, out_dir: Path, seed: int = 42) -> None:
    """Curate ~200 real Olist orders into the 4 assignment CSV tables."""
    rng = np.random.default_rng(seed)

    cust_raw = pd.read_csv(raw_dir / "olist_customers_dataset.csv")
    prod_raw = pd.read_csv(raw_dir / "olist_products_dataset.csv")
    orders_raw = pd.read_csv(raw_dir / "olist_orders_dataset.csv")
    items_raw = pd.read_csv(raw_dir / "olist_order_items_dataset.csv")
    pay_raw = pd.read_csv(raw_dir / "olist_order_payments_dataset.csv")
    trans_raw = pd.read_csv(raw_dir / "product_category_name_translation.csv")

    # Translate product categories to English; preserve genuine NaN categories
    prod_merged = prod_raw.merge(trans_raw, on="product_category_name", how="left")
    prod_merged["category"] = prod_merged["product_category_name_english"].fillna(
        prod_merged["product_category_name"]
    )

    # Aggregate order items to (order_id, product_id) -> quantity, unit_price
    # Keep primary product per order (highest total item value) for clean 1-order-per-row schema
    items_agg = (
        items_raw.groupby(["order_id", "product_id"], as_index=False)
        .agg(quantity=("order_item_id", "count"), unit_price=("price", "mean"))
    )
    items_agg["line_total"] = items_agg["quantity"] * items_agg["unit_price"]
    items_agg = (
        items_agg.sort_values("line_total", ascending=False)
        .drop_duplicates(subset=["order_id"], keep="first")
        .drop(columns=["line_total"])
    )

    # Primary payment per order (highest payment_value)
    pay_primary = (
        pay_raw.sort_values("payment_value", ascending=False)
        .drop_duplicates(subset=["order_id"], keep="first")
    )

    # Join core Olist tables
    merged = (
        orders_raw.merge(cust_raw, on="customer_id", how="inner")
        .merge(items_agg, on="order_id", how="inner")
        .merge(prod_merged[["product_id", "category", "product_weight_g"]], on="product_id", how="inner")
        .merge(
            pay_primary[["order_id", "payment_type", "payment_installments", "payment_value"]],
            on="order_id",
            how="inner",
        )
    )

    # Focus on 2017-06 to 2018-08 for rich monthly coverage
    merged["order_dt"] = pd.to_datetime(merged["order_purchase_timestamp"])
    merged = merged[(merged["order_dt"] >= "2017-06-01") & (merged["order_dt"] <= "2018-08-31")].copy()

    # Sample ~200 real orders: include full histories of top repeat customers
    # and popular products so Top-5 Customer and Top-5 Product aggregations are rich.
    repeat_counts = merged["customer_unique_id"].value_counts()
    top_repeat_custs = repeat_counts[repeat_counts >= 3].head(18).index
    repeat_cust_orders = merged[merged["customer_unique_id"].isin(top_repeat_custs)]

    top_prods = merged["product_id"].value_counts().head(12).index
    popular_prod_orders = merged[merged["product_id"].isin(top_prods)].sample(
        n=min(40, len(merged[merged["product_id"].isin(top_prods)])), random_state=seed
    )

    failed_pool = merged[merged["order_status"].isin(["canceled", "unavailable"])]
    missing_cat_pool = merged[merged["category"].isna()]
    voucher_pool = merged[(merged["payment_type"] == "voucher") & (merged["order_status"] == "delivered")]
    debit_pool = merged[(merged["payment_type"] == "debit_card") & (merged["order_status"] == "delivered")]
    boleto_pool = merged[(merged["payment_type"] == "boleto") & (merged["order_status"] == "delivered")]
    multi_qty_pool = merged[(merged["quantity"] >= 2) & (merged["order_status"] == "delivered")]
    general_pool = merged[merged["order_status"] == "delivered"]

    parts = [
        repeat_cust_orders,
        popular_prod_orders,
        failed_pool.sample(n=min(22, len(failed_pool)), random_state=seed),
        missing_cat_pool.sample(n=min(4, len(missing_cat_pool)), random_state=seed),
        voucher_pool.sample(n=min(15, len(voucher_pool)), random_state=seed),
        debit_pool.sample(n=min(15, len(debit_pool)), random_state=seed),
        boleto_pool.sample(n=min(20, len(boleto_pool)), random_state=seed),
        multi_qty_pool.sample(n=min(20, len(multi_qty_pool)), random_state=seed),
        general_pool.sample(n=50, random_state=seed),
    ]
    sampled = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["order_id"]).head(200).copy()

    # Create readable deterministic IDs traceable to Olist hex IDs
    sampled["cust_id_clean"] = "CUST_" + sampled["customer_unique_id"].str[:8].str.upper()
    sampled["prod_id_clean"] = "PROD_" + sampled["product_id"].str[:8].str.upper()
    sampled["ord_id_clean"] = "ORD_" + sampled["order_id"].str[:8].str.upper()

    # Ensure unique customer_id -> single city/state mapping
    customers_df = (
        sampled[["cust_id_clean", "customer_unique_id", "customer_city", "customer_state"]]
        .drop_duplicates(subset=["cust_id_clean"])
        .copy()
    )
    customers_df["customer_name"] = customers_df["customer_unique_id"].apply(deterministic_customer_name)
    customers_df["city"] = customers_df["customer_city"].str.title()
    customers_df["state"] = customers_df["customer_state"].str.upper()
    customers_df = customers_df[["cust_id_clean", "customer_name", "city", "state"]].rename(
        columns={"cust_id_clean": "customer_id"}
    ).reset_index(drop=True)

    # Products table
    products_df = (
        sampled[["prod_id_clean", "category", "product_weight_g"]]
        .drop_duplicates(subset=["prod_id_clean"])
        .copy()
        .reset_index(drop=True)
    )
    products_df["category_clean"] = (
        products_df["category"]
        .fillna("Uncategorized")
        .str.replace("_", " ")
        .str.title()
    )
    products_df["product_name"] = [
        f"{cat} ({pid[-4:]})"
        for cat, pid in zip(products_df["category_clean"], products_df["prod_id_clean"])
    ]
    products_df["category"] = products_df["category"].apply(
        lambda x: x.replace("_", " ").title() if pd.notna(x) else np.nan
    )
    products_df = products_df[["prod_id_clean", "product_name", "category", "product_weight_g"]].rename(
        columns={"prod_id_clean": "product_id", "product_weight_g": "weight_g"}
    )

    # Orders table
    orders_df = sampled[
        ["ord_id_clean", "cust_id_clean", "prod_id_clean", "order_purchase_timestamp", "quantity", "unit_price", "order_status"]
    ].rename(
        columns={
            "ord_id_clean": "order_id",
            "cust_id_clean": "customer_id",
            "prod_id_clean": "product_id",
            "order_purchase_timestamp": "order_date",
        }
    ).reset_index(drop=True)
    orders_df["unit_price"] = orders_df["unit_price"].round(2)

    # Payments table
    payments_df = sampled[
        ["ord_id_clean", "payment_type", "order_status", "payment_installments", "payment_value"]
    ].copy().reset_index(drop=True)
    payments_df["payment_id"] = [f"PAY_{i+1:04d}" for i in range(len(payments_df))]
    payments_df["payment_method"] = payments_df["payment_type"].replace(
        {
            "credit_card": "Credit Card",
            "boleto": "Boleto",
            "voucher": "Voucher",
            "debit_card": "Debit Card",
            "not_defined": np.nan,
        }
    )
    payments_df["payment_status"] = np.where(
        payments_df["order_status"].isin(["canceled", "unavailable"])
        | payments_df["payment_type"].eq("not_defined"),
        "Failed",
        "Success",
    )
    payments_df = payments_df.rename(
        columns={"ord_id_clean": "order_id", "payment_value": "payment_amount"}
    )[
        ["payment_id", "order_id", "payment_method", "payment_status", "payment_installments", "payment_amount"]
    ]
    payments_df["payment_amount"] = payments_df["payment_amount"].round(2)

    # ------------------------------------------------------------------
    # Inject realistic raw ingestion defects so Step 2 (Data Cleaning)
    # demonstrates handling missing values, duplicates, type errors,
    # and invalid quantities/prices (leaving ~195+ valid clean orders).
    # ------------------------------------------------------------------
    # 1. Duplicate records
    customers_df = pd.concat([customers_df, customers_df.iloc[[0, 3]]], ignore_index=True)
    orders_df = pd.concat([orders_df, orders_df.iloc[[2, 10, 25]]], ignore_index=True)

    # 2. Missing values (beyond natural Olist NaN categories)
    single_order_custs = orders_df["customer_id"].value_counts()
    single_order_custs = single_order_custs[single_order_custs == 1].index
    if len(single_order_custs) > 0:
        target_cid = single_order_custs[0]
        customers_df.loc[customers_df["customer_id"] == target_cid, "city"] = np.nan
    else:
        customers_df.loc[5, "city"] = np.nan
    payments_df.loc[8, "payment_method"] = np.nan

    # 3. Incorrect data types (string-formatted prices/quantities/dates)
    orders_df["unit_price"] = orders_df["unit_price"].astype(object)
    orders_df["quantity"] = orders_df["quantity"].astype(object)
    orders_df.loc[4, "unit_price"] = f"${orders_df.loc[4, 'unit_price']}"
    orders_df.loc[11, "unit_price"] = f" {orders_df.loc[11, 'unit_price']} "
    orders_df.loc[14, "quantity"] = f" {orders_df.loc[14, 'quantity']} "
    orders_df.loc[18, "order_date"] = str(orders_df.loc[18, "order_date"])[:10].replace("-", "/")

    # 4. Invalid quantities and prices (zero or negative)
    bad_rows = pd.DataFrame(
        [
            {
                "order_id": "ORD_BAD00001",
                "customer_id": customers_df.loc[0, "customer_id"],
                "product_id": products_df.loc[0, "product_id"],
                "order_date": "2018-03-15 14:20:00",
                "quantity": -2,
                "unit_price": 79.90,
                "order_status": "delivered",
            },
            {
                "order_id": "ORD_BAD00002",
                "customer_id": customers_df.loc[1, "customer_id"],
                "product_id": products_df.loc[1, "product_id"],
                "order_date": "2018-04-02 09:10:00",
                "quantity": 0,
                "unit_price": 120.00,
                "order_status": "delivered",
            },
            {
                "order_id": "ORD_BAD00003",
                "customer_id": customers_df.loc[2, "customer_id"],
                "product_id": products_df.loc[2, "product_id"],
                "order_date": "2018-05-11 16:45:00",
                "quantity": 1,
                "unit_price": -45.50,
                "order_status": "delivered",
            },
            {
                "order_id": "ORD_BAD00004",
                "customer_id": customers_df.loc[3, "customer_id"],
                "product_id": products_df.loc[3, "product_id"],
                "order_date": "2018-06-20 11:00:00",
                "quantity": 2,
                "unit_price": 0.00,
                "order_status": "delivered",
            },
        ]
    )
    orders_df = pd.concat([orders_df, bad_rows], ignore_index=True)

    # Save the 4 CSV files
    out_dir.mkdir(parents=True, exist_ok=True)
    customers_df.to_csv(out_dir / "customers.csv", index=False)
    products_df.to_csv(out_dir / "products.csv", index=False)
    orders_df.to_csv(out_dir / "orders.csv", index=False)
    payments_df.to_csv(out_dir / "payments.csv", index=False)

    print("Saved 4 assignment CSV files to", out_dir.resolve())
    print(f"  customers.csv: {len(customers_df)} rows")
    print(f"  products.csv : {len(products_df)} rows")
    print(f"  orders.csv   : {len(orders_df)} rows")
    print(f"  payments.csv : {len(payments_df)} rows")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare assignment CSVs from Kaggle Olist dataset.")
    parser.add_argument("--raw-dir", type=Path, default=Path("raw_olist"), help="Directory containing Olist CSVs.")
    parser.add_argument("--out-dir", type=Path, default=Path("data"), help="Output directory for 4 CSVs.")
    parser.add_argument("--download", action="store_true", help="Download Olist CSVs from public GitHub mirror.")
    args = parser.parse_args()

    if args.download:
        download_raw_files(args.raw_dir)
    build_assignment_datasets(args.raw_dir, args.out_dir)


if __name__ == "__main__":
    main()
