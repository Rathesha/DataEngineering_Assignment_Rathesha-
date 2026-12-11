# Data Engineering Practical Assignment

**Simple E-Commerce Data Processing and Reporting System Using Python, Pandas, and SQL (SQLite)**

## 1. Project Overview
This project implements an end-to-end e-commerce data engineering workflow using basic Python libraries (**Pandas**, **SQLite**, and **Matplotlib**) without PySpark or distributed frameworks. It ingests four relational CSV files (`customers.csv`, `products.csv`, `orders.csv`, `payments.csv`), cleans data-quality defects, performs transformations and joins, generates all seven required business reports, executes analytical SQL queries against an SQLite database, and exports clean datasets and visual charts.

## 2. Dataset Source & Schema Description
The input datasets in `data/` are curated from the public Kaggle **[Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)** (`olistbr/brazilian-ecommerce`), containing 200 real e-commerce orders (plus realistic raw data-quality defects for the cleaning step) spanning June 2017 – August 2018.

You can reproduce or refresh `data/*.csv` directly from the public Olist dataset mirror using:
```bash
python src/prepare_dataset.py --download --out-dir data
```

### Input CSV Files & Columns

1. **`data/customers.csv`** (110 raw rows → 108 unique customers after cleaning)
   - `customer_id`: Unique customer identifier (Primary Key, derived from Olist `customer_unique_id`).
   - `customer_name`: Customer full name.
   - `city`: Customer city.
   - `state`: Customer two-letter Brazilian state/region code (e.g., `SP`, `RJ`, `MG`).

2. **`data/products.csv`** (162 unique products)
   - `product_id`: Unique product identifier (Primary Key).
   - `product_name`: Human-readable product name.
   - `category`: English-translated product category (derived from Olist `product_category_name_translation.csv`).
   - `weight_g`: Product weight in grams.

3. **`data/orders.csv`** (207 raw rows → 200 valid orders after cleaning)
   - `order_id`: Unique order identifier (Primary Key).
   - `customer_id`: Foreign key referencing `customers.csv`.
   - `product_id`: Foreign key referencing `products.csv`.
   - `order_date`: Order purchase timestamp.
   - `quantity`: Number of items purchased in the order.
   - `unit_price`: Unit price of the product (BRL).
   - `order_status`: Fulfillment status (`delivered`, `shipped`, `canceled`, `unavailable`).

4. **`data/payments.csv`** (200 payment records)
   - `payment_id`: Unique payment record identifier (Primary Key).
   - `order_id`: Foreign key referencing `orders.csv`.
   - `payment_method`: Payment type (`Credit Card`, `Boleto`, `Voucher`, `Debit Card`).
   - `payment_status`: Derived payment outcome (`Success` for fulfilled orders, `Failed` for `canceled`/`unavailable` or undefined payments).
   - `payment_installments`: Number of payment installments.
   - `payment_amount`: Total payment amount recorded (BRL).

## 3. Repository Structure
```text
├── data/
│   ├── customers.csv
│   ├── products.csv
│   ├── orders.csv
│   └── payments.csv
├── notebooks/
│   └── data_processing.ipynb
├── src/
│   ├── prepare_dataset.py
│   └── data_pipeline.py
├── output/
│   ├── cleaned_data.csv
│   ├── combined_data.csv
│   ├── ecommerce.db
│   └── reports/
│       ├── 01_total_sales_and_orders.csv
│       ├── 02_monthly_sales_revenue.csv
│       ├── 03_top_5_products.csv
│       ├── 04_top_5_customers.csv
│       ├── 05_sales_by_city.csv
│       ├── 05b_sales_by_state.csv
│       ├── 06_payment_status_counts.csv
│       ├── 07_sales_by_payment_method.csv
│       ├── sql_query_results.txt
│       └── charts/
├── screenshots/
│   ├── 01_pipeline_reports_output.png
│   ├── 02_sql_queries_output.png
│   ├── monthly_sales_revenue.png
│   ├── top_products_and_customers.png
│   └── payment_analysis.png
├── README.md
└── requirements.txt
```

## 4. Setup & How to Run

### Prerequisites
- Python 3.10+ installed

### Installation
```bash
pip install -r requirements.txt
```

### Run the Complete Python Pipeline
```bash
python src/data_pipeline.py
```
This runs Steps 1–7 end-to-end and generates `output/cleaned_data.csv`, `output/combined_data.csv`, `output/ecommerce.db`, all CSV reports in `output/reports/`, and charts in `output/reports/charts/`.

### Run the Jupyter Notebook
```bash
jupyter notebook notebooks/data_processing.ipynb
```

## 5. Processing & Cleaning Decisions

### Step 2 – Data Cleaning
- **Duplicate records**: Dropped 2 duplicate `customer_id` rows in `customers.csv` and 3 duplicate `order_id` rows in `orders.csv` (`keep="first"`).
- **Missing values**: Filled 1 missing `city` with `"Unknown"`, 1 missing `payment_method` with `"Unknown"`, and 8 missing product `category` entries with `"Uncategorized"` to preserve valid transaction history rather than discarding revenue records.
- **Data type normalization**: Stripped currency symbols (`$`) and whitespace from `unit_price` and `quantity`, converted both to numeric types, and parsed mixed `order_date` strings using `pd.to_datetime(..., format="mixed")`.
- **Invalid quantities & prices**: Removed 4 corrupted order records (`ORD_BAD00001`–`ORD_BAD00004`) where `quantity <= 0` or `unit_price <= 0`.

### Step 3 & Step 4 – Transformation & Integration
- Computed `order_value = quantity * unit_price`, plus `year`, `month`, and `year_month` from `order_date`.
- Integrated all tables using sequential **left joins** in Pandas:
  1. `orders` merged with `customers` on `customer_id`
  2. Result merged with `products` on `product_id`
  3. Result merged with `payments` on `order_id`

## 6. Key Output Summary
- **Total Valid Orders**: 200 (178 `Success`, 22 `Failed`)
- **Total Realized Sales Revenue (`Success`)**: 16,891.80 BRL (average order value: 94.90 BRL)
- **Top Product by Revenue**: `Cool Stuff (1FA5)` (`PROD_D35D1FA5`) — 1,013.40 BRL
- **Top Customer by Purchase Value**: `Henrique Fernandes` (`CUST_FE81BB32`, Sao Paulo) — 1,535.40 BRL across 5 orders
- **Top Payment Method**: `Credit Card` — 121 successful orders totaling 11,991.16 BRL

All 7 business reports and 7 SQLite SQL query outputs are stored in `output/reports/`, with visual snapshots in `screenshots/`.
