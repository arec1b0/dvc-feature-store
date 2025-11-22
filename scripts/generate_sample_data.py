#!/usr/bin/env python
"""Generate sample feature data for demonstration.

Creates realistic sample datasets for customer and transaction domains.
"""

import sys
from datetime import datetime, timedelta
from pathlib import Path
import random

# Fix Windows console encoding
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd
import numpy as np

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def generate_customer_demographics(n_customers: int = 1000) -> pd.DataFrame:
    """Generate sample customer demographics data."""
    random.seed(42)
    np.random.seed(42)

    countries = ["US", "UK", "DE", "FR", "JP", "AU", "CA", "BR", "IN", "MX"]
    genders = ["M", "F", "O", None]

    base_date = datetime(2020, 1, 1)

    data = {
        "customer_id": [f"CUST_{i:06d}" for i in range(n_customers)],
        "age": np.random.randint(18, 80, n_customers),
        "gender": [random.choice(genders) for _ in range(n_customers)],
        "country": [random.choice(countries) for _ in range(n_customers)],
        "signup_date": [
            base_date + timedelta(days=random.randint(0, 1500))
            for _ in range(n_customers)
        ],
        "is_active": np.random.choice([True, False], n_customers, p=[0.85, 0.15]),
        "loyalty_score": np.random.uniform(0, 100, n_customers).round(2),
    }

    df = pd.DataFrame(data)

    # Set proper dtypes
    df["customer_id"] = df["customer_id"].astype("string")
    df["age"] = df["age"].astype("int64")
    df["gender"] = df["gender"].astype("string")
    df["country"] = df["country"].astype("string")
    df["signup_date"] = pd.to_datetime(df["signup_date"])
    df["is_active"] = df["is_active"].astype("boolean")
    df["loyalty_score"] = df["loyalty_score"].astype("float64")

    return df


def generate_transaction_aggregates(customer_ids: list[str]) -> pd.DataFrame:
    """Generate sample transaction aggregates data."""
    np.random.seed(42)
    random.seed(42)

    n_customers = len(customer_ids)

    # Not all customers have transactions
    active_customers = random.sample(customer_ids, int(n_customers * 0.9))

    data = {
        "customer_id": active_customers,
        "total_transactions": np.random.randint(1, 500, len(active_customers)),
        "total_amount": np.random.uniform(10, 50000, len(active_customers)).round(2),
        "avg_transaction_value": np.random.uniform(10, 500, len(active_customers)).round(2),
        "max_transaction_value": np.random.uniform(100, 5000, len(active_customers)).round(2),
        "days_since_last_transaction": np.random.randint(0, 365, len(active_customers)),
        "favorite_category": [
            random.choice(["electronics", "clothing", "food", "books", "sports"])
            for _ in active_customers
        ],
    }

    df = pd.DataFrame(data)

    # Calculate last transaction date
    today = datetime.now()
    df["last_transaction_date"] = df["days_since_last_transaction"].apply(
        lambda x: today - timedelta(days=int(x))
    )
    df = df.drop(columns=["days_since_last_transaction"])

    # Set proper dtypes
    df["customer_id"] = df["customer_id"].astype("string")
    df["total_transactions"] = df["total_transactions"].astype("int64")
    df["total_amount"] = df["total_amount"].astype("float64")
    df["avg_transaction_value"] = df["avg_transaction_value"].astype("float64")
    df["max_transaction_value"] = df["max_transaction_value"].astype("float64")
    df["favorite_category"] = df["favorite_category"].astype("string")
    df["last_transaction_date"] = pd.to_datetime(df["last_transaction_date"])

    return df


def generate_product_features(n_products: int = 500) -> pd.DataFrame:
    """Generate sample product features data."""
    np.random.seed(42)
    random.seed(42)

    categories = ["electronics", "clothing", "food", "books", "sports", "home", "beauty"]
    brands = ["BrandA", "BrandB", "BrandC", "BrandD", "BrandE", "Generic"]

    data = {
        "product_id": [f"PROD_{i:05d}" for i in range(n_products)],
        "category": [random.choice(categories) for _ in range(n_products)],
        "brand": [random.choice(brands) for _ in range(n_products)],
        "price": np.random.uniform(5, 1000, n_products).round(2),
        "avg_rating": np.random.uniform(1, 5, n_products).round(1),
        "review_count": np.random.randint(0, 5000, n_products),
        "stock_quantity": np.random.randint(0, 1000, n_products),
        "is_featured": np.random.choice([True, False], n_products, p=[0.1, 0.9]),
    }

    df = pd.DataFrame(data)

    # Set proper dtypes
    df["product_id"] = df["product_id"].astype("string")
    df["category"] = df["category"].astype("string")
    df["brand"] = df["brand"].astype("string")
    df["price"] = df["price"].astype("float64")
    df["avg_rating"] = df["avg_rating"].astype("float64")
    df["review_count"] = df["review_count"].astype("int64")
    df["stock_quantity"] = df["stock_quantity"].astype("int64")
    df["is_featured"] = df["is_featured"].astype("boolean")

    return df


def main() -> None:
    """Generate all sample datasets."""
    print("=" * 60)
    print("Generating Sample Feature Data")
    print("=" * 60)

    # Create output directory
    data_dir = project_root / "data" / "samples"
    data_dir.mkdir(parents=True, exist_ok=True)

    # Generate customer demographics
    print("\n[+] Generating customer demographics...")
    customer_df = generate_customer_demographics(1000)
    customer_path = data_dir / "customer_demographics.parquet"
    customer_df.to_parquet(customer_path, index=False)
    print(f"    Saved {len(customer_df):,} rows to {customer_path.name}")
    print(f"    Columns: {list(customer_df.columns)}")

    # Generate transaction aggregates
    print("\n[+] Generating transaction aggregates...")
    transaction_df = generate_transaction_aggregates(customer_df["customer_id"].tolist())
    transaction_path = data_dir / "transaction_aggregates.parquet"
    transaction_df.to_parquet(transaction_path, index=False)
    print(f"    Saved {len(transaction_df):,} rows to {transaction_path.name}")
    print(f"    Columns: {list(transaction_df.columns)}")

    # Generate product features
    print("\n[+] Generating product features...")
    product_df = generate_product_features(500)
    product_path = data_dir / "product_features.parquet"
    product_df.to_parquet(product_path, index=False)
    print(f"    Saved {len(product_df):,} rows to {product_path.name}")
    print(f"    Columns: {list(product_df.columns)}")

    print("\n" + "=" * 60)
    print("[OK] Sample data generation complete!")
    print(f"     Output directory: {data_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()