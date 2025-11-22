#!/usr/bin/env python
"""Initialize a new feature store with example structure.

Creates example domain directories and schema templates.
"""

import sys
from pathlib import Path

import yaml

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def create_example_schema(domain: str, name: str, columns: list[dict]) -> dict:
    """Create an example schema structure."""
    return {
        "name": name,
        "version": "1.0.0",
        "description": f"Example {name} features for {domain} domain",
        "primary_keys": [columns[0]["name"]],
        "columns": columns,
    }


def main() -> None:
    """Initialize feature store with examples."""
    features_dir = project_root / "features"

    # Example domains and their schemas
    examples = {
        "customer": {
            "name": "demographics",
            "columns": [
                {"name": "customer_id", "dtype": "string", "nullable": False},
                {"name": "age", "dtype": "int64", "nullable": False},
                {"name": "gender", "dtype": "string", "nullable": True},
                {"name": "country", "dtype": "string", "nullable": False},
                {"name": "signup_date", "dtype": "datetime", "nullable": False},
            ],
        },
        "transaction": {
            "name": "aggregates",
            "columns": [
                {"name": "customer_id", "dtype": "string", "nullable": False},
                {"name": "total_transactions", "dtype": "int64", "nullable": False},
                {"name": "total_amount", "dtype": "float64", "nullable": False},
                {"name": "avg_transaction_value", "dtype": "float64", "nullable": False},
                {"name": "last_transaction_date", "dtype": "datetime", "nullable": True},
            ],
        },
    }

    print("Initializing Feature Store examples...\n")

    for domain, config in examples.items():
        domain_dir = features_dir / domain
        domain_dir.mkdir(parents=True, exist_ok=True)

        schema = create_example_schema(domain, config["name"], config["columns"])
        schema_path = domain_dir / "feature_schema.yaml"

        with open(schema_path, "w", encoding="utf-8") as f:
            yaml.dump(schema, f, default_flow_style=False, sort_keys=False)

        print(f"✅ Created {domain}/feature_schema.yaml")

    print("\n✅ Feature Store initialized with example schemas")
    print("\nNext steps:")
    print("  1. Add your parquet files: feature-store feature add <domain> <name> <file>")
    print("  2. Configure remote storage: feature-store remote add <name> <url>")
    print("  3. Push to remote: feature-store push")


if __name__ == "__main__":
    main()