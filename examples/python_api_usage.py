#!/usr/bin/env python
"""Example: Using Feature Store Python API.

Demonstrates programmatic access to the feature store
without using the CLI.
"""

import sys
from pathlib import Path

import pandas as pd

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.feature_store import (
    DataType,
    FeatureColumn,
    FeatureMetadata,
    FeatureSchema,
    RegistryManager,
    SchemaValidator,
)


def example_schema_definition() -> None:
    """Example: Define a feature schema programmatically."""
    print("\n" + "=" * 60)
    print("Example 1: Define Feature Schema")
    print("=" * 60)

    schema = FeatureSchema(
        name="user_behavior",
        version="1.0.0",
        description="User behavior metrics for recommendation model",
        primary_keys=["user_id"],
        event_timestamp_column="event_time",
        columns=[
            FeatureColumn(
                name="user_id",
                dtype=DataType.STRING,
                nullable=False,
                description="Unique user identifier",
            ),
            FeatureColumn(
                name="page_views",
                dtype=DataType.INT64,
                nullable=False,
                description="Total page views in session",
            ),
            FeatureColumn(
                name="time_on_site",
                dtype=DataType.FLOAT64,
                nullable=False,
                description="Session duration in minutes",
            ),
            FeatureColumn(
                name="event_time",
                dtype=DataType.DATETIME,
                nullable=False,
                description="Event timestamp",
            ),
        ],
        tags=["behavior", "realtime"],
    )

    print(f"Schema name: {schema.name}")
    print(f"Version: {schema.version}")
    print(f"Columns: {schema.column_names()}")
    print(f"Primary keys: {schema.primary_keys}")


def example_dataframe_validation() -> None:
    """Example: Validate a DataFrame against schema."""
    print("\n" + "=" * 60)
    print("Example 2: Validate DataFrame Against Schema")
    print("=" * 60)

    # Define schema
    schema = FeatureSchema(
        name="test_features",
        version="1.0.0",
        primary_keys=["id"],
        columns=[
            FeatureColumn(name="id", dtype=DataType.STRING, nullable=False),
            FeatureColumn(name="value", dtype=DataType.FLOAT64, nullable=False),
            FeatureColumn(name="label", dtype=DataType.STRING, nullable=True),
        ],
    )

    # Create test DataFrame
    df_valid = pd.DataFrame({
        "id": ["a", "b", "c"],
        "value": [1.0, 2.0, 3.0],
        "label": ["x", "y", None],
    })

    df_invalid = pd.DataFrame({
        "id": ["a", "a", "c"],  # Duplicate primary key
        "value": [1.0, 2.0, 3.0],
        "label": ["x", "y", "z"],
    })

    # Validate
    validator = SchemaValidator(strict_columns=True)

    print("\nValidating valid DataFrame:")
    result_valid = validator.validate(df_valid, schema)
    print(f"  Is valid: {result_valid.is_valid}")
    print(f"  Errors: {len(result_valid.errors)}")

    print("\nValidating invalid DataFrame (duplicate PK):")
    result_invalid = validator.validate(df_invalid, schema)
    print(f"  Is valid: {result_invalid.is_valid}")
    for error in result_invalid.errors:
        print(f"  Error: {error}")


def example_registry_operations() -> None:
    """Example: Work with the feature registry."""
    print("\n" + "=" * 60)
    print("Example 3: Registry Operations")
    print("=" * 60)

    registry_path = project_root / "features" / "registry.yaml"

    if not registry_path.exists():
        print("Registry not found. Run demo_workflow.py first.")
        return

    manager = RegistryManager(registry_path)
    manager.load()

    # List all features
    features = manager.list_all_features()
    print(f"\nRegistered features: {len(features)}")

    for feature in features:
        print(f"\n  📦 {feature.full_name}")
        print(f"     Version: {feature.schema_version}")
        print(f"     Rows: {feature.row_count:,}")
        print(f"     Size: {feature.size_bytes / 1024:.1f} KB")
        print(f"     Tags: {feature.tags}")

    # Find by tag
    if features:
        production_features = manager.find_features_by_tag("production")
        print(f"\nProduction features: {len(production_features)}")
        for f in production_features:
            print(f"  - {f.full_name}")


def example_load_feature_data() -> None:
    """Example: Load feature data for ML training."""
    print("\n" + "=" * 60)
    print("Example 4: Load Feature Data for Training")
    print("=" * 60)

    registry_path = project_root / "features" / "registry.yaml"

    if not registry_path.exists():
        print("Registry not found. Run demo_workflow.py first.")
        return

    manager = RegistryManager(registry_path)
    manager.load()

    # Get specific feature
    feature = manager.get_feature("customer/demographics")

    if feature is None:
        print("Feature 'customer/demographics' not found.")
        return

    # Load the data
    data_path = project_root / feature.file_path
    if data_path.exists():
        df = pd.read_parquet(data_path)
        print(f"\nLoaded feature: {feature.full_name}")
        print(f"Shape: {df.shape}")
        print(f"\nSample data:")
        print(df.head())
        print(f"\nData types:")
        print(df.dtypes)
    else:
        print(f"Data file not found: {data_path}")


def main() -> None:
    """Run all examples."""
    print("=" * 60)
    print("Feature Store Python API Examples")
    print("=" * 60)

    example_schema_definition()
    example_dataframe_validation()
    example_registry_operations()
    example_load_feature_data()

    print("\n" + "=" * 60)
    print("All examples completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()