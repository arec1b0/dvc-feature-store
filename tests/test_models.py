"""Tests for Feature Store Pydantic models."""

from datetime import datetime
from pathlib import Path

import pytest

from src.feature_store.models import (
    DataType,
    FeatureColumn,
    FeatureMetadata,
    FeatureRegistry,
    FeatureSchema,
)


class TestFeatureColumn:
    """Tests for FeatureColumn model."""

    def test_valid_column_creation(self) -> None:
        """Test creating a valid feature column."""
        col = FeatureColumn(
            name="user_age",
            dtype=DataType.INT32,
            description="Age of the user",
            nullable=False,
        )
        assert col.name == "user_age"
        assert col.dtype == DataType.INT32
        assert col.nullable is False

    def test_invalid_column_name_rejected(self) -> None:
        """Test that invalid column names are rejected."""
        with pytest.raises(ValueError):
            FeatureColumn(name="Invalid-Name", dtype=DataType.STRING)

    def test_column_name_must_start_with_letter(self) -> None:
        """Test that column names must start with a letter."""
        with pytest.raises(ValueError):
            FeatureColumn(name="123_invalid", dtype=DataType.STRING)


class TestFeatureSchema:
    """Tests for FeatureSchema model."""

    def test_valid_schema_creation(self) -> None:
        """Test creating a valid feature schema."""
        schema = FeatureSchema(
            name="user_demographics",
            version="1.0.0",
            description="User demographic features",
            primary_keys=["user_id"],
            columns=[
                FeatureColumn(name="user_id", dtype=DataType.STRING),
                FeatureColumn(name="age", dtype=DataType.INT32),
            ],
        )
        assert schema.name == "user_demographics"
        assert len(schema.columns) == 2
        assert schema.column_names() == ["user_id", "age"]

    def test_schema_requires_columns(self) -> None:
        """Test that schema requires at least one column."""
        with pytest.raises(ValueError):
            FeatureSchema(
                name="empty_schema",
                version="1.0.0",
                primary_keys=["id"],
                columns=[],
            )

    def test_get_column_by_name(self) -> None:
        """Test retrieving column by name."""
        schema = FeatureSchema(
            name="test_schema",
            version="1.0.0",
            primary_keys=["id"],
            columns=[FeatureColumn(name="id", dtype=DataType.STRING)],
        )
        col = schema.get_column("id")
        assert col is not None
        assert col.name == "id"

        missing = schema.get_column("nonexistent")
        assert missing is None


class TestFeatureMetadata:
    """Tests for FeatureMetadata model."""

    def test_full_name_property(self) -> None:
        """Test full_name property format."""
        meta = FeatureMetadata(
            domain="customer",
            name="demographics",
            file_path=Path("features/customer/demographics.parquet"),
            dvc_file_path=Path("features/customer/demographics.parquet.dvc"),
            schema_version="1.0.0",
        )
        assert meta.full_name == "customer/demographics"


class TestFeatureRegistry:
    """Tests for FeatureRegistry model."""

    def test_add_feature(self) -> None:
        """Test adding feature to registry."""
        registry = FeatureRegistry()
        meta = FeatureMetadata(
            domain="customer",
            name="demographics",
            file_path=Path("features/customer/demographics.parquet"),
            dvc_file_path=Path("features/customer/demographics.parquet.dvc"),
            schema_version="1.0.0",
        )

        new_registry = registry.add_feature(meta)

        assert "customer/demographics" in new_registry.features
        assert len(new_registry.features) == 1

    def test_remove_feature(self) -> None:
        """Test removing feature from registry."""
        meta = FeatureMetadata(
            domain="customer",
            name="demographics",
            file_path=Path("features/customer/demographics.parquet"),
            dvc_file_path=Path("features/customer/demographics.parquet.dvc"),
            schema_version="1.0.0",
        )
        registry = FeatureRegistry(features={"customer/demographics": meta})

        new_registry = registry.remove_feature("customer/demographics")

        assert len(new_registry.features) == 0

    def test_remove_nonexistent_feature_raises(self) -> None:
        """Test that removing nonexistent feature raises KeyError."""
        registry = FeatureRegistry()

        with pytest.raises(KeyError):
            registry.remove_feature("nonexistent/feature")

    def test_list_domains(self) -> None:
        """Test listing unique domains."""
        meta1 = FeatureMetadata(
            domain="customer",
            name="demographics",
            file_path=Path("a.parquet"),
            dvc_file_path=Path("a.parquet.dvc"),
            schema_version="1.0.0",
        )
        meta2 = FeatureMetadata(
            domain="transaction",
            name="aggregates",
            file_path=Path("b.parquet"),
            dvc_file_path=Path("b.parquet.dvc"),
            schema_version="1.0.0",
        )
        registry = FeatureRegistry(
            features={
                "customer/demographics": meta1,
                "transaction/aggregates": meta2,
            }
        )

        domains = registry.list_domains()

        assert set(domains) == {"customer", "transaction"}