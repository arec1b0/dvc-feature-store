"""Tests for RegistryManager."""

from pathlib import Path
import tempfile

import pytest

from src.feature_store.models import FeatureMetadata
from src.feature_store.registry import RegistryManager


class TestRegistryManager:
    """Tests for RegistryManager class."""

    def test_load_creates_empty_registry_if_not_exists(self) -> None:
        """Test that loading non-existent file creates empty registry."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "registry.yaml"
            manager = RegistryManager(path)

            registry = manager.load()

            assert len(registry.features) == 0

    def test_save_and_load_roundtrip(self) -> None:
        """Test that save and load preserve data."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "registry.yaml"
            manager = RegistryManager(path)

            meta = FeatureMetadata(
                domain="customer",
                name="demographics",
                file_path=Path("features/customer/demographics.parquet"),
                dvc_file_path=Path("features/customer/demographics.parquet.dvc"),
                schema_version="1.0.0",
                row_count=1000,
                tags=["production", "pii"],
            )

            manager.load()
            manager.register_feature(meta)

            # Load fresh instance
            manager2 = RegistryManager(path)
            registry = manager2.load()

            assert "customer/demographics" in registry.features
            loaded = registry.features["customer/demographics"]
            assert loaded.row_count == 1000
            assert "production" in loaded.tags

    def test_register_feature(self) -> None:
        """Test registering a feature."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "registry.yaml"
            manager = RegistryManager(path)

            meta = FeatureMetadata(
                domain="transaction",
                name="aggregates",
                file_path=Path("features/transaction/aggregates.parquet"),
                dvc_file_path=Path("features/transaction/aggregates.parquet.dvc"),
                schema_version="1.0.0",
            )

            manager.register_feature(meta)
            feature = manager.get_feature("transaction/aggregates")

            assert feature is not None
            assert feature.domain == "transaction"

    def test_unregister_feature(self) -> None:
        """Test unregistering a feature."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "registry.yaml"
            manager = RegistryManager(path)

            meta = FeatureMetadata(
                domain="customer",
                name="demographics",
                file_path=Path("features/customer/demographics.parquet"),
                dvc_file_path=Path("features/customer/demographics.parquet.dvc"),
                schema_version="1.0.0",
            )

            manager.register_feature(meta)
            manager.unregister_feature("customer/demographics")

            assert manager.get_feature("customer/demographics") is None

    def test_find_features_by_tag(self) -> None:
        """Test finding features by tag."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "registry.yaml"
            manager = RegistryManager(path)

            meta1 = FeatureMetadata(
                domain="customer",
                name="demographics",
                file_path=Path("a.parquet"),
                dvc_file_path=Path("a.parquet.dvc"),
                schema_version="1.0.0",
                tags=["production"],
            )
            meta2 = FeatureMetadata(
                domain="transaction",
                name="aggregates",
                file_path=Path("b.parquet"),
                dvc_file_path=Path("b.parquet.dvc"),
                schema_version="1.0.0",
                tags=["staging"],
            )

            manager.register_feature(meta1)
            manager.register_feature(meta2)

            production_features = manager.find_features_by_tag("production")

            assert len(production_features) == 1
            assert production_features[0].name == "demographics"