"""Tests for MLflow integration."""

import tempfile
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.feature_store.models import FeatureMetadata
from src.feature_store.mlflow_integration import FeatureSet, FeatureStoreMLflow


class TestFeatureSet:
    """Tests for FeatureSet dataclass."""

    def test_feature_names_property(self) -> None:
        """Test feature_names returns correct list."""
        meta1 = FeatureMetadata(
            domain="customer",
            name="demographics",
            file_path=Path("a.parquet"),
            dvc_file_path=Path("a.parquet.dvc"),
            schema_version="1.0.0",
            dvc_hash="abc123",
        )
        meta2 = FeatureMetadata(
            domain="transaction",
            name="aggregates",
            file_path=Path("b.parquet"),
            dvc_file_path=Path("b.parquet.dvc"),
            schema_version="1.0.0",
            dvc_hash="def456",
        )

        feature_set = FeatureSet(
            features=(meta1, meta2),
            combined_hash="combined123",
            created_at=datetime.utcnow(),
        )

        assert feature_set.feature_names == ["customer/demographics", "transaction/aggregates"]

    def test_to_dict(self) -> None:
        """Test to_dict serialization."""
        meta = FeatureMetadata(
            domain="customer",
            name="demographics",
            file_path=Path("a.parquet"),
            dvc_file_path=Path("a.parquet.dvc"),
            schema_version="1.0.0",
            dvc_hash="abc123",
        )

        feature_set = FeatureSet(
            features=(meta,),
            combined_hash="combined123",
            created_at=datetime(2024, 1, 1, 12, 0, 0),
        )

        result = feature_set.to_dict()

        assert result["feature_names"] == ["customer/demographics"]
        assert result["feature_versions"] == {"customer/demographics": "1.0.0"}
        assert result["feature_hashes"] == {"customer/demographics": "abc123"}
        assert result["combined_hash"] == "combined123"


class TestFeatureStoreMLflow:
    """Tests for FeatureStoreMLflow class."""

    @pytest.fixture
    def mock_registry(self, tmp_path: Path) -> Path:
        """Create a mock registry file."""
        import yaml

        registry_path = tmp_path / "features" / "registry.yaml"
        registry_path.parent.mkdir(parents=True)

        registry_data = {
            "version": "1.0.0",
            "updated_at": "2024-01-01T00:00:00",
            "features": {
                "customer/demographics": {
                    "domain": "customer",
                    "name": "demographics",
                    "file_path": "features/customer/demographics.parquet",
                    "dvc_file_path": "features/customer/demographics.parquet.dvc",
                    "schema_version": "1.0.0",
                    "created_at": "2024-01-01T00:00:00",
                    "updated_at": "2024-01-01T00:00:00",
                    "row_count": 100,
                    "size_bytes": 1000,
                    "dvc_hash": "abc123",
                    "tags": [],
                    "dependencies": [],
                }
            },
        }

        with open(registry_path, "w") as f:
            yaml.dump(registry_data, f)

        # Create mock parquet file
        data_path = tmp_path / "features" / "customer" / "demographics.parquet"
        data_path.parent.mkdir(parents=True)

        df = pd.DataFrame({
            "customer_id": ["a", "b", "c"],
            "age": [25, 30, 35],
        })
        df.to_parquet(data_path)

        return registry_path

    def test_init(self, mock_registry: Path) -> None:
        """Test initialization."""
        fs = FeatureStoreMLflow(registry_path=mock_registry)
        assert fs is not None

    def test_load_feature_not_found(self, mock_registry: Path) -> None:
        """Test loading non-existent feature raises error."""
        fs = FeatureStoreMLflow(registry_path=mock_registry)

        with pytest.raises(ValueError, match="not found"):
            fs.load_feature("nonexistent/feature", validate=False, log_to_mlflow=False)

    def test_load_feature_success(self, mock_registry: Path) -> None:
        """Test successful feature loading."""
        fs = FeatureStoreMLflow(registry_path=mock_registry)

        df = fs.load_feature(
            "customer/demographics",
            validate=False,
            log_to_mlflow=False,
        )

        assert isinstance(df, pd.DataFrame)
        assert len(df) == 3
        assert "customer_id" in df.columns

    def test_create_feature_set(self, mock_registry: Path) -> None:
        """Test feature set creation."""
        fs = FeatureStoreMLflow(registry_path=mock_registry)

        meta = FeatureMetadata(
            domain="customer",
            name="demographics",
            file_path=Path("a.parquet"),
            dvc_file_path=Path("a.parquet.dvc"),
            schema_version="1.0.0",
            dvc_hash="abc123",
        )

        feature_set = fs._create_feature_set([meta])

        assert len(feature_set.features) == 1
        assert feature_set.combined_hash is not None