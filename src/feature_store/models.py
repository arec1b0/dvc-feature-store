"""Pydantic models for Feature Store entities.

This module defines the data contracts for features, schemas, and registry.
All models are immutable and validated at instantiation time.
"""

from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator


class DataType(str, Enum):
    """Supported feature data types."""

    INT32 = "int32"
    INT64 = "int64"
    FLOAT32 = "float32"
    FLOAT64 = "float64"
    STRING = "string"
    BOOLEAN = "boolean"
    DATETIME = "datetime"
    CATEGORY = "category"


class StorageBackend(str, Enum):
    """Supported remote storage backends."""

    S3 = "s3"
    GCS = "gs"
    AZURE = "azure"
    LOCAL = "local"


class FeatureColumn(BaseModel):
    """Schema definition for a single feature column."""

    name: str = Field(..., min_length=1, max_length=128, pattern=r"^[a-z][a-z0-9_]*$")
    dtype: DataType
    description: str = Field(default="", max_length=500)
    nullable: bool = Field(default=False)
    default_value: Any = Field(default=None)
    tags: list[str] = Field(default_factory=list)

    model_config = {"frozen": True}


class FeatureSchema(BaseModel):
    """Complete schema for a feature set.

    Defines the contract for a collection of related features
    stored together in a single file.
    """

    name: str = Field(..., min_length=1, max_length=64, pattern=r"^[a-z][a-z0-9_]*$")
    version: str = Field(..., pattern=r"^\d+\.\d+\.\d+$")
    description: str = Field(default="", max_length=1000)
    primary_keys: list[str] = Field(..., min_length=1)
    event_timestamp_column: str | None = Field(default=None)
    columns: list[FeatureColumn] = Field(..., min_length=1)
    tags: list[str] = Field(default_factory=list)

    model_config = {"frozen": True}

    @field_validator("primary_keys")
    @classmethod
    def validate_primary_keys_exist(cls, v: list[str]) -> list[str]:
        """Ensure primary keys are not empty strings."""
        for key in v:
            if not key or not key.strip():
                raise ValueError("Primary key cannot be empty")
        return v

    def get_column(self, name: str) -> FeatureColumn | None:
        """Retrieve column by name."""
        for col in self.columns:
            if col.name == name:
                return col
        return None

    def column_names(self) -> list[str]:
        """Get list of all column names."""
        return [col.name for col in self.columns]


class FeatureMetadata(BaseModel):
    """Metadata for a versioned feature set.

    Tracks lineage, ownership, and versioning information.
    """

    domain: str = Field(..., min_length=1, max_length=64, pattern=r"^[a-z][a-z0-9_]*$")
    name: str = Field(..., min_length=1, max_length=64, pattern=r"^[a-z][a-z0-9_]*$")
    file_path: Path
    dvc_file_path: Path
    schema_version: str = Field(..., pattern=r"^\d+\.\d+\.\d+$")
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    created_by: str = Field(default="unknown")
    row_count: int = Field(default=0, ge=0)
    size_bytes: int = Field(default=0, ge=0)
    dvc_hash: str = Field(default="")
    tags: list[str] = Field(default_factory=list)
    dependencies: list[str] = Field(default_factory=list)

    model_config = {"frozen": True}

    @property
    def full_name(self) -> str:
        """Return fully qualified feature name."""
        return f"{self.domain}/{self.name}"


class FeatureRegistry(BaseModel):
    """Central registry containing all feature metadata.

    Single source of truth for feature discovery and lineage.
    """

    version: str = Field(default="1.0.0", pattern=r"^\d+\.\d+\.\d+$")
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    features: dict[str, FeatureMetadata] = Field(default_factory=dict)

    def add_feature(self, metadata: FeatureMetadata) -> "FeatureRegistry":
        """Add or update feature in registry. Returns new registry instance."""
        new_features = self.features.copy()
        new_features[metadata.full_name] = metadata
        return FeatureRegistry(
            version=self.version,
            updated_at=datetime.utcnow(),
            features=new_features,
        )

    def remove_feature(self, full_name: str) -> "FeatureRegistry":
        """Remove feature from registry. Returns new registry instance."""
        if full_name not in self.features:
            raise KeyError(f"Feature '{full_name}' not found in registry")
        new_features = {k: v for k, v in self.features.items() if k != full_name}
        return FeatureRegistry(
            version=self.version,
            updated_at=datetime.utcnow(),
            features=new_features,
        )

    def get_feature(self, full_name: str) -> FeatureMetadata | None:
        """Get feature metadata by full name."""
        return self.features.get(full_name)

    def list_domains(self) -> list[str]:
        """Get list of all domains."""
        return list({f.domain for f in self.features.values()})

    def list_features_by_domain(self, domain: str) -> list[FeatureMetadata]:
        """Get all features in a domain."""
        return [f for f in self.features.values() if f.domain == domain]