"""Feature Store core modules."""

from src.feature_store.models import (
    DataType,
    FeatureColumn,
    FeatureMetadata,
    FeatureRegistry,
    FeatureSchema,
    StorageBackend,
)
from src.feature_store.registry import RegistryManager
from src.feature_store.storage import StorageConfig, StorageConfigError, StorageManager
from src.feature_store.validator import (
    SchemaValidator,
    ValidationIssue,
    ValidationResult,
    ValidationSeverity,
)
from src.feature_store.versioning import (
    DVCAddResult,
    DVCError,
    DVCPullResult,
    DVCPushResult,
    DVCVersioning,
)

__all__ = [
    # Models
    "DataType",
    "FeatureColumn",
    "FeatureMetadata",
    "FeatureRegistry",
    "FeatureSchema",
    "StorageBackend",
    # Registry
    "RegistryManager",
    # Storage
    "StorageConfig",
    "StorageConfigError",
    "StorageManager",
    # Validator
    "SchemaValidator",
    "ValidationIssue",
    "ValidationResult",
    "ValidationSeverity",
    # Versioning
    "DVCAddResult",
    "DVCError",
    "DVCPullResult",
    "DVCPushResult",
    "DVCVersioning",
]