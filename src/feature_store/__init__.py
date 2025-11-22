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

# Optional MLflow integration
try:
    from src.feature_store.mlflow_integration import FeatureSet, FeatureStoreMLflow

    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False
    FeatureSet = None  # type: ignore
    FeatureStoreMLflow = None  # type: ignore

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
    # MLflow (optional)
    "MLFLOW_AVAILABLE",
    "FeatureSet",
    "FeatureStoreMLflow",
]