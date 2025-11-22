"""MLflow integration for Feature Store.

Provides seamless integration between DVC Feature Store and MLflow:
- Log feature metadata as MLflow run parameters
- Track feature versions used in experiments
- Create feature lineage for model reproducibility
- Register models with feature dependencies
"""

import hashlib
import json
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
from mlflow.entities import RunStatus
from mlflow.tracking import MlflowClient

from src.feature_store.models import FeatureMetadata, FeatureSchema
from src.feature_store.registry import RegistryManager
from src.feature_store.validator import SchemaValidator

# Fix Windows console encoding
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


@dataclass(frozen=True)
class FeatureSet:
    """Collection of features used in an experiment."""

    features: tuple[FeatureMetadata, ...]
    combined_hash: str
    created_at: datetime

    @property
    def feature_names(self) -> list[str]:
        """Get list of feature full names."""
        return [f.full_name for f in self.features]

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for MLflow logging."""
        return {
            "feature_names": self.feature_names,
            "feature_versions": {f.full_name: f.schema_version for f in self.features},
            "feature_hashes": {f.full_name: f.dvc_hash for f in self.features},
            "combined_hash": self.combined_hash,
            "created_at": self.created_at.isoformat(),
        }


class FeatureStoreMLflow:
    """Integration layer between Feature Store and MLflow.

    Responsibilities:
    - Load features and log metadata to MLflow
    - Track feature versions in experiments
    - Ensure reproducibility through feature lineage
    - Validate features before training
    """

    def __init__(
        self,
        registry_path: Path,
        mlflow_tracking_uri: str | None = None,
        experiment_name: str | None = None,
    ) -> None:
        """Initialize MLflow integration.

        Args:
            registry_path: Path to feature registry YAML
            mlflow_tracking_uri: MLflow tracking server URI (default: local)
            experiment_name: Default experiment name
        """
        self._registry_path = registry_path
        self._repo_root = registry_path.parent.parent
        self._registry_manager = RegistryManager(registry_path)
        self._registry_manager.load()
        self._validator = SchemaValidator(strict_columns=False)

        if mlflow_tracking_uri:
            mlflow.set_tracking_uri(mlflow_tracking_uri)

        if experiment_name:
            mlflow.set_experiment(experiment_name)

        self._client = MlflowClient()

    def load_features(
        self,
        feature_names: list[str],
        validate: bool = True,
        log_to_mlflow: bool = True,
    ) -> dict[str, pd.DataFrame]:
        """Load multiple features and optionally log to MLflow.

        Args:
            feature_names: List of feature full names (domain/name)
            validate: Whether to validate features against schemas
            log_to_mlflow: Whether to log feature metadata to active run

        Returns:
            Dictionary mapping feature names to DataFrames

        Raises:
            ValueError: If feature not found or validation fails
        """
        features: dict[str, pd.DataFrame] = {}
        metadata_list: list[FeatureMetadata] = []

        for name in feature_names:
            metadata = self._registry_manager.get_feature(name)
            if metadata is None:
                raise ValueError(f"Feature '{name}' not found in registry")

            # Load data
            data_path = self._repo_root / metadata.file_path
            if not data_path.exists():
                raise FileNotFoundError(f"Feature data not found: {data_path}")

            df = pd.read_parquet(data_path)
            features[name] = df
            metadata_list.append(metadata)

            # Validate if requested
            if validate:
                schema = self._load_schema(metadata)
                if schema:
                    result = self._validator.validate(df, schema)
                    if not result.is_valid:
                        errors = "; ".join(str(e) for e in result.errors)
                        raise ValueError(f"Validation failed for '{name}': {errors}")

        # Log to MLflow if active run exists and logging requested
        if log_to_mlflow and mlflow.active_run():
            feature_set = self._create_feature_set(metadata_list)
            self._log_feature_set(feature_set)

        return features

    def load_feature(
        self,
        feature_name: str,
        validate: bool = True,
        log_to_mlflow: bool = True,
    ) -> pd.DataFrame:
        """Load a single feature.

        Args:
            feature_name: Feature full name (domain/name)
            validate: Whether to validate against schema
            log_to_mlflow: Whether to log to MLflow

        Returns:
            Feature DataFrame
        """
        result = self.load_features([feature_name], validate, log_to_mlflow)
        return result[feature_name]

    def create_training_dataset(
        self,
        feature_names: list[str],
        join_keys: list[str],
        validate: bool = True,
    ) -> pd.DataFrame:
        """Create a training dataset by joining multiple features.

        Args:
            feature_names: List of feature full names to join
            join_keys: Columns to join on
            validate: Whether to validate features

        Returns:
            Joined DataFrame with all features
        """
        features = self.load_features(feature_names, validate=validate, log_to_mlflow=True)

        if len(features) == 0:
            raise ValueError("No features to join")

        if len(features) == 1:
            return list(features.values())[0]

        # Join all features
        result_df: pd.DataFrame | None = None

        for name, df in features.items():
            if result_df is None:
                result_df = df
            else:
                # Determine which join keys exist in both DataFrames
                common_keys = [k for k in join_keys if k in df.columns and k in result_df.columns]
                if not common_keys:
                    raise ValueError(f"No common join keys between features")

                # Avoid duplicate columns (except join keys)
                suffix = f"_{name.replace('/', '_')}"
                result_df = result_df.merge(df, on=common_keys, how="inner", suffixes=("", suffix))

        return result_df  # type: ignore

    def start_run(
        self,
        run_name: str | None = None,
        tags: dict[str, str] | None = None,
        description: str | None = None,
    ) -> mlflow.ActiveRun:
        """Start an MLflow run with feature store context.

        Args:
            run_name: Optional run name
            tags: Optional tags to add
            description: Optional run description

        Returns:
            Active MLflow run context
        """
        all_tags = {"feature_store": "dvc", "feature_store_version": "0.1.0"}
        if tags:
            all_tags.update(tags)

        return mlflow.start_run(run_name=run_name, tags=all_tags, description=description)

    def log_model_with_features(
        self,
        model: Any,
        artifact_path: str,
        feature_names: list[str],
        registered_model_name: str | None = None,
        **kwargs: Any,
    ) -> None:
        """Log a model with its feature dependencies.

        Args:
            model: Model to log (sklearn, pytorch, etc.)
            artifact_path: Path in artifacts to store model
            feature_names: Features used to train the model
            registered_model_name: Optional model registry name
            **kwargs: Additional arguments for mlflow.sklearn.log_model
        """
        # Get feature metadata
        metadata_list = []
        for name in feature_names:
            metadata = self._registry_manager.get_feature(name)
            if metadata:
                metadata_list.append(metadata)

        feature_set = self._create_feature_set(metadata_list)

        # Log feature dependencies as artifact
        feature_deps = {
            "features": feature_set.to_dict(),
            "logged_at": datetime.utcnow().isoformat(),
        }

        # Save feature dependencies to temp file and log
        import tempfile

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(feature_deps, f, indent=2)
            temp_path = f.name

        mlflow.log_artifact(temp_path, "feature_dependencies")

        # Log the model
        mlflow.sklearn.log_model(
            model,
            artifact_path,
            registered_model_name=registered_model_name,
            **kwargs,
        )

        # Add feature info to model tags if registering
        if registered_model_name:
            # Get latest version
            latest_versions = self._client.get_latest_versions(registered_model_name)
            if latest_versions:
                version = latest_versions[0].version
                self._client.set_model_version_tag(
                    registered_model_name,
                    version,
                    "feature_hash",
                    feature_set.combined_hash,
                )
                self._client.set_model_version_tag(
                    registered_model_name,
                    version,
                    "feature_count",
                    str(len(feature_names)),
                )

    def get_feature_lineage(self, run_id: str) -> dict[str, Any] | None:
        """Get feature lineage for a specific run.

        Args:
            run_id: MLflow run ID

        Returns:
            Feature lineage dictionary or None
        """
        try:
            run = self._client.get_run(run_id)

            # Get feature parameters
            params = run.data.params
            feature_params = {k: v for k, v in params.items() if k.startswith("feature.")}

            # Try to load feature dependencies artifact
            artifacts_path = Path(run.info.artifact_uri.replace("file://", ""))
            deps_path = artifacts_path / "feature_dependencies" / "feature_dependencies.json"

            if deps_path.exists():
                with open(deps_path, "r") as f:
                    return json.load(f)

            return {"params": feature_params} if feature_params else None

        except Exception:
            return None

    def compare_feature_versions(
        self,
        run_id_1: str,
        run_id_2: str,
    ) -> dict[str, Any]:
        """Compare feature versions between two runs.

        Args:
            run_id_1: First run ID
            run_id_2: Second run ID

        Returns:
            Comparison dictionary
        """
        lineage_1 = self.get_feature_lineage(run_id_1)
        lineage_2 = self.get_feature_lineage(run_id_2)

        if not lineage_1 or not lineage_2:
            return {"error": "Could not retrieve feature lineage for one or both runs"}

        features_1 = lineage_1.get("features", {})
        features_2 = lineage_2.get("features", {})

        versions_1 = features_1.get("feature_versions", {})
        versions_2 = features_2.get("feature_versions", {})

        hashes_1 = features_1.get("feature_hashes", {})
        hashes_2 = features_2.get("feature_hashes", {})

        all_features = set(versions_1.keys()) | set(versions_2.keys())

        differences = []
        for feature in all_features:
            v1 = versions_1.get(feature)
            v2 = versions_2.get(feature)
            h1 = hashes_1.get(feature)
            h2 = hashes_2.get(feature)

            if v1 != v2 or h1 != h2:
                differences.append({
                    "feature": feature,
                    "run_1_version": v1,
                    "run_2_version": v2,
                    "run_1_hash": h1,
                    "run_2_hash": h2,
                    "version_changed": v1 != v2,
                    "data_changed": h1 != h2,
                })

        return {
            "run_id_1": run_id_1,
            "run_id_2": run_id_2,
            "same_features": len(differences) == 0,
            "differences": differences,
        }

    def _load_schema(self, metadata: FeatureMetadata) -> FeatureSchema | None:
        """Load schema for a feature."""
        from src.feature_store.models import DataType, FeatureColumn

        import yaml

        schema_path = self._repo_root / "features" / metadata.domain / "feature_schema.yaml"

        if not schema_path.exists():
            return None

        with open(schema_path, "r", encoding="utf-8") as f:
            schema_data = yaml.safe_load(f)

        columns = [
            FeatureColumn(
                name=col["name"],
                dtype=DataType(col["dtype"]),
                description=col.get("description", ""),
                nullable=col.get("nullable", False),
            )
            for col in schema_data["columns"]
        ]

        return FeatureSchema(
            name=schema_data["name"],
            version=schema_data.get("version", "1.0.0"),
            description=schema_data.get("description", ""),
            primary_keys=schema_data["primary_keys"],
            event_timestamp_column=schema_data.get("event_timestamp_column"),
            columns=columns,
        )

    def _create_feature_set(self, metadata_list: list[FeatureMetadata]) -> FeatureSet:
        """Create a FeatureSet from metadata list."""
        # Create combined hash from all feature hashes
        combined = "".join(sorted(m.dvc_hash for m in metadata_list if m.dvc_hash))
        combined_hash = hashlib.md5(combined.encode()).hexdigest()

        return FeatureSet(
            features=tuple(metadata_list),
            combined_hash=combined_hash,
            created_at=datetime.utcnow(),
        )

    def _log_feature_set(self, feature_set: FeatureSet) -> None:
        """Log feature set to current MLflow run."""
        # Log individual feature parameters
        for feature in feature_set.features:
            prefix = f"feature.{feature.full_name.replace('/', '.')}"
            mlflow.log_param(f"{prefix}.version", feature.schema_version)
            mlflow.log_param(f"{prefix}.rows", feature.row_count)
            if feature.dvc_hash:
                mlflow.log_param(f"{prefix}.hash", feature.dvc_hash[:8])

        # Log combined metrics
        mlflow.log_param("features.count", len(feature_set.features))
        mlflow.log_param("features.combined_hash", feature_set.combined_hash[:8])

        # Log feature names as tag
        mlflow.set_tag("features.names", ",".join(feature_set.feature_names))