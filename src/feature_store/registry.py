"""Registry manager for Feature Store operations.

Handles persistence and retrieval of the central feature registry.
"""

from datetime import datetime
from pathlib import Path

import yaml

from src.feature_store.models import FeatureMetadata, FeatureRegistry


class RegistryManager:
    """Manages the feature registry lifecycle.

    Responsibilities:
    - Load/save registry from/to YAML
    - Add/remove/update feature metadata
    - Query features by domain or tags
    """

    def __init__(self, registry_path: Path) -> None:
        """Initialize registry manager.

        Args:
            registry_path: Path to registry.yaml file
        """
        self._registry_path = registry_path
        self._registry: FeatureRegistry | None = None

    @property
    def registry_path(self) -> Path:
        """Get registry file path."""
        return self._registry_path

    def load(self) -> FeatureRegistry:
        """Load registry from YAML file.

        Creates empty registry if file doesn't exist.
        """
        if not self._registry_path.exists():
            self._registry = FeatureRegistry()
            return self._registry

        with open(self._registry_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

        # Convert nested dicts back to FeatureMetadata
        features: dict[str, FeatureMetadata] = {}
        for key, value in data.get("features", {}).items():
            # Convert string paths back to Path objects
            value["file_path"] = Path(value["file_path"])
            value["dvc_file_path"] = Path(value["dvc_file_path"])
            features[key] = FeatureMetadata(**value)

        self._registry = FeatureRegistry(
            version=data.get("version", "1.0.0"),
            updated_at=data.get("updated_at", datetime.utcnow()),
            features=features,
        )
        return self._registry

    def save(self, registry: FeatureRegistry | None = None) -> None:
        """Save registry to YAML file.

        Args:
            registry: Registry to save. Uses cached registry if None.
        """
        reg = registry or self._registry
        if reg is None:
            raise ValueError("No registry to save. Load or create one first.")

        # Ensure parent directory exists
        self._registry_path.parent.mkdir(parents=True, exist_ok=True)

        # Convert to serializable dict
        data = {
            "version": reg.version,
            "updated_at": reg.updated_at.isoformat(),
            "features": {},
        }

        for key, meta in reg.features.items():
            meta_dict = meta.model_dump()
            # Convert Path to string for YAML serialization
            meta_dict["file_path"] = str(meta_dict["file_path"])
            meta_dict["dvc_file_path"] = str(meta_dict["dvc_file_path"])
            meta_dict["created_at"] = meta_dict["created_at"].isoformat()
            meta_dict["updated_at"] = meta_dict["updated_at"].isoformat()
            data["features"][key] = meta_dict

        with open(self._registry_path, "w", encoding="utf-8") as f:
            yaml.dump(data, f, default_flow_style=False, sort_keys=False, allow_unicode=True)

        self._registry = reg

    def register_feature(self, metadata: FeatureMetadata) -> None:
        """Register a new feature or update existing one.

        Args:
            metadata: Feature metadata to register
        """
        if self._registry is None:
            self.load()

        self._registry = self._registry.add_feature(metadata)  # type: ignore
        self.save()

    def unregister_feature(self, full_name: str) -> None:
        """Remove feature from registry.

        Args:
            full_name: Full feature name (domain/name)
        """
        if self._registry is None:
            self.load()

        self._registry = self._registry.remove_feature(full_name)  # type: ignore
        self.save()

    def get_feature(self, full_name: str) -> FeatureMetadata | None:
        """Get feature metadata by full name.

        Args:
            full_name: Full feature name (domain/name)

        Returns:
            Feature metadata or None if not found
        """
        if self._registry is None:
            self.load()

        return self._registry.get_feature(full_name)  # type: ignore

    def list_all_features(self) -> list[FeatureMetadata]:
        """Get all registered features."""
        if self._registry is None:
            self.load()

        return list(self._registry.features.values())  # type: ignore

    def find_features_by_tag(self, tag: str) -> list[FeatureMetadata]:
        """Find features with a specific tag.

        Args:
            tag: Tag to search for

        Returns:
            List of matching feature metadata
        """
        if self._registry is None:
            self.load()

        return [f for f in self._registry.features.values() if tag in f.tags]  # type: ignore