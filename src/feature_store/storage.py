"""Remote storage configuration and operations.

Manages DVC remote storage backends (S3, GCS, Azure, Local).
Handles configuration persistence and validation.
"""

import subprocess
from dataclasses import dataclass
from pathlib import Path

import yaml

from src.feature_store.models import StorageBackend


@dataclass(frozen=True)
class StorageConfig:
    """Configuration for a remote storage backend."""

    name: str
    backend: StorageBackend
    url: str
    is_default: bool = False

    # Optional credentials (not persisted to config file)
    access_key_id: str | None = None
    secret_access_key: str | None = None

    def to_dict(self) -> dict[str, str | bool]:
        """Convert to dictionary for serialization (excludes credentials)."""
        return {
            "name": self.name,
            "backend": self.backend.value,
            "url": self.url,
            "is_default": self.is_default,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "StorageConfig":
        """Create StorageConfig from dictionary."""
        return cls(
            name=data["name"],
            backend=StorageBackend(data["backend"]),
            url=data["url"],
            is_default=data.get("is_default", False),
        )


class StorageConfigError(Exception):
    """Exception raised for storage configuration errors."""

    pass


class StorageManager:
    """Manages remote storage configuration for DVC.

    Responsibilities:
    - Configure DVC remotes
    - Validate storage URLs
    - Persist storage configuration
    """

    def __init__(self, repo_root: Path, config_path: Path | None = None) -> None:
        """Initialize storage manager.

        Args:
            repo_root: Root directory of the DVC repository
            config_path: Path to storage config file (default: configs/storage_config.yaml)
        """
        self._repo_root = repo_root
        self._config_path = config_path or repo_root / "configs" / "storage_config.yaml"
        self._configs: dict[str, StorageConfig] = {}

    def load_config(self) -> dict[str, StorageConfig]:
        """Load storage configuration from YAML file."""
        if not self._config_path.exists():
            self._configs = {}
            return self._configs

        with open(self._config_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

        self._configs = {}
        for name, config_data in data.get("remotes", {}).items():
            config_data["name"] = name
            self._configs[name] = StorageConfig.from_dict(config_data)

        return self._configs

    def save_config(self) -> None:
        """Save storage configuration to YAML file."""
        self._config_path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "remotes": {
                name: {k: v for k, v in config.to_dict().items() if k != "name"}
                for name, config in self._configs.items()
            }
        }

        with open(self._config_path, "w", encoding="utf-8") as f:
            yaml.dump(data, f, default_flow_style=False, sort_keys=False)

    def add_remote(self, config: StorageConfig, set_as_default: bool = False) -> None:
        """Add a new remote storage configuration.

        Args:
            config: Storage configuration to add
            set_as_default: Whether to set this remote as default

        Raises:
            StorageConfigError: If remote already exists or URL is invalid
        """
        if config.name in self._configs:
            raise StorageConfigError(f"Remote '{config.name}' already exists")

        self._validate_url(config.backend, config.url)

        # Configure DVC remote
        self._run_dvc_config(["remote", "add", config.name, config.url])

        if set_as_default or config.is_default:
            self._run_dvc_config(["remote", "default", config.name])
            # Update existing configs to not be default
            self._configs = {
                name: StorageConfig(
                    name=c.name,
                    backend=c.backend,
                    url=c.url,
                    is_default=False,
                )
                for name, c in self._configs.items()
            }
            config = StorageConfig(
                name=config.name,
                backend=config.backend,
                url=config.url,
                is_default=True,
            )

        self._configs[config.name] = config
        self.save_config()

    def remove_remote(self, name: str) -> None:
        """Remove a remote storage configuration.

        Args:
            name: Name of remote to remove

        Raises:
            StorageConfigError: If remote doesn't exist
        """
        if name not in self._configs:
            raise StorageConfigError(f"Remote '{name}' not found")

        self._run_dvc_config(["remote", "remove", name])

        del self._configs[name]
        self.save_config()

    def set_default(self, name: str) -> None:
        """Set a remote as the default.

        Args:
            name: Name of remote to set as default

        Raises:
            StorageConfigError: If remote doesn't exist
        """
        if name not in self._configs:
            raise StorageConfigError(f"Remote '{name}' not found")

        self._run_dvc_config(["remote", "default", name])

        # Update configs
        self._configs = {
            n: StorageConfig(
                name=c.name,
                backend=c.backend,
                url=c.url,
                is_default=(n == name),
            )
            for n, c in self._configs.items()
        }
        self.save_config()

    def get_remote(self, name: str) -> StorageConfig | None:
        """Get remote configuration by name."""
        return self._configs.get(name)

    def get_default_remote(self) -> StorageConfig | None:
        """Get the default remote configuration."""
        for config in self._configs.values():
            if config.is_default:
                return config
        return None

    def list_remotes(self) -> list[StorageConfig]:
        """List all configured remotes."""
        return list(self._configs.values())

    def _validate_url(self, backend: StorageBackend, url: str) -> None:
        """Validate storage URL format.

        Raises:
            StorageConfigError: If URL is invalid for the backend
        """
        prefixes = {
            StorageBackend.S3: "s3://",
            StorageBackend.GCS: "gs://",
            StorageBackend.AZURE: "azure://",
            StorageBackend.LOCAL: "",  # Local paths don't have prefix
        }

        expected_prefix = prefixes[backend]

        if backend == StorageBackend.LOCAL:
            # Local paths should be valid directory paths
            if not url or url.startswith(("s3://", "gs://", "azure://")):
                raise StorageConfigError(
                    f"Invalid local path: {url}. Expected a filesystem path."
                )
        else:
            if not url.startswith(expected_prefix):
                raise StorageConfigError(
                    f"Invalid URL for {backend.value}: {url}. Expected prefix: {expected_prefix}"
                )

    def _run_dvc_config(self, args: list[str]) -> subprocess.CompletedProcess[str]:
        """Run a DVC config command."""
        cmd = ["dvc", "config"] if args[0] != "remote" else ["dvc"] + args
        if args[0] == "remote":
            cmd = ["dvc"] + args

        result = subprocess.run(
            cmd,
            cwd=self._repo_root,
            capture_output=True,
            text=True,
        )

        if result.returncode != 0:
            raise StorageConfigError(f"DVC command failed: {result.stderr}")

        return result