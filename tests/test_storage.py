"""Tests for StorageManager."""

import subprocess
import tempfile
from pathlib import Path

import pytest

from src.feature_store.models import StorageBackend
from src.feature_store.storage import StorageConfig, StorageConfigError, StorageManager


@pytest.fixture
def dvc_repo() -> Path:
    """Create a temporary DVC repository for testing."""
    with tempfile.TemporaryDirectory() as tmpdir:
        repo_path = Path(tmpdir)

        subprocess.run(["git", "init"], cwd=repo_path, capture_output=True)
        subprocess.run(
            ["git", "config", "user.email", "test@test.com"],
            cwd=repo_path,
            capture_output=True,
        )
        subprocess.run(
            ["git", "config", "user.name", "Test"],
            cwd=repo_path,
            capture_output=True,
        )
        subprocess.run(["dvc", "init"], cwd=repo_path, capture_output=True)

        yield repo_path


class TestStorageConfig:
    """Tests for StorageConfig class."""

    def test_to_dict_excludes_credentials(self) -> None:
        """Test that to_dict excludes sensitive credentials."""
        config = StorageConfig(
            name="test",
            backend=StorageBackend.S3,
            url="s3://bucket/path",
            access_key_id="secret",
            secret_access_key="secret",
        )

        data = config.to_dict()

        assert "access_key_id" not in data
        assert "secret_access_key" not in data

    def test_from_dict_roundtrip(self) -> None:
        """Test that from_dict can reconstruct config."""
        original = StorageConfig(
            name="test",
            backend=StorageBackend.S3,
            url="s3://bucket/path",
            is_default=True,
        )

        data = original.to_dict()
        reconstructed = StorageConfig.from_dict(data)

        assert reconstructed.name == original.name
        assert reconstructed.backend == original.backend
        assert reconstructed.url == original.url
        assert reconstructed.is_default == original.is_default


class TestStorageManager:
    """Tests for StorageManager class."""

    def test_load_empty_config(self, dvc_repo: Path) -> None:
        """Test loading non-existent config creates empty dict."""
        manager = StorageManager(dvc_repo)
        configs = manager.load_config()

        assert configs == {}

    def test_add_and_load_remote(self, dvc_repo: Path) -> None:
        """Test adding and loading a remote."""
        manager = StorageManager(dvc_repo)
        manager.load_config()

        config = StorageConfig(
            name="test-remote",
            backend=StorageBackend.LOCAL,
            url="/tmp/dvc-storage",
        )

        manager.add_remote(config)

        # Load fresh
        manager2 = StorageManager(dvc_repo)
        configs = manager2.load_config()

        assert "test-remote" in configs
        assert configs["test-remote"].url == "/tmp/dvc-storage"

    def test_add_duplicate_remote_fails(self, dvc_repo: Path) -> None:
        """Test that adding duplicate remote fails."""
        manager = StorageManager(dvc_repo)
        manager.load_config()

        config = StorageConfig(
            name="test-remote",
            backend=StorageBackend.LOCAL,
            url="/tmp/storage",
        )

        manager.add_remote(config)

        with pytest.raises(StorageConfigError):
            manager.add_remote(config)

    def test_remove_remote(self, dvc_repo: Path) -> None:
        """Test removing a remote."""
        manager = StorageManager(dvc_repo)
        manager.load_config()

        config = StorageConfig(
            name="test-remote",
            backend=StorageBackend.LOCAL,
            url="/tmp/storage",
        )

        manager.add_remote(config)
        manager.remove_remote("test-remote")

        assert manager.get_remote("test-remote") is None

    def test_remove_nonexistent_remote_fails(self, dvc_repo: Path) -> None:
        """Test that removing non-existent remote fails."""
        manager = StorageManager(dvc_repo)
        manager.load_config()

        with pytest.raises(StorageConfigError):
            manager.remove_remote("nonexistent")

    def test_set_default_remote(self, dvc_repo: Path) -> None:
        """Test setting default remote."""
        manager = StorageManager(dvc_repo)
        manager.load_config()

        config1 = StorageConfig(
            name="remote1",
            backend=StorageBackend.LOCAL,
            url="/tmp/storage1",
        )
        config2 = StorageConfig(
            name="remote2",
            backend=StorageBackend.LOCAL,
            url="/tmp/storage2",
        )

        manager.add_remote(config1, set_as_default=True)
        manager.add_remote(config2)

        assert manager.get_default_remote().name == "remote1"

        manager.set_default("remote2")

        assert manager.get_default_remote().name == "remote2"

    def test_invalid_s3_url_rejected(self, dvc_repo: Path) -> None:
        """Test that invalid S3 URL is rejected."""
        manager = StorageManager(dvc_repo)
        manager.load_config()

        config = StorageConfig(
            name="invalid",
            backend=StorageBackend.S3,
            url="/local/path",  # Invalid for S3
        )

        with pytest.raises(StorageConfigError):
            manager.add_remote(config)

    def test_list_remotes(self, dvc_repo: Path) -> None:
        """Test listing all remotes."""
        manager = StorageManager(dvc_repo)
        manager.load_config()

        config1 = StorageConfig(
            name="remote1",
            backend=StorageBackend.LOCAL,
            url="/tmp/storage1",
        )
        config2 = StorageConfig(
            name="remote2",
            backend=StorageBackend.LOCAL,
            url="/tmp/storage2",
        )

        manager.add_remote(config1)
        manager.add_remote(config2)

        remotes = manager.list_remotes()

        assert len(remotes) == 2
        names = {r.name for r in remotes}
        assert names == {"remote1", "remote2"}