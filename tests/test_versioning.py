"""Tests for DVCVersioning."""

import tempfile
from pathlib import Path
import subprocess

import pytest

from src.feature_store.versioning import DVCError, DVCVersioning


@pytest.fixture
def dvc_repo() -> Path:
    """Create a temporary DVC repository for testing."""
    with tempfile.TemporaryDirectory() as tmpdir:
        repo_path = Path(tmpdir)

        # Initialize git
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

        # Initialize DVC
        subprocess.run(["dvc", "init"], cwd=repo_path, capture_output=True)

        yield repo_path


class TestDVCVersioning:
    """Tests for DVCVersioning class."""

    def test_init_fails_without_dvc(self) -> None:
        """Test that initialization fails without DVC."""
        with tempfile.TemporaryDirectory() as tmpdir:
            with pytest.raises(DVCError) as exc_info:
                DVCVersioning(Path(tmpdir))

            assert "not initialized" in str(exc_info.value).lower()

    def test_init_succeeds_with_dvc(self, dvc_repo: Path) -> None:
        """Test that initialization succeeds with DVC."""
        versioning = DVCVersioning(dvc_repo)
        assert versioning is not None

    def test_add_file(self, dvc_repo: Path) -> None:
        """Test adding a file to DVC tracking."""
        # Create test file
        test_file = dvc_repo / "data.txt"
        test_file.write_text("test content")

        versioning = DVCVersioning(dvc_repo)
        result = versioning.add(Path("data.txt"))

        assert result.success
        assert result.dvc_file_path == Path("data.txt.dvc")
        assert (dvc_repo / "data.txt.dvc").exists()

    def test_add_nonexistent_file_fails(self, dvc_repo: Path) -> None:
        """Test that adding nonexistent file raises error."""
        versioning = DVCVersioning(dvc_repo)

        with pytest.raises(FileNotFoundError):
            versioning.add(Path("nonexistent.txt"))

    def test_is_tracked(self, dvc_repo: Path) -> None:
        """Test checking if file is tracked."""
        test_file = dvc_repo / "data.txt"
        test_file.write_text("test content")

        versioning = DVCVersioning(dvc_repo)

        assert not versioning.is_tracked(Path("data.txt"))

        versioning.add(Path("data.txt"))

        assert versioning.is_tracked(Path("data.txt"))

    def test_get_file_hash(self, dvc_repo: Path) -> None:
        """Test getting file hash from DVC."""
        test_file = dvc_repo / "data.txt"
        test_file.write_text("test content")

        versioning = DVCVersioning(dvc_repo)
        versioning.add(Path("data.txt"))

        file_hash = versioning.get_file_hash(Path("data.txt"))

        assert file_hash is not None
        assert len(file_hash) == 32  # MD5 hash length

    def test_get_hash_untracked_file(self, dvc_repo: Path) -> None:
        """Test getting hash of untracked file returns None."""
        versioning = DVCVersioning(dvc_repo)

        file_hash = versioning.get_file_hash(Path("untracked.txt"))

        assert file_hash is None