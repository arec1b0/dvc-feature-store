"""DVC versioning operations for feature files.

Wraps DVC CLI commands for tracking and versioning feature data.
Provides a clean Python interface for DVC operations.
"""

import hashlib
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DVCAddResult:
    """Result of dvc add operation."""

    success: bool
    dvc_file_path: Path
    file_hash: str
    message: str


@dataclass(frozen=True)
class DVCPushResult:
    """Result of dvc push operation."""

    success: bool
    files_pushed: int
    message: str


@dataclass(frozen=True)
class DVCPullResult:
    """Result of dvc pull operation."""

    success: bool
    files_pulled: int
    message: str


class DVCError(Exception):
    """Exception raised for DVC operation failures."""

    def __init__(self, command: str, return_code: int, stderr: str) -> None:
        self.command = command
        self.return_code = return_code
        self.stderr = stderr
        super().__init__(f"DVC command failed: {command}\nReturn code: {return_code}\n{stderr}")


class DVCVersioning:
    """Handles DVC versioning operations for feature files.

    Responsibilities:
    - Add files to DVC tracking
    - Push/pull files to/from remote storage
    - Check file status and hashes
    """

    def __init__(self, repo_root: Path) -> None:
        """Initialize DVC versioning.

        Args:
            repo_root: Root directory of the DVC repository
        """
        self._repo_root = repo_root
        self._verify_dvc_initialized()

    def _verify_dvc_initialized(self) -> None:
        """Verify that DVC is initialized in the repository."""
        dvc_dir = self._repo_root / ".dvc"
        if not dvc_dir.exists():
            raise DVCError(
                command="init check",
                return_code=1,
                stderr=f"DVC not initialized in {self._repo_root}. Run 'dvc init' first.",
            )

    def _run_dvc_command(
        self, args: list[str], capture_output: bool = True
    ) -> subprocess.CompletedProcess[str]:
        """Run a DVC command and return the result.

        Args:
            args: DVC command arguments (without 'dvc' prefix)
            capture_output: Whether to capture stdout/stderr

        Returns:
            CompletedProcess with command results

        Raises:
            DVCError: If command fails
        """
        cmd = ["dvc"] + args
        result = subprocess.run(
            cmd,
            cwd=self._repo_root,
            capture_output=capture_output,
            text=True,
        )

        if result.returncode != 0:
            raise DVCError(
                command=" ".join(cmd),
                return_code=result.returncode,
                stderr=result.stderr,
            )

        return result

    def add(self, file_path: Path) -> DVCAddResult:
        """Add a file to DVC tracking.

        Args:
            file_path: Path to file to track (relative to repo root)

        Returns:
            DVCAddResult with operation details
        """
        absolute_path = self._repo_root / file_path
        if not absolute_path.exists():
            raise FileNotFoundError(f"File not found: {absolute_path}")

        # Calculate file hash before adding
        file_hash = self._calculate_file_hash(absolute_path)

        # Run dvc add
        self._run_dvc_command(["add", str(file_path)])

        dvc_file_path = Path(str(file_path) + ".dvc")

        return DVCAddResult(
            success=True,
            dvc_file_path=dvc_file_path,
            file_hash=file_hash,
            message=f"Successfully added {file_path} to DVC tracking",
        )

    def push(self, file_path: Path | None = None, remote: str | None = None) -> DVCPushResult:
        """Push tracked files to remote storage.

        Args:
            file_path: Specific file to push (None for all)
            remote: Remote name to push to (None for default)

        Returns:
            DVCPushResult with operation details
        """
        args = ["push"]

        if remote:
            args.extend(["-r", remote])

        if file_path:
            dvc_file = str(file_path) + ".dvc"
            args.append(dvc_file)

        result = self._run_dvc_command(args)

        # Parse output to count pushed files
        files_pushed = self._parse_transfer_count(result.stdout)

        return DVCPushResult(
            success=True,
            files_pushed=files_pushed,
            message=result.stdout.strip() or "Push completed",
        )

    def pull(self, file_path: Path | None = None, remote: str | None = None) -> DVCPullResult:
        """Pull tracked files from remote storage.

        Args:
            file_path: Specific file to pull (None for all)
            remote: Remote name to pull from (None for default)

        Returns:
            DVCPullResult with operation details
        """
        args = ["pull"]

        if remote:
            args.extend(["-r", remote])

        if file_path:
            dvc_file = str(file_path) + ".dvc"
            args.append(dvc_file)

        result = self._run_dvc_command(args)

        files_pulled = self._parse_transfer_count(result.stdout)

        return DVCPullResult(
            success=True,
            files_pulled=files_pulled,
            message=result.stdout.strip() or "Pull completed",
        )

    def status(self, file_path: Path | None = None) -> dict[str, str]:
        """Get status of tracked files.

        Args:
            file_path: Specific file to check (None for all)

        Returns:
            Dictionary mapping file paths to their status
        """
        args = ["status"]

        if file_path:
            dvc_file = str(file_path) + ".dvc"
            args.append(dvc_file)

        result = self._run_dvc_command(args)

        # Parse status output
        status_dict: dict[str, str] = {}
        if result.stdout.strip():
            for line in result.stdout.strip().split("\n"):
                if ":" in line:
                    parts = line.split(":", 1)
                    status_dict[parts[0].strip()] = parts[1].strip()
                elif line.strip():
                    status_dict["status"] = line.strip()

        return status_dict

    def get_file_hash(self, file_path: Path) -> str | None:
        """Get the DVC hash for a tracked file.

        Args:
            file_path: Path to the tracked file

        Returns:
            MD5 hash string or None if not tracked
        """
        dvc_file = self._repo_root / (str(file_path) + ".dvc")

        if not dvc_file.exists():
            return None

        # Parse .dvc file to extract hash
        with open(dvc_file, "r", encoding="utf-8") as f:
            content = f.read()

        for line in content.split("\n"):
            if "md5:" in line:
                return line.split("md5:")[1].strip()

        return None

    def is_tracked(self, file_path: Path) -> bool:
        """Check if a file is tracked by DVC.

        Args:
            file_path: Path to check

        Returns:
            True if file is tracked by DVC
        """
        dvc_file = self._repo_root / (str(file_path) + ".dvc")
        return dvc_file.exists()

    def _calculate_file_hash(self, file_path: Path) -> str:
        """Calculate MD5 hash of a file.

        Args:
            file_path: Path to file

        Returns:
            MD5 hash string
        """
        hash_md5 = hashlib.md5()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()

    def _parse_transfer_count(self, output: str) -> int:
        """Parse DVC output to count transferred files.

        Args:
            output: DVC command stdout

        Returns:
            Number of files transferred
        """
        # DVC output varies, try to parse common patterns
        if not output:
            return 0

        # Look for patterns like "1 file pushed" or "2 files pulled"
        import re

        match = re.search(r"(\d+)\s+file", output)
        if match:
            return int(match.group(1))

        return 0