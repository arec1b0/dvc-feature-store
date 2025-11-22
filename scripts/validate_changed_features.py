#!/usr/bin/env python
"""Validate changed feature files in CI/CD pipeline.

This script is executed during pull request validation to ensure
that any modified features conform to their schemas.
"""

import subprocess
import sys
from pathlib import Path

# Fix Windows console encoding
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import yaml

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.feature_store.models import DataType, FeatureColumn, FeatureSchema
from src.feature_store.registry import RegistryManager
from src.feature_store.validator import SchemaValidator

import pandas as pd


def get_changed_feature_files() -> list[Path]:
    """Get list of changed .dvc files from git diff."""
    result = subprocess.run(
        ["git", "diff", "--name-only", "origin/main...HEAD"],
        capture_output=True,
        text=True,
    )

    changed_files = []
    for line in result.stdout.strip().split("\n"):
        if line.endswith(".parquet.dvc") and line.startswith("features/"):
            # Convert .dvc path to actual data path
            data_path = Path(line.replace(".dvc", ""))
            if data_path.exists():
                changed_files.append(data_path)

    return changed_files


def load_schema_for_feature(feature_path: Path) -> FeatureSchema | None:
    """Load schema for a feature from its domain directory."""
    schema_path = feature_path.parent / "feature_schema.yaml"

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


def validate_feature(feature_path: Path) -> tuple[bool, list[str]]:
    """Validate a single feature file.

    Returns:
        Tuple of (is_valid, list of error messages)
    """
    errors: list[str] = []

    # Check file exists and is readable
    if not feature_path.exists():
        return False, [f"Feature file not found: {feature_path}"]

    # Load data
    try:
        df = pd.read_parquet(feature_path)
    except Exception as e:
        return False, [f"Failed to read parquet file: {e}"]

    # Load schema
    schema = load_schema_for_feature(feature_path)
    if schema is None:
        # No schema = warning only, not failure
        print(f"  [WARN] No schema found for {feature_path}")
        return True, []

    # Validate against schema
    validator = SchemaValidator(strict_columns=False)
    result = validator.validate(df, schema)

    if not result.is_valid:
        for error in result.errors:
            errors.append(str(error))

    return result.is_valid, errors

def generate_report(results: dict[Path, tuple[bool, list[str]]]) -> str:
    """Generate markdown report of validation results."""
    lines = []

    passed = [p for p, (valid, _) in results.items() if valid]
    failed = [p for p, (valid, _) in results.items() if not valid]

    if passed:
        lines.append("### [OK] Passed Validations")
        lines.append("")
        for path in passed:
            lines.append(f"- `{path}`")
        lines.append("")

    if failed:
        lines.append("### [FAIL] Failed Validations")
        lines.append("")
        for path in failed:
            _, errors = results[path]
            lines.append(f"#### `{path}`")
            lines.append("")
            for error in errors:
                lines.append(f"- {error}")
            lines.append("")

    return "\n".join(lines)

def main() -> int:
    """Main entry point for validation script."""
    print("=" * 60)
    print("Feature Validation Pipeline")
    print("=" * 60)

    # Get changed files
    changed_files = get_changed_feature_files()

    if not changed_files:
        print("\nNo feature files changed. Skipping validation.")
        return 0

    print(f"\nFound {len(changed_files)} changed feature file(s):")
    for f in changed_files:
        print(f"  - {f}")

    # Validate each file
    results: dict[Path, tuple[bool, list[str]]] = {}

    print("\nValidating features...")
    for feature_path in changed_files:
        print(f"\n  Validating: {feature_path}")
        is_valid, errors = validate_feature(feature_path)
        results[feature_path] = (is_valid, errors)

        if is_valid:
            print("  [OK] Passed")
        else:
            print("  [FAIL] Failed")
            for error in errors:
                print(f"     - {error}")

    # Generate report
    report = generate_report(results)
    report_path = project_root / "validation_report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)

    # Summary
    passed_count = sum(1 for valid, _ in results.values() if valid)
    failed_count = len(results) - passed_count

    print("\n" + "=" * 60)
    print(f"Results: {passed_count} passed, {failed_count} failed")
    print("=" * 60)

    return 0 if failed_count == 0 else 1


if __name__ == "__main__":
    sys.exit(main())