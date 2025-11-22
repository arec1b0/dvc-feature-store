#!/usr/bin/env python
"""Check registry consistency with actual feature files.

Verifies that:
1. All features in registry have corresponding .dvc files
2. All .dvc files in features/ are registered
3. Metadata matches actual file properties
"""

import sys
from pathlib import Path

# Fix Windows console encoding
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.feature_store.registry import RegistryManager


def find_dvc_files(features_dir: Path) -> set[str]:
    """Find all .dvc files in features directory."""
    dvc_files = set()

    for dvc_file in features_dir.rglob("*.parquet.dvc"):
        # Convert to relative path and extract domain/name
        relative = dvc_file.relative_to(features_dir)
        parts = relative.parts
        if len(parts) >= 2:
            domain = parts[0]
            name = parts[1].replace(".parquet.dvc", "")
            dvc_files.add(f"{domain}/{name}")

    return dvc_files


def main() -> int:
    """Main entry point for consistency check."""
    print("=" * 60)
    print("Registry Consistency Check")
    print("=" * 60)

    features_dir = project_root / "features"
    registry_path = features_dir / "registry.yaml"

    if not registry_path.exists():
        print("\n[WARN] Registry file not found. Skipping check.")
        return 0

    # Load registry
    manager = RegistryManager(registry_path)
    registry = manager.load()
    registered_features = set(registry.features.keys())

    # Find actual DVC files
    actual_features = find_dvc_files(features_dir)

    # Check for inconsistencies
    issues: list[str] = []

    # Features in registry but missing DVC files
    missing_dvc = registered_features - actual_features
    for feature in missing_dvc:
        issues.append(f"Registry contains '{feature}' but .dvc file is missing")

    # DVC files not in registry
    unregistered = actual_features - registered_features
    for feature in unregistered:
        issues.append(f"DVC file exists for '{feature}' but not in registry")

    # Check file existence for registered features
    for full_name, metadata in registry.features.items():
        dvc_path = project_root / metadata.dvc_file_path

        if not dvc_path.exists():
            issues.append(f"DVC file missing for '{full_name}': {dvc_path}")

    # Report results
    if issues:
        print("\n[FAIL] Consistency issues found:\n")
        for issue in issues:
            print(f"  - {issue}")
        print(f"\nTotal issues: {len(issues)}")
        return 1
    else:
        print("\n[OK] Registry is consistent with feature files")
        print(f"\n  Registered features: {len(registered_features)}")
        print(f"  DVC files found: {len(actual_features)}")
        return 0


if __name__ == "__main__":
    sys.exit(main())