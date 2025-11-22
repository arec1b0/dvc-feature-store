#!/usr/bin/env python
"""Migration utilities for Feature Store.

Provides tools for:
- Migrating features between versions
- Updating schemas
- Re-registering features after schema changes
"""

import sys
from pathlib import Path

# Fix Windows console encoding
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import click
import pandas as pd
import yaml

from src.feature_store.registry import RegistryManager
from src.feature_store.models import FeatureMetadata


@click.group()
def cli() -> None:
    """Feature Store migration utilities."""
    pass


@cli.command()
@click.argument("domain")
@click.argument("name")
@click.argument("new_version")
def bump_version(domain: str, name: str, new_version: str) -> None:
    """Bump schema version for a feature.

    DOMAIN: Feature domain
    NAME: Feature name
    NEW_VERSION: New semantic version (e.g., 1.1.0)
    """
    features_dir = project_root / "features"
    registry_path = features_dir / "registry.yaml"
    schema_path = features_dir / domain / "feature_schema.yaml"

    if not schema_path.exists():
        print(f"[FAIL] Schema not found: {schema_path}")
        return

    # Update schema file
    with open(schema_path, "r", encoding="utf-8") as f:
        schema_data = yaml.safe_load(f)

    old_version = schema_data.get("version", "0.0.0")
    schema_data["version"] = new_version

    with open(schema_path, "w", encoding="utf-8") as f:
        yaml.dump(schema_data, f, default_flow_style=False, sort_keys=False)

    print(f"[OK] Updated schema version: {old_version} -> {new_version}")

    # Update registry
    manager = RegistryManager(registry_path)
    manager.load()
    full_name = f"{domain}/{name}"
    feature = manager.get_feature(full_name)

    if feature:
        updated = FeatureMetadata(
            domain=feature.domain,
            name=feature.name,
            file_path=feature.file_path,
            dvc_file_path=feature.dvc_file_path,
            schema_version=new_version,
            created_at=feature.created_at,
            updated_at=feature.updated_at,
            row_count=feature.row_count,
            size_bytes=feature.size_bytes,
            dvc_hash=feature.dvc_hash,
            tags=list(feature.tags),
            dependencies=list(feature.dependencies),
        )
        manager.register_feature(updated)
        print(f"[OK] Updated registry for {full_name}")


@cli.command()
def list_versions() -> None:
    """List all features with their schema versions."""
    features_dir = project_root / "features"
    registry_path = features_dir / "registry.yaml"

    manager = RegistryManager(registry_path)
    manager.load()
    features = manager.list_all_features()

    if not features:
        print("No features registered.")
        return

    print("\nFeature Versions:")
    print("-" * 50)
    for f in sorted(features, key=lambda x: x.full_name):
        print(f"  {f.full_name}: v{f.schema_version}")


@cli.command()
@click.argument("domain")
@click.argument("name")
def refresh_metadata(domain: str, name: str) -> None:
    """Refresh metadata for a feature from actual file.

    DOMAIN: Feature domain
    NAME: Feature name
    """
    features_dir = project_root / "features"
    registry_path = features_dir / "registry.yaml"
    data_path = features_dir / domain / f"{name}.parquet"

    if not data_path.exists():
        print(f"[FAIL] Data file not found: {data_path}")
        return

    manager = RegistryManager(registry_path)
    manager.load()
    full_name = f"{domain}/{name}"
    feature = manager.get_feature(full_name)

    if not feature:
        print(f"[FAIL] Feature not registered: {full_name}")
        return

    # Read actual file stats
    df = pd.read_parquet(data_path)
    row_count = len(df)
    size_bytes = data_path.stat().st_size

    from datetime import datetime

    updated = FeatureMetadata(
        domain=feature.domain,
        name=feature.name,
        file_path=feature.file_path,
        dvc_file_path=feature.dvc_file_path,
        schema_version=feature.schema_version,
        created_at=feature.created_at,
        updated_at=datetime.utcnow(),
        row_count=row_count,
        size_bytes=size_bytes,
        dvc_hash=feature.dvc_hash,
        tags=list(feature.tags),
        dependencies=list(feature.dependencies),
    )

    manager.register_feature(updated)
    print(f"[OK] Refreshed metadata for {full_name}")
    print(f"     Rows: {row_count:,}")
    print(f"     Size: {size_bytes / 1024:.1f} KB")


if __name__ == "__main__":
    cli()