"""Command-line interface for Feature Store operations.

Provides commands for:
- Initializing feature store
- Adding/removing features
- Validating feature schemas
- Managing remote storage
- Pushing/pulling features
"""

import sys

# Fix Windows console encoding
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from datetime import datetime
from pathlib import Path

import click
import pandas as pd
import yaml
from rich.console import Console
from rich.table import Table

from src.feature_store.models import (
    DataType,
    FeatureColumn,
    FeatureMetadata,
    FeatureSchema,
    StorageBackend,
)
from src.feature_store.registry import RegistryManager
from src.feature_store.storage import StorageConfig, StorageManager
from src.feature_store.validator import SchemaValidator
from src.feature_store.versioning import DVCVersioning

console = Console()


def get_repo_root() -> Path:
    """Get the repository root directory."""
    return Path.cwd()


@click.group()
@click.version_option(version="0.1.0")
def main() -> None:
    """DVC-based Feature Store CLI.

    Centralized feature versioning and sharing for ML teams.
    """
    pass


@main.command()
@click.option(
    "--remote-name",
    default="storage",
    help="Name for the default remote storage",
)
@click.option(
    "--remote-url",
    default=None,
    help="URL for remote storage (e.g., s3://bucket/path)",
)
def init(remote_name: str, remote_url: str | None) -> None:
    """Initialize a new feature store in the current directory."""
    repo_root = get_repo_root()

    # Check if already initialized
    registry_path = repo_root / "features" / "registry.yaml"
    if registry_path.exists():
        console.print("[yellow]Feature store already initialized.[/yellow]")
        return

    # Create directory structure
    directories = [
        "features",
        "configs",
        "scripts",
        "docs",
    ]

    for dir_name in directories:
        (repo_root / dir_name).mkdir(parents=True, exist_ok=True)
        console.print(f"[green]Created directory:[/green] {dir_name}/")

    # Initialize registry
    manager = RegistryManager(registry_path)
    manager.load()
    manager.save()
    console.print("[green]Created feature registry:[/green] features/registry.yaml")

    # Configure remote if provided
    if remote_url:
        storage_manager = StorageManager(repo_root)
        storage_manager.load_config()

        # Detect backend from URL
        if remote_url.startswith("s3://"):
            backend = StorageBackend.S3
        elif remote_url.startswith("gs://"):
            backend = StorageBackend.GCS
        elif remote_url.startswith("azure://"):
            backend = StorageBackend.AZURE
        else:
            backend = StorageBackend.LOCAL

        config = StorageConfig(
            name=remote_name,
            backend=backend,
            url=remote_url,
            is_default=True,
        )

        storage_manager.add_remote(config, set_as_default=True)
        console.print(f"[green]Configured remote storage:[/green] {remote_name} -> {remote_url}")

    console.print("\n[bold green]Feature store initialized successfully![/bold green]")


@main.group()
def feature() -> None:
    """Feature management commands."""
    pass


@feature.command("add")
@click.argument("domain")
@click.argument("name")
@click.argument("file_path", type=click.Path(exists=True))
@click.option("--schema", "schema_path", type=click.Path(exists=True), help="Path to schema YAML")
@click.option("--version", "schema_version", default="1.0.0", help="Schema version")
@click.option("--tag", "tags", multiple=True, help="Tags for the feature")
def feature_add(
    domain: str,
    name: str,
    file_path: str,
    schema_path: str | None,
    schema_version: str,
    tags: tuple[str, ...],
) -> None:
    """Add a new feature to the store.

    DOMAIN: Feature domain (e.g., customer, transaction)
    NAME: Feature name (e.g., demographics, aggregates)
    FILE_PATH: Path to the parquet file
    """
    repo_root = get_repo_root()
    source_path = Path(file_path)

    # Validate file extension
    if source_path.suffix != ".parquet":
        console.print("[red]Error: Only .parquet files are supported[/red]")
        raise SystemExit(1)

    # Create domain directory if needed
    domain_dir = repo_root / "features" / domain
    domain_dir.mkdir(parents=True, exist_ok=True)

    # Target path
    target_path = domain_dir / f"{name}.parquet"
    relative_target = target_path.relative_to(repo_root)

    # Copy file to feature store
    if source_path != target_path:
        import shutil

        shutil.copy2(source_path, target_path)
        console.print(f"[green]Copied file to:[/green] {relative_target}")

    # Load and validate schema if provided
    if schema_path:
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

        schema = FeatureSchema(
            name=schema_data["name"],
            version=schema_data.get("version", schema_version),
            description=schema_data.get("description", ""),
            primary_keys=schema_data["primary_keys"],
            event_timestamp_column=schema_data.get("event_timestamp_column"),
            columns=columns,
        )

        # Validate data against schema
        df = pd.read_parquet(target_path)
        validator = SchemaValidator(strict_columns=False)
        result = validator.validate(df, schema)

        if not result.is_valid:
            console.print("[red]Schema validation failed:[/red]")
            for error in result.errors:
                console.print(f"  [red]✗[/red] {error}")
            raise SystemExit(1)

        if result.warnings:
            console.print("[yellow]Validation warnings:[/yellow]")
            for warning in result.warnings:
                console.print(f"  [yellow]![/yellow] {warning}")

        # Save schema file
        schema_file = domain_dir / "feature_schema.yaml"
        with open(schema_file, "w", encoding="utf-8") as f:
            yaml.dump(schema_data, f, default_flow_style=False)
        console.print(f"[green]Saved schema:[/green] {schema_file.relative_to(repo_root)}")

    # Add to DVC
    versioning = DVCVersioning(repo_root)
    dvc_result = versioning.add(relative_target)
    console.print(f"[green]Added to DVC:[/green] {dvc_result.dvc_file_path}")

    # Get file stats
    df = pd.read_parquet(target_path)
    row_count = len(df)
    size_bytes = target_path.stat().st_size

    # Register in registry
    metadata = FeatureMetadata(
        domain=domain,
        name=name,
        file_path=relative_target,
        dvc_file_path=dvc_result.dvc_file_path,
        schema_version=schema_version,
        created_at=datetime.utcnow(),
        updated_at=datetime.utcnow(),
        row_count=row_count,
        size_bytes=size_bytes,
        dvc_hash=dvc_result.file_hash,
        tags=list(tags),
    )

    registry_manager = RegistryManager(repo_root / "features" / "registry.yaml")
    registry_manager.register_feature(metadata)

    console.print(f"\n[bold green]Feature '{domain}/{name}' added successfully![/bold green]")
    console.print(f"  Rows: {row_count:,}")
    console.print(f"  Size: {size_bytes / 1024:.1f} KB")


@feature.command("list")
@click.option("--domain", default=None, help="Filter by domain")
@click.option("--tag", default=None, help="Filter by tag")
def feature_list(domain: str | None, tag: str | None) -> None:
    """List all registered features."""
    repo_root = get_repo_root()
    registry_path = repo_root / "features" / "registry.yaml"

    if not registry_path.exists():
        console.print("[yellow]Feature store not initialized. Run 'feature-store init' first.[/yellow]")
        return

    manager = RegistryManager(registry_path)
    features = manager.list_all_features()

    # Apply filters
    if domain:
        features = [f for f in features if f.domain == domain]
    if tag:
        features = [f for f in features if tag in f.tags]

    if not features:
        console.print("[yellow]No features found.[/yellow]")
        return

    # Create table
    table = Table(title="Registered Features")
    table.add_column("Domain", style="cyan")
    table.add_column("Name", style="green")
    table.add_column("Version", style="yellow")
    table.add_column("Rows", justify="right")
    table.add_column("Size", justify="right")
    table.add_column("Tags")
    table.add_column("Updated")

    for f in features:
        size_str = f"{f.size_bytes / 1024:.1f} KB" if f.size_bytes < 1024 * 1024 else f"{f.size_bytes / 1024 / 1024:.1f} MB"
        tags_str = ", ".join(f.tags) if f.tags else "-"
        updated_str = f.updated_at.strftime("%Y-%m-%d %H:%M")

        table.add_row(
            f.domain,
            f.name,
            f.schema_version,
            f"{f.row_count:,}",
            size_str,
            tags_str,
            updated_str,
        )

    console.print(table)


@feature.command("remove")
@click.argument("full_name")
@click.option("--force", is_flag=True, help="Skip confirmation")
def feature_remove(full_name: str, force: bool) -> None:
    """Remove a feature from the store.

    FULL_NAME: Full feature name (domain/name)
    """
    repo_root = get_repo_root()
    registry_path = repo_root / "features" / "registry.yaml"

    manager = RegistryManager(registry_path)
    feature = manager.get_feature(full_name)

    if not feature:
        console.print(f"[red]Feature '{full_name}' not found.[/red]")
        raise SystemExit(1)

    if not force:
        if not click.confirm(f"Remove feature '{full_name}'?"):
            console.print("[yellow]Aborted.[/yellow]")
            return

    # Remove from registry
    manager.unregister_feature(full_name)

    # Remove DVC file (keep data file for safety)
    dvc_file = repo_root / feature.dvc_file_path
    if dvc_file.exists():
        dvc_file.unlink()

    console.print(f"[green]Feature '{full_name}' removed from registry.[/green]")
    console.print(f"[yellow]Note: Data file preserved at {feature.file_path}[/yellow]")


@feature.command("validate")
@click.argument("full_name")
@click.option("--schema", "schema_path", type=click.Path(exists=True), help="Path to schema YAML")
def feature_validate(full_name: str, schema_path: str | None) -> None:
    """Validate a feature against its schema.

    FULL_NAME: Full feature name (domain/name)
    """
    repo_root = get_repo_root()
    registry_path = repo_root / "features" / "registry.yaml"

    manager = RegistryManager(registry_path)
    feature = manager.get_feature(full_name)

    if not feature:
        console.print(f"[red]Feature '{full_name}' not found.[/red]")
        raise SystemExit(1)

    # Find schema
    if schema_path:
        schema_file = Path(schema_path)
    else:
        schema_file = repo_root / "features" / feature.domain / "feature_schema.yaml"

    if not schema_file.exists():
        console.print(f"[red]Schema file not found: {schema_file}[/red]")
        raise SystemExit(1)

    # Load schema
    with open(schema_file, "r", encoding="utf-8") as f:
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

    schema = FeatureSchema(
        name=schema_data["name"],
        version=schema_data.get("version", "1.0.0"),
        description=schema_data.get("description", ""),
        primary_keys=schema_data["primary_keys"],
        event_timestamp_column=schema_data.get("event_timestamp_column"),
        columns=columns,
    )

    # Load data
    data_path = repo_root / feature.file_path
    df = pd.read_parquet(data_path)

    # Validate
    validator = SchemaValidator(strict_columns=False)
    result = validator.validate(df, schema)

    if result.is_valid:
        console.print(f"[bold green][OK] Validation passed for '{full_name}'[/bold green]")
        if result.warnings:
            console.print("[yellow]Warnings:[/yellow]")
            for warning in result.warnings:
                console.print(f"  [yellow][WARN][/yellow] {warning}")
    else:
        console.print(f"[bold red][FAIL] Validation failed for '{full_name}'[/bold red]")
        for error in result.errors:
            console.print(f"  [red][FAIL][/red] {error}")
        raise SystemExit(1)

@main.group()
def remote() -> None:
    """Remote storage management commands."""
    pass


@remote.command("add")
@click.argument("name")
@click.argument("url")
@click.option("--default", "is_default", is_flag=True, help="Set as default remote")
def remote_add(name: str, url: str, is_default: bool) -> None:
    """Add a remote storage backend.

    NAME: Remote name (e.g., s3-prod, gcs-backup)
    URL: Remote URL (e.g., s3://bucket/path)
    """
    repo_root = get_repo_root()

    # Detect backend from URL
    if url.startswith("s3://"):
        backend = StorageBackend.S3
    elif url.startswith("gs://"):
        backend = StorageBackend.GCS
    elif url.startswith("azure://"):
        backend = StorageBackend.AZURE
    else:
        backend = StorageBackend.LOCAL

    config = StorageConfig(
        name=name,
        backend=backend,
        url=url,
        is_default=is_default,
    )

    storage_manager = StorageManager(repo_root)
    storage_manager.load_config()
    storage_manager.add_remote(config, set_as_default=is_default)

    console.print(f"[green]Added remote '{name}':[/green] {url}")
    if is_default:
        console.print(f"[green]Set '{name}' as default remote[/green]")


@remote.command("list")
def remote_list() -> None:
    """List configured remote storage backends."""
    repo_root = get_repo_root()

    storage_manager = StorageManager(repo_root)
    remotes = storage_manager.load_config()

    if not remotes:
        console.print("[yellow]No remotes configured.[/yellow]")
        return

    table = Table(title="Configured Remotes")
    table.add_column("Name", style="cyan")
    table.add_column("Backend", style="green")
    table.add_column("URL")
    table.add_column("Default", justify="center")

    for config in remotes.values():
        default_str = "✓" if config.is_default else ""
        table.add_row(config.name, config.backend.value, config.url, default_str)

    console.print(table)


@remote.command("remove")
@click.argument("name")
def remote_remove(name: str) -> None:
    """Remove a remote storage backend.

    NAME: Remote name to remove
    """
    repo_root = get_repo_root()

    storage_manager = StorageManager(repo_root)
    storage_manager.load_config()
    storage_manager.remove_remote(name)

    console.print(f"[green]Removed remote '{name}'[/green]")


@main.command()
@click.option("--remote", "remote_name", default=None, help="Remote to push to")
def push(remote_name: str | None) -> None:
    """Push all features to remote storage."""
    repo_root = get_repo_root()

    versioning = DVCVersioning(repo_root)
    result = versioning.push(remote=remote_name)

    if result.success:
        console.print(f"[green]Push completed:[/green] {result.message}")
    else:
        console.print(f"[red]Push failed:[/red] {result.message}")
        raise SystemExit(1)


@main.command()
@click.option("--remote", "remote_name", default=None, help="Remote to pull from")
def pull(remote_name: str | None) -> None:
    """Pull all features from remote storage."""
    repo_root = get_repo_root()

    versioning = DVCVersioning(repo_root)
    result = versioning.pull(remote=remote_name)

    if result.success:
        console.print(f"[green]Pull completed:[/green] {result.message}")
    else:
        console.print(f"[red]Pull failed:[/red] {result.message}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()