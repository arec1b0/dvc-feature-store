#!/usr/bin/env python
"""Demonstrate complete Feature Store workflow.

This script shows the end-to-end process of:
1. Generating sample data
2. Adding features to the store
3. Validating schemas
4. Listing registered features
"""

import subprocess
import sys
from pathlib import Path

# Fix Windows console encoding
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from rich.console import Console
from rich.panel import Panel

console = Console(force_terminal=True)


def run_command(cmd: list[str], description: str) -> bool:
    """Run a command and display output."""
    console.print(f"\n[bold blue]> {description}[/bold blue]")
    console.print(f"  [dim]$ {' '.join(cmd)}[/dim]\n")

    result = subprocess.run(
        cmd,
        cwd=project_root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    if result.stdout:
        console.print(result.stdout)
    if result.stderr and result.returncode != 0:
        console.print(f"[red]{result.stderr}[/red]")

    return result.returncode == 0


def main() -> int:
    """Run the complete demo workflow."""
    console.print(Panel.fit(
        "[bold green]DVC Feature Store Demo Workflow[/bold green]\n"
        "This demo will generate sample data and register features.",
        title="Demo"
    ))

    # Step 1: Generate sample data
    console.print("\n[bold yellow]Step 1: Generate Sample Data[/bold yellow]")
    if not run_command(
        [sys.executable, "scripts/generate_sample_data.py"],
        "Generating sample parquet files"
    ):
        console.print("[red]Failed to generate sample data[/red]")
        return 1

    # Step 2: Create domain directories if needed
    console.print("\n[bold yellow]Step 2: Prepare Feature Store[/bold yellow]")
    features_dir = project_root / "features"
    for domain in ["customer", "transaction", "product"]:
        domain_dir = features_dir / domain
        domain_dir.mkdir(parents=True, exist_ok=True)
        console.print(f"  [green]OK[/green] Created directory: features/{domain}/")

    # Step 3: Add customer demographics feature
    console.print("\n[bold yellow]Step 3: Add Features to Store[/bold yellow]")

    if not run_command(
        [
            sys.executable, "-m", "src.cli",
            "feature", "add",
            "customer", "demographics",
            "data/samples/customer_demographics.parquet",
            "--schema", "data/schemas/customer_demographics.yaml",
            "--tag", "production",
            "--tag", "pii",
        ],
        "Adding customer demographics feature"
    ):
        console.print("[yellow]Warning: Feature add may have failed, continuing...[/yellow]")

    # Step 4: Add transaction aggregates feature
    if not run_command(
        [
            sys.executable, "-m", "src.cli",
            "feature", "add",
            "transaction", "aggregates",
            "data/samples/transaction_aggregates.parquet",
            "--schema", "data/schemas/transaction_aggregates.yaml",
            "--tag", "production",
        ],
        "Adding transaction aggregates feature"
    ):
        console.print("[yellow]Warning: Feature add may have failed, continuing...[/yellow]")

    # Step 5: Add product features
    if not run_command(
        [
            sys.executable, "-m", "src.cli",
            "feature", "add",
            "product", "features",
            "data/samples/product_features.parquet",
            "--schema", "data/schemas/product_features.yaml",
            "--tag", "staging",
        ],
        "Adding product features"
    ):
        console.print("[yellow]Warning: Feature add may have failed, continuing...[/yellow]")

    # Step 6: List all features
    console.print("\n[bold yellow]Step 4: List Registered Features[/bold yellow]")
    run_command(
        [sys.executable, "-m", "src.cli", "feature", "list"],
        "Listing all registered features"
    )

    # Step 7: Validate a feature
    console.print("\n[bold yellow]Step 5: Validate Features[/bold yellow]")
    run_command(
        [
            sys.executable, "-m", "src.cli",
            "feature", "validate",
            "customer/demographics",
        ],
        "Validating customer demographics"
    )

    # Step 8: Check registry consistency
    console.print("\n[bold yellow]Step 6: Check Registry Consistency[/bold yellow]")
    run_command(
        [sys.executable, "scripts/check_registry_consistency.py"],
        "Checking registry consistency"
    )

    # Summary
    console.print(Panel.fit(
        "[bold green]Demo Complete![/bold green]\n\n"
        "Next steps:\n"
        "  - Configure remote storage: feature-store remote add s3 s3://bucket/path\n"
        "  - Push features: feature-store push\n"
        "  - Pull on another machine: feature-store pull",
        title="Summary"
    ))

    return 0


if __name__ == "__main__":
    sys.exit(main())