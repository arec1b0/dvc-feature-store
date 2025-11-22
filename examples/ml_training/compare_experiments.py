#!/usr/bin/env python
"""Example: Compare ML experiments and feature versions.

Demonstrates:
1. Listing experiments and runs
2. Comparing feature versions between runs
3. Analyzing feature drift impact
"""

import sys
from pathlib import Path

# Fix Windows console encoding
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import mlflow
from mlflow.tracking import MlflowClient

from src.feature_store import FeatureStoreMLflow


def list_recent_runs(experiment_name: str, limit: int = 10) -> list[dict]:
    """List recent runs for an experiment.

    Args:
        experiment_name: Name of experiment
        limit: Maximum runs to return

    Returns:
        List of run information dictionaries
    """
    client = MlflowClient()

    experiment = client.get_experiment_by_name(experiment_name)
    if not experiment:
        return []

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["start_time DESC"],
        max_results=limit,
    )

    return [
        {
            "run_id": run.info.run_id,
            "run_name": run.info.run_name,
            "status": run.info.status,
            "start_time": run.info.start_time,
            "metrics": run.data.metrics,
            "params": run.data.params,
            "tags": run.data.tags,
        }
        for run in runs
    ]


def print_run_summary(run: dict) -> None:
    """Print formatted run summary."""
    print(f"\n  Run: {run['run_name'] or run['run_id'][:8]}")
    print(f"  ID: {run['run_id']}")
    print(f"  Status: {run['status']}")

    # Key metrics
    if "accuracy" in run["metrics"]:
        print(f"  Accuracy: {run['metrics']['accuracy']:.4f}")
    if "f1" in run["metrics"]:
        print(f"  F1 Score: {run['metrics']['f1']:.4f}")

    # Features used
    feature_names = run["tags"].get("features.names", "")
    if feature_names:
        print(f"  Features: {feature_names}")


def main() -> None:
    """Run experiment comparison."""
    print("=" * 60)
    print("Experiment Comparison Tool")
    print("=" * 60)

    # Initialize
    registry_path = project_root / "features" / "registry.yaml"
    mlflow.set_tracking_uri("file:./mlruns")

    fs = FeatureStoreMLflow(registry_path=registry_path)
    client = MlflowClient()

    experiment_name = "customer-churn-prediction"

    print(f"\n[1] Listing recent runs for '{experiment_name}'...")

    runs = list_recent_runs(experiment_name, limit=5)

    if not runs:
        print("    No runs found. Run train_with_features.py first.")
        return

    print(f"    Found {len(runs)} runs")

    for run in runs:
        print_run_summary(run)

    print("\n[2] Feature version analysis...")

    # Analyze feature versions across runs
    feature_versions: dict[str, set] = {}

    for run in runs:
        lineage = fs.get_feature_lineage(run["run_id"])
        if lineage and "features" in lineage:
            versions = lineage["features"].get("feature_versions", {})
            for feature, version in versions.items():
                if feature not in feature_versions:
                    feature_versions[feature] = set()
                feature_versions[feature].add(version)

    if feature_versions:
        print("\n  Feature version history:")
        for feature, versions in feature_versions.items():
            versions_str = ", ".join(sorted(versions))
            status = "[OK]" if len(versions) == 1 else "[WARN] Multiple versions"
            print(f"    {feature}: {versions_str} {status}")
    else:
        print("    No feature lineage data available")

    print("\n[3] Performance comparison by feature version...")

    # Group runs by feature hash
    runs_by_hash: dict[str, list] = {}

    for run in runs:
        lineage = fs.get_feature_lineage(run["run_id"])
        if lineage and "features" in lineage:
            combined_hash = lineage["features"].get("combined_hash", "unknown")
            if combined_hash not in runs_by_hash:
                runs_by_hash[combined_hash] = []
            runs_by_hash[combined_hash].append(run)

    if len(runs_by_hash) > 1:
        print("\n  Performance by feature version:")
        for hash_val, hash_runs in runs_by_hash.items():
            accuracies = [r["metrics"].get("accuracy", 0) for r in hash_runs]
            avg_accuracy = sum(accuracies) / len(accuracies) if accuracies else 0
            print(f"    Hash {hash_val[:8]}: {len(hash_runs)} runs, avg accuracy: {avg_accuracy:.4f}")
    else:
        print("    All runs use the same feature version")

    print("\n[4] Best performing run...")

    best_run = max(runs, key=lambda r: r["metrics"].get("accuracy", 0))
    print_run_summary(best_run)

    print("\n" + "=" * 60)
    print("To compare two specific runs:")
    print("  fs.compare_feature_versions(run_id_1, run_id_2)")
    print("=" * 60)


if __name__ == "__main__":
    main()