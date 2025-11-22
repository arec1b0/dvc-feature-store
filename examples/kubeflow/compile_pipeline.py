#!/usr/bin/env python
"""Example: Compile Kubeflow Pipeline for Feature Store.

Demonstrates:
1. Compiling pipeline to YAML
2. Configuring pipeline parameters
3. Submitting to Kubeflow (optional)
"""

import sys
from pathlib import Path

# Fix Windows console encoding
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from kfp import compiler

from src.feature_store.pipelines import create_training_pipeline, create_inference_pipeline


def compile_training_pipeline() -> None:
    """Compile training pipeline to YAML."""
    print("[1] Compiling training pipeline...")

    output_path = project_root / "pipelines" / "training_pipeline.yaml"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    compiler.Compiler().compile(
        pipeline_func=create_training_pipeline,
        package_path=str(output_path),
    )

    print(f"    [OK] Saved to: {output_path}")


def compile_inference_pipeline() -> None:
    """Compile inference pipeline to YAML."""
    print("[2] Compiling inference pipeline...")

    output_path = project_root / "pipelines" / "inference_pipeline.yaml"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    compiler.Compiler().compile(
        pipeline_func=create_inference_pipeline,
        package_path=str(output_path),
    )

    print(f"    [OK] Saved to: {output_path}")


def create_example_run_config() -> None:
    """Create example run configuration."""
    print("[3] Creating example run configuration...")

    import yaml

    config = {
        "training_pipeline": {
            "feature_names": ["customer/demographics", "transaction/aggregates"],
            "join_keys": ["customer_id"],
            "target_column": "is_active",
            "feature_columns": [
                "age",
                "loyalty_score",
                "total_transactions",
                "total_amount",
                "avg_transaction_value",
            ],
            "model_type": "random_forest_classifier",
            "hyperparameters": {
                "n_estimators": 100,
                "max_depth": 10,
                "random_state": 42,
            },
            "model_name": "customer-churn-model",
            "registry_path": "/mnt/features/registry.yaml",
            "schema_path": "/mnt/features/customer/feature_schema.yaml",
            "mlflow_tracking_uri": "http://mlflow-server:5000",
        },
        "inference_pipeline": {
            "feature_names": ["customer/demographics", "transaction/aggregates"],
            "join_keys": ["customer_id"],
            "model_uri": "models:/customer-churn-model/Production",
            "output_path": "/mnt/predictions/batch_predictions.parquet",
            "registry_path": "/mnt/features/registry.yaml",
            "mlflow_tracking_uri": "http://mlflow-server:5000",
        },
    }

    config_path = project_root / "pipelines" / "run_config.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False)

    print(f"    [OK] Saved to: {config_path}")


def main() -> None:
    """Compile all pipelines."""
    print("=" * 60)
    print("Kubeflow Pipeline Compilation")
    print("=" * 60)

    compile_training_pipeline()
    compile_inference_pipeline()
    create_example_run_config()

    print("\n" + "=" * 60)
    print("[OK] All pipelines compiled!")
    print("\nTo submit to Kubeflow:")
    print("  1. Upload YAML to Kubeflow Pipelines UI")
    print("  2. Or use kfp.Client().create_run_from_pipeline_package()")
    print("=" * 60)


if __name__ == "__main__":
    main()