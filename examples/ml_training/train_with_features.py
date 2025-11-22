#!/usr/bin/env python
"""Example: Train ML model using Feature Store with MLflow tracking.

Demonstrates:
1. Loading features from Feature Store
2. Creating training dataset by joining features
3. Training a model with full lineage tracking
4. Registering model with feature dependencies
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
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from src.feature_store import FeatureStoreMLflow


def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Prepare features for training.

    Args:
        df: Raw feature DataFrame

    Returns:
        Tuple of (X features, y target)
    """
    # Create target: predict if customer is active
    y = df["is_active"].astype(int)

    # Select and encode features
    feature_cols = ["age", "loyalty_score", "total_transactions", "total_amount", "avg_transaction_value"]

    X = df[feature_cols].copy()

    # Handle missing values
    X = X.fillna(X.median())

    return X, y


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_estimators: int = 100,
    max_depth: int = 10,
) -> RandomForestClassifier:
    """Train a Random Forest classifier.

    Args:
        X_train: Training features
        y_train: Training labels
        n_estimators: Number of trees
        max_depth: Maximum tree depth

    Returns:
        Trained model
    """
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(
    model: RandomForestClassifier,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, float]:
    """Evaluate model performance.

    Args:
        model: Trained model
        X_test: Test features
        y_test: Test labels

    Returns:
        Dictionary of metrics
    """
    y_pred = model.predict(X_test)

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average="weighted"),
        "recall": recall_score(y_test, y_pred, average="weighted"),
        "f1": f1_score(y_test, y_pred, average="weighted"),
    }


def main() -> None:
    """Run the complete training pipeline."""
    print("=" * 60)
    print("ML Training Pipeline with Feature Store")
    print("=" * 60)

    # Initialize Feature Store with MLflow
    registry_path = project_root / "features" / "registry.yaml"

    if not registry_path.exists():
        print("[FAIL] Feature registry not found. Run demo_workflow.py first.")
        return

    # Set up MLflow
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("customer-churn-prediction")

    # Initialize Feature Store MLflow integration
    fs = FeatureStoreMLflow(
        registry_path=registry_path,
        experiment_name="customer-churn-prediction",
    )

    print("\n[1] Loading features from Feature Store...")

    # Start MLflow run
    with fs.start_run(
        run_name="rf-baseline",
        tags={"model_type": "random_forest", "stage": "development"},
        description="Baseline Random Forest model for customer churn prediction",
    ):
        # Load and join features
        training_df = fs.create_training_dataset(
            feature_names=["customer/demographics", "transaction/aggregates"],
            join_keys=["customer_id"],
            validate=True,
        )

        print(f"    Loaded dataset shape: {training_df.shape}")
        print(f"    Columns: {list(training_df.columns)}")

        # Log dataset info
        mlflow.log_param("dataset.rows", len(training_df))
        mlflow.log_param("dataset.columns", len(training_df.columns))

        print("\n[2] Preparing features...")

        # Prepare features
        X, y = prepare_features(training_df)
        print(f"    Feature matrix shape: {X.shape}")
        print(f"    Target distribution: {y.value_counts().to_dict()}")

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        mlflow.log_param("train.size", len(X_train))
        mlflow.log_param("test.size", len(X_test))

        print("\n[3] Training model...")

        # Hyperparameters
        n_estimators = 100
        max_depth = 10

        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)

        # Train
        model = train_model(X_train, y_train, n_estimators, max_depth)
        print("    Model trained successfully")

        print("\n[4] Evaluating model...")

        # Evaluate
        metrics = evaluate_model(model, X_test, y_test)

        for name, value in metrics.items():
            mlflow.log_metric(name, value)
            print(f"    {name}: {value:.4f}")

        # Log feature importances
        feature_importance = dict(zip(X.columns, model.feature_importances_))
        for feat, importance in feature_importance.items():
            mlflow.log_metric(f"importance.{feat}", importance)

        print("\n[5] Logging model to MLflow...")

        # Log model with feature dependencies
        fs.log_model_with_features(
            model=model,
            artifact_path="model",
            feature_names=["customer/demographics", "transaction/aggregates"],
            registered_model_name="customer-churn-rf",
        )

        print("    Model logged and registered")

        # Get run info
        run_id = mlflow.active_run().info.run_id
        print(f"\n[OK] Training complete!")
        print(f"    Run ID: {run_id}")
        print(f"    MLflow UI: mlflow ui --port 5000")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()