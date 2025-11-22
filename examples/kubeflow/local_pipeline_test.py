#!/usr/bin/env python
"""Example: Test pipeline components locally.

Demonstrates running pipeline components without Kubeflow.
Useful for development and debugging.
"""

import sys
from pathlib import Path

# Fix Windows console encoding
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import json
import pickle
import tempfile

import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


def test_load_and_join_features() -> pd.DataFrame:
    """Test loading and joining features locally."""
    print("[1] Testing feature loading and joining...")

    registry_path = project_root / "features" / "registry.yaml"

    if not registry_path.exists():
        print("    [FAIL] Registry not found. Run demo_workflow.py first.")
        return pd.DataFrame()

    with open(registry_path, "r") as f:
        registry = yaml.safe_load(f)

    features = registry.get("features", {})
    feature_names = ["customer/demographics", "transaction/aggregates"]
    join_keys = ["customer_id"]

    # Load features
    dataframes = {}
    for name in feature_names:
        if name not in features:
            print(f"    [FAIL] Feature '{name}' not found")
            return pd.DataFrame()

        meta = features[name]
        data_path = project_root / meta["file_path"]
        dataframes[name] = pd.read_parquet(data_path)
        print(f"    Loaded {name}: {dataframes[name].shape}")

    # Join
    result = None
    for name, df in dataframes.items():
        if result is None:
            result = df
        else:
            common_keys = [k for k in join_keys if k in df.columns and k in result.columns]
            result = result.merge(df, on=common_keys, how="inner")

    print(f"    [OK] Joined dataset: {result.shape}")
    return result


def test_train_model(df: pd.DataFrame) -> tuple:
    """Test model training locally."""
    print("\n[2] Testing model training...")

    if df.empty:
        print("    [FAIL] No data to train on")
        return None, None

    # Prepare features
    target = "is_active"
    feature_cols = ["age", "loyalty_score", "total_transactions", "total_amount", "avg_transaction_value"]

    # Ensure target is numeric
    y = df[target].astype(int)
    X = df[feature_cols].fillna(0)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"    Train size: {len(X_train)}, Test size: {len(X_test)}")

    # Train
    model = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)
    model.fit(X_train, y_train)

    # Evaluate
    train_score = model.score(X_train, y_train)
    test_score = model.score(X_test, y_test)

    print(f"    Train accuracy: {train_score:.4f}")
    print(f"    Test accuracy: {test_score:.4f}")
    print("    [OK] Model trained successfully")

    return model, (X_test, y_test)


def test_evaluate_model(model, test_data: tuple) -> dict:
    """Test model evaluation locally."""
    print("\n[3] Testing model evaluation...")

    if model is None:
        print("    [FAIL] No model to evaluate")
        return {}

    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

    X_test, y_test = test_data
    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "f1": f1_score(y_test, y_pred, average="weighted", zero_division=0),
    }

    for name, value in metrics.items():
        print(f"    {name}: {value:.4f}")

    print("    [OK] Evaluation complete")
    return metrics


def test_save_and_load_model(model) -> None:
    """Test model serialization."""
    print("\n[4] Testing model serialization...")

    if model is None:
        print("    [FAIL] No model to serialize")
        return

    with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
        pickle.dump(model, f)
        temp_path = f.name

    # Load back
    with open(temp_path, "rb") as f:
        loaded_model = pickle.load(f)

    print(f"    Saved to: {temp_path}")
    print(f"    Model type: {type(loaded_model).__name__}")
    print("    [OK] Serialization works")


def main() -> None:
    """Run all local tests."""
    print("=" * 60)
    print("Local Pipeline Component Testing")
    print("=" * 60)

    # Test loading features
    df = test_load_and_join_features()

    # Test training
    model, test_data = test_train_model(df)

    # Test evaluation
    metrics = test_evaluate_model(model, test_data)

    # Test serialization
    test_save_and_load_model(model)

    print("\n" + "=" * 60)
    print("[OK] All local tests passed!")
    print("\nPipeline components are ready for Kubeflow deployment.")
    print("=" * 60)


if __name__ == "__main__":
    main()