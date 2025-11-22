"""Kubeflow Pipeline definitions for ML workflows.

Provides ready-to-use pipelines for common ML tasks:
- Training pipeline with feature validation
- Inference pipeline with model serving
"""

from kfp import dsl

from src.feature_store.pipelines.components import (
    create_training_dataset_component,
    evaluate_model_component,
    register_model_component,
    train_model_component,
    validate_features_component,
)


@dsl.pipeline(
    name="feature-store-training-pipeline",
    description="End-to-end ML training pipeline with Feature Store integration",
)
def create_training_pipeline(
    feature_names: list,
    join_keys: list,
    target_column: str,
    feature_columns: list,
    model_type: str,
    hyperparameters: dict,
    model_name: str,
    registry_path: str,
    schema_path: str,
    mlflow_tracking_uri: str,
) -> str:
    """Create a training pipeline.

    Args:
        feature_names: Features to load from store
        join_keys: Keys to join features on
        target_column: Target variable name
        feature_columns: Features to use for training
        model_type: Type of model to train
        hyperparameters: Model hyperparameters
        model_name: Name for model registry
        registry_path: Path to feature registry
        schema_path: Path to schema for validation
        mlflow_tracking_uri: MLflow tracking server URI

    Returns:
        Registered model version string
    """
    # Step 1: Create training dataset
    dataset_task = create_training_dataset_component(
        feature_names=feature_names,
        join_keys=join_keys,
        registry_path=registry_path,
    )

    # Step 2: Validate features
    validate_task = validate_features_component(
        input_dataset=dataset_task.outputs["output_dataset"],
        schema_path=schema_path,
    )

    # Step 3: Train model (only if validation passes)
    with dsl.Condition(validate_task.output == True, name="validation-passed"):
        train_task = train_model_component(
            input_dataset=dataset_task.outputs["output_dataset"],
            target_column=target_column,
            feature_columns=feature_columns,
            model_type=model_type,
            hyperparameters=hyperparameters,
        )

        # Step 4: Evaluate model
        eval_task = evaluate_model_component(
            model=train_task.outputs["output_model"],
            test_dataset=dataset_task.outputs["output_dataset"],
            target_column=target_column,
            feature_columns=feature_columns,
        )

        # Step 5: Register model
        register_task = register_model_component(
            model=train_task.outputs["output_model"],
            model_name=model_name,
            metrics=eval_task.output,
            feature_names=feature_names,
            mlflow_tracking_uri=mlflow_tracking_uri,
        )

        return register_task.output

    return "validation-failed"


@dsl.pipeline(
    name="feature-store-inference-pipeline",
    description="Batch inference pipeline with Feature Store",
)
def create_inference_pipeline(
    feature_names: list,
    join_keys: list,
    model_uri: str,
    output_path: str,
    registry_path: str,
    mlflow_tracking_uri: str,
) -> None:
    """Create an inference pipeline.

    Args:
        feature_names: Features to load for inference
        join_keys: Keys to join features on
        model_uri: MLflow model URI (models:/name/version)
        output_path: Path to save predictions
        registry_path: Path to feature registry
        mlflow_tracking_uri: MLflow tracking server URI
    """
    # Step 1: Load features
    dataset_task = create_training_dataset_component(
        feature_names=feature_names,
        join_keys=join_keys,
        registry_path=registry_path,
    )

    # Step 2: Run inference
    inference_task = batch_inference_component(
        input_dataset=dataset_task.outputs["output_dataset"],
        model_uri=model_uri,
        output_path=output_path,
        mlflow_tracking_uri=mlflow_tracking_uri,
    )


@dsl.component(
    base_image="python:3.11-slim",
    packages_to_install=["pandas", "pyarrow", "mlflow", "scikit-learn"],
)
def batch_inference_component(
    input_dataset: dsl.Input[dsl.Dataset],
    model_uri: str,
    output_path: str,
    mlflow_tracking_uri: str,
) -> None:
    """Run batch inference.

    Args:
        input_dataset: Input dataset for inference
        model_uri: MLflow model URI
        output_path: Path to save predictions
        mlflow_tracking_uri: MLflow tracking URI
    """
    import json
    from pathlib import Path

    import mlflow
    import pandas as pd

    mlflow.set_tracking_uri(mlflow_tracking_uri)

    # Load data
    df = pd.read_parquet(input_dataset.path)

    # Load model
    model = mlflow.sklearn.load_model(model_uri)

    # Get feature columns from model metadata
    # In production, store this in model artifacts
    feature_cols = [c for c in df.columns if c not in ["customer_id", "is_active"]]

    X = df[feature_cols].fillna(0)

    # Predict
    predictions = model.predict(X)

    # Prepare output
    result = df[["customer_id"]].copy() if "customer_id" in df.columns else df.iloc[:, :1].copy()
    result["prediction"] = predictions

    # Try to get probabilities
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        if proba.shape[1] == 2:
            result["probability"] = proba[:, 1]

    # Save
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(output_file)