"""Kubeflow Pipeline components for Feature Store operations.

Each component is a self-contained unit that can be executed
in a Kubernetes pod as part of a Kubeflow Pipeline.
"""

from kfp import dsl
from kfp.dsl import Dataset, Input, Metrics, Model, Output


@dsl.component(
    base_image="python:3.11-slim",
    packages_to_install=["pandas", "pyarrow", "pyyaml", "pydantic>=2.0.0", "dvc"],
)
def load_features_component(
    feature_names: list,
    registry_path: str,
    output_dataset: Output[Dataset],
) -> None:
    """Load features from Feature Store.

    Args:
        feature_names: List of feature full names to load
        registry_path: Path to feature registry
        output_dataset: Output dataset artifact
    """
    import json
    from pathlib import Path

    import pandas as pd
    import yaml

    registry = Path(registry_path)
    repo_root = registry.parent.parent

    # Load registry
    with open(registry, "r") as f:
        registry_data = yaml.safe_load(f)

    features = registry_data.get("features", {})
    dataframes = []

    for name in feature_names:
        if name not in features:
            raise ValueError(f"Feature '{name}' not found in registry")

        meta = features[name]
        data_path = repo_root / meta["file_path"]

        if not data_path.exists():
            raise FileNotFoundError(f"Feature data not found: {data_path}")

        df = pd.read_parquet(data_path)
        dataframes.append((name, df))

    # Save combined metadata
    metadata = {
        "features": feature_names,
        "shapes": {name: list(df.shape) for name, df in dataframes},
    }

    # For single feature, save directly
    if len(dataframes) == 1:
        dataframes[0][1].to_parquet(output_dataset.path)
    else:
        # Save as dict of parquets (simplified - in production use proper format)
        combined = dataframes[0][1]
        for name, df in dataframes[1:]:
            combined = pd.concat([combined, df], axis=1)
        combined.to_parquet(output_dataset.path)

    output_dataset.metadata["feature_names"] = json.dumps(feature_names)
    output_dataset.metadata["row_count"] = str(len(dataframes[0][1]))


@dsl.component(
    base_image="python:3.11-slim",
    packages_to_install=["pandas", "pyarrow", "pyyaml", "pydantic>=2.0.0"],
)
def validate_features_component(
    input_dataset: Input[Dataset],
    schema_path: str,
    metrics: Output[Metrics],
) -> bool:
    """Validate features against schema.

    Args:
        input_dataset: Input dataset to validate
        schema_path: Path to schema YAML
        metrics: Output metrics

    Returns:
        True if validation passes
    """
    from pathlib import Path

    import pandas as pd
    import yaml

    # Load data
    df = pd.read_parquet(input_dataset.path)

    # Load schema
    with open(schema_path, "r") as f:
        schema_data = yaml.safe_load(f)

    # Basic validation
    errors = []

    # Check required columns
    schema_columns = {col["name"] for col in schema_data.get("columns", [])}
    df_columns = set(df.columns)

    missing = schema_columns - df_columns
    if missing:
        errors.append(f"Missing columns: {missing}")

    # Check primary keys
    primary_keys = schema_data.get("primary_keys", [])
    for pk in primary_keys:
        if pk in df.columns:
            if df[pk].isna().any():
                errors.append(f"Primary key '{pk}' contains nulls")
            if df[pk].duplicated().any():
                errors.append(f"Primary key '{pk}' has duplicates")

    # Log metrics
    metrics.log_metric("validation_errors", len(errors))
    metrics.log_metric("row_count", len(df))
    metrics.log_metric("column_count", len(df.columns))

    if errors:
        for i, error in enumerate(errors):
            metrics.log_metric(f"error_{i}", error)
        return False

    return True


@dsl.component(
    base_image="python:3.11-slim",
    packages_to_install=["pandas", "pyarrow", "pyyaml", "pydantic>=2.0.0"],
)
def create_training_dataset_component(
    feature_names: list,
    join_keys: list,
    registry_path: str,
    output_dataset: Output[Dataset],
) -> None:
    """Create training dataset by joining features.

    Args:
        feature_names: List of feature names to join
        join_keys: Columns to join on
        registry_path: Path to feature registry
        output_dataset: Output joined dataset
    """
    import json
    from pathlib import Path

    import pandas as pd
    import yaml

    registry = Path(registry_path)
    repo_root = registry.parent.parent

    # Load registry
    with open(registry, "r") as f:
        registry_data = yaml.safe_load(f)

    features = registry_data.get("features", {})

    # Load all features
    dataframes = {}
    for name in feature_names:
        if name not in features:
            raise ValueError(f"Feature '{name}' not found")

        meta = features[name]
        data_path = repo_root / meta["file_path"]
        dataframes[name] = pd.read_parquet(data_path)

    # Join features
    result = None
    for name, df in dataframes.items():
        if result is None:
            result = df
        else:
            common_keys = [k for k in join_keys if k in df.columns and k in result.columns]
            if common_keys:
                result = result.merge(df, on=common_keys, how="inner")

    result.to_parquet(output_dataset.path)

    output_dataset.metadata["feature_names"] = json.dumps(feature_names)
    output_dataset.metadata["join_keys"] = json.dumps(join_keys)
    output_dataset.metadata["row_count"] = str(len(result))
    output_dataset.metadata["column_count"] = str(len(result.columns))


@dsl.component(
    base_image="python:3.11-slim",
    packages_to_install=["pandas", "pyarrow", "scikit-learn", "mlflow"],
)
def train_model_component(
    input_dataset: Input[Dataset],
    target_column: str,
    feature_columns: list,
    model_type: str,
    hyperparameters: dict,
    output_model: Output[Model],
    metrics: Output[Metrics],
) -> None:
    """Train ML model.

    Args:
        input_dataset: Training dataset
        target_column: Name of target column
        feature_columns: List of feature column names
        model_type: Type of model (random_forest, logistic_regression, etc.)
        hyperparameters: Model hyperparameters
        output_model: Output model artifact
        metrics: Training metrics
    """
    import json
    import pickle
    from pathlib import Path

    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.linear_model import LogisticRegression, LinearRegression
    from sklearn.model_selection import train_test_split

    # Load data
    df = pd.read_parquet(input_dataset.path)

    # Prepare features
    X = df[feature_columns].fillna(0)
    y = df[target_column]

    # Split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Select model
    model_classes = {
        "random_forest_classifier": RandomForestClassifier,
        "random_forest_regressor": RandomForestRegressor,
        "logistic_regression": LogisticRegression,
        "linear_regression": LinearRegression,
    }

    if model_type not in model_classes:
        raise ValueError(f"Unknown model type: {model_type}")

    model_class = model_classes[model_type]
    model = model_class(**hyperparameters)

    # Train
    model.fit(X_train, y_train)

    # Evaluate
    train_score = model.score(X_train, y_train)
    val_score = model.score(X_val, y_val)

    # Log metrics
    metrics.log_metric("train_score", train_score)
    metrics.log_metric("val_score", val_score)
    metrics.log_metric("train_samples", len(X_train))
    metrics.log_metric("val_samples", len(X_val))

    # Save model
    with open(output_model.path, "wb") as f:
        pickle.dump(model, f)

    output_model.metadata["model_type"] = model_type
    output_model.metadata["hyperparameters"] = json.dumps(hyperparameters)
    output_model.metadata["feature_columns"] = json.dumps(feature_columns)
    output_model.metadata["target_column"] = target_column


@dsl.component(
    base_image="python:3.11-slim",
    packages_to_install=["pandas", "pyarrow", "scikit-learn"],
)
def evaluate_model_component(
    model: Input[Model],
    test_dataset: Input[Dataset],
    target_column: str,
    feature_columns: list,
    metrics: Output[Metrics],
) -> dict:
    """Evaluate trained model.

    Args:
        model: Trained model
        test_dataset: Test dataset
        target_column: Target column name
        feature_columns: Feature column names
        metrics: Output metrics

    Returns:
        Dictionary of evaluation metrics
    """
    import json
    import pickle

    import pandas as pd
    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        mean_absolute_error,
        mean_squared_error,
        precision_score,
        r2_score,
        recall_score,
    )

    # Load model
    with open(model.path, "rb") as f:
        trained_model = pickle.load(f)

    # Load data
    df = pd.read_parquet(test_dataset.path)
    X = df[feature_columns].fillna(0)
    y = df[target_column]

    # Predict
    y_pred = trained_model.predict(X)

    # Calculate metrics based on task type
    results = {}

    # Try classification metrics
    try:
        results["accuracy"] = accuracy_score(y, y_pred)
        results["precision"] = precision_score(y, y_pred, average="weighted", zero_division=0)
        results["recall"] = recall_score(y, y_pred, average="weighted", zero_division=0)
        results["f1"] = f1_score(y, y_pred, average="weighted", zero_division=0)
    except Exception:
        pass

    # Try regression metrics
    try:
        results["mae"] = mean_absolute_error(y, y_pred)
        results["mse"] = mean_squared_error(y, y_pred)
        results["r2"] = r2_score(y, y_pred)
    except Exception:
        pass

    # Log all metrics
    for name, value in results.items():
        metrics.log_metric(name, float(value))

    return results


@dsl.component(
    base_image="python:3.11-slim",
    packages_to_install=["mlflow", "scikit-learn"],
)
def register_model_component(
    model: Input[Model],
    model_name: str,
    metrics: dict,
    feature_names: list,
    mlflow_tracking_uri: str,
) -> str:
    """Register model to MLflow Model Registry.

    Args:
        model: Trained model artifact
        model_name: Name for model registry
        metrics: Model metrics
        feature_names: Features used for training
        mlflow_tracking_uri: MLflow tracking URI

    Returns:
        Registered model version
    """
    import json
    import pickle

    import mlflow
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(mlflow_tracking_uri)

    # Load model
    with open(model.path, "rb") as f:
        trained_model = pickle.load(f)

    # Start MLflow run
    with mlflow.start_run(run_name=f"register-{model_name}"):
        # Log metrics
        for name, value in metrics.items():
            mlflow.log_metric(name, value)

        # Log feature info
        mlflow.log_param("feature_names", json.dumps(feature_names))
        mlflow.log_param("feature_count", len(feature_names))

        # Log and register model
        mlflow.sklearn.log_model(
            trained_model,
            "model",
            registered_model_name=model_name,
        )

        run_id = mlflow.active_run().info.run_id

    # Get version
    client = MlflowClient()
    versions = client.get_latest_versions(model_name)
    version = versions[0].version if versions else "1"

    return f"{model_name}:{version}"