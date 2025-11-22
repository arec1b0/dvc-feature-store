# Kubeflow Pipeline Integration Guide

## Overview

The Feature Store provides Kubeflow Pipeline components for:
- Loading and validating features in pipelines
- Creating training datasets with joins
- Training and evaluating models
- Registering models to MLflow

## Architecture
```
┌─────────────────────────────────────────────────────────────┐
│                   Kubeflow Pipeline                          │
├─────────────────────────────────────────────────────────────┤
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────────┐  │
│  │   Load      │───▶│  Validate   │───▶│    Create       │  │
│  │  Features   │    │  Features   │    │   Dataset       │  │
│  └─────────────┘    └─────────────┘    └─────────────────┘  │
│                                               │              │
│                                               ▼              │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────────┐  │
│  │  Register   │◀───│  Evaluate   │◀───│     Train       │  │
│  │   Model     │    │   Model     │    │     Model       │  │
│  └─────────────┘    └─────────────┘    └─────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

## Components

### load_features_component
Loads features from Feature Store registry.
```python
load_features_component(
    feature_names=["customer/demographics"],
    registry_path="/mnt/features/registry.yaml",
    output_dataset=Output[Dataset],
)
```

### validate_features_component
Validates features against schema.
```python
validate_features_component(
    input_dataset=Input[Dataset],
    schema_path="/mnt/schemas/schema.yaml",
    metrics=Output[Metrics],
) -> bool
```

### create_training_dataset_component
Joins multiple features into training dataset.
```python
create_training_dataset_component(
    feature_names=["customer/demographics", "transaction/aggregates"],
    join_keys=["customer_id"],
    registry_path="/mnt/features/registry.yaml",
    output_dataset=Output[Dataset],
)
```

### train_model_component
Trains ML model with specified configuration.
```python
train_model_component(
    input_dataset=Input[Dataset],
    target_column="is_active",
    feature_columns=["age", "score"],
    model_type="random_forest_classifier",
    hyperparameters={"n_estimators": 100},
    output_model=Output[Model],
    metrics=Output[Metrics],
)
```

### evaluate_model_component
Evaluates trained model on test data.
```python
evaluate_model_component(
    model=Input[Model],
    test_dataset=Input[Dataset],
    target_column="is_active",
    feature_columns=["age", "score"],
    metrics=Output[Metrics],
) -> dict
```

### register_model_component
Registers model to MLflow Model Registry.
```python
register_model_component(
    model=Input[Model],
    model_name="my-model",
    metrics={"accuracy": 0.95},
    feature_names=["customer/demographics"],
    mlflow_tracking_uri="http://mlflow:5000",
) -> str  # Returns "model-name:version"
```

## Pre-built Pipelines

### Training Pipeline
```python
from src.feature_store.pipelines import create_training_pipeline

# Pipeline automatically:
# 1. Loads and joins features
# 2. Validates against schema
# 3. Trains model (if validation passes)
# 4. Evaluates on test set
# 5. Registers to MLflow

pipeline = create_training_pipeline(
    feature_names=["customer/demographics", "transaction/aggregates"],
    join_keys=["customer_id"],
    target_column="is_active",
    feature_columns=["age", "loyalty_score", "total_transactions"],
    model_type="random_forest_classifier",
    hyperparameters={"n_estimators": 100, "max_depth": 10},
    model_name="customer-churn",
    registry_path="/mnt/features/registry.yaml",
    schema_path="/mnt/features/customer/feature_schema.yaml",
    mlflow_tracking_uri="http://mlflow:5000",
)
```

### Inference Pipeline
```python
from src.feature_store.pipelines import create_inference_pipeline

pipeline = create_inference_pipeline(
    feature_names=["customer/demographics", "transaction/aggregates"],
    join_keys=["customer_id"],
    model_uri="models:/customer-churn/Production",
    output_path="/mnt/predictions/batch.parquet",
    registry_path="/mnt/features/registry.yaml",
    mlflow_tracking_uri="http://mlflow:5000",
)
```

## Compilation and Deployment

### Compile to YAML
```python
from kfp import compiler
from src.feature_store.pipelines import create_training_pipeline

compiler.Compiler().compile(
    pipeline_func=create_training_pipeline,
    package_path="training_pipeline.yaml",
)
```

### Submit to Kubeflow
```python
from kfp import Client

client = Client(host="https://kubeflow.example.com")

run = client.create_run_from_pipeline_package(
    pipeline_file="training_pipeline.yaml",
    arguments={
        "feature_names": ["customer/demographics"],
        "model_name": "my-model",
        # ... other arguments
    },
)
```

## Kubernetes Configuration

### Feature Store Volume Mount
```yaml
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: feature-store-pvc
spec:
  accessModes:
    - ReadWriteMany
  resources:
    requests:
      storage: 10Gi
---
# In pipeline, mount as:
# /mnt/features -> feature-store-pvc
```

### MLflow Connection
```yaml
apiVersion: v1
kind: ConfigMap
metadata:
  name: mlflow-config
data:
  MLFLOW_TRACKING_URI: "http://mlflow-service:5000"
```

## Best Practices

1. **Use validation component before training**
   - Catches schema drift early
   - Prevents wasted compute on bad data

2. **Mount Feature Store as shared volume**
   - All components access same registry
   - DVC handles data caching

3. **Version your pipelines**
   - Tag compiled YAMLs with versions
   - Store in Git alongside feature schemas

4. **Monitor pipeline metrics**
   - validation_errors
   - train_score, val_score
   - Feature counts and shapes

## Troubleshooting

### Component fails to find features
- Verify registry_path is correct
- Check PVC is mounted correctly
- Ensure DVC data is pulled

### Validation always fails
- Compare schema with actual data
- Check for nullable fields
- Verify primary key uniqueness

### Model registration fails
- Verify MLflow URI is accessible from pods
- Check network policies
- Verify MLflow authentication