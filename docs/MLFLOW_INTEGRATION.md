# MLflow Integration Guide

## Overview

The Feature Store integrates with MLflow to provide:
- Automatic feature lineage tracking
- Feature version logging in experiments
- Model registration with feature dependencies
- Experiment comparison by feature versions

## Architecture
```
┌─────────────────────────────────────────────────────────────┐
│                    FeatureStoreMLflow                        │
├─────────────────────────────────────────────────────────────┤
│  load_features()        - Load with automatic logging        │
│  create_training_dataset() - Join features for training      │
│  log_model_with_features() - Register with dependencies      │
│  get_feature_lineage()  - Retrieve lineage for run           │
│  compare_feature_versions() - Compare runs by features       │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                      MLflow Tracking                         │
├─────────────────────────────────────────────────────────────┤
│  Parameters: feature versions, hashes, counts                │
│  Tags: feature names, combined hash                          │
│  Artifacts: feature_dependencies.json                        │
│  Model Registry: models with feature metadata                │
└─────────────────────────────────────────────────────────────┘
```

## Quick Start

### Basic Usage
```python
from pathlib import Path
from src.feature_store import FeatureStoreMLflow

# Initialize
fs = FeatureStoreMLflow(
    registry_path=Path("features/registry.yaml"),
    mlflow_tracking_uri="http://localhost:5000",
    experiment_name="my-experiment",
)

# Load features with automatic MLflow logging
with fs.start_run(run_name="training-v1"):
    df = fs.create_training_dataset(
        feature_names=["customer/demographics", "transaction/aggregates"],
        join_keys=["customer_id"],
    )
    
    # Train your model
    model = train_model(df)
    
    # Log model with feature dependencies
    fs.log_model_with_features(
        model=model,
        artifact_path="model",
        feature_names=["customer/demographics", "transaction/aggregates"],
        registered_model_name="my-model",
    )
```

### Feature Lineage
```python
# Get feature lineage for a run
lineage = fs.get_feature_lineage(run_id="abc123")
print(lineage)
# {
#     "features": {
#         "feature_names": ["customer/demographics", "transaction/aggregates"],
#         "feature_versions": {"customer/demographics": "1.0.0", ...},
#         "feature_hashes": {"customer/demographics": "abc123", ...},
#         "combined_hash": "xyz789"
#     }
# }

# Compare features between runs
comparison = fs.compare_feature_versions(run_id_1, run_id_2)
print(comparison)
# {
#     "same_features": False,
#     "differences": [
#         {"feature": "customer/demographics", "version_changed": True, ...}
#     ]
# }
```

## What Gets Logged

### Parameters
- `feature.{domain}.{name}.version` - Schema version
- `feature.{domain}.{name}.rows` - Row count
- `feature.{domain}.{name}.hash` - DVC hash (first 8 chars)
- `features.count` - Total feature count
- `features.combined_hash` - Combined hash of all features

### Tags
- `features.names` - Comma-separated feature names
- `feature_store` - "dvc"
- `feature_store_version` - Current version

### Artifacts
- `feature_dependencies/feature_dependencies.json` - Full lineage data

## Best Practices

1. **Always use `start_run()` context manager**
```python
   with fs.start_run(run_name="descriptive-name"):
       # Your training code
```

2. **Validate features before training**
```python
   df = fs.load_features(feature_names, validate=True)
```

3. **Register models with feature dependencies**
```python
   fs.log_model_with_features(model, "model", feature_names, "model-name")
```

4. **Compare features when debugging**
```python
   comparison = fs.compare_feature_versions(good_run, bad_run)
```

## Troubleshooting

### Features not logged
- Ensure MLflow run is active before loading features
- Check `log_to_mlflow=True` (default)

### Model registration fails
- Verify MLflow tracking URI is accessible
- Check model registry permissions

### Lineage not found
- Ensure `feature_dependencies` artifact was logged
- Check run completed successfully