# DVC Feature Store

[![Tests](https://github.com/your-org/dvc-feature-store/actions/workflows/feature-validation.yml/badge.svg)](https://github.com/your-org/dvc-feature-store/actions)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Centralized feature store built on DVC for ML feature versioning and sharing.

## Features

- 🔄 **Version Control** - Track feature changes with DVC
- ✅ **Schema Validation** - Validate features against Pydantic schemas
- 📦 **Multi-Backend Storage** - S3, GCS, Azure, or local storage
- 🔍 **Feature Registry** - Central catalog for feature discovery
- 🚀 **CI/CD Integration** - Automated validation in GitHub Actions
- 💻 **CLI Interface** - Easy-to-use command line tools

## Installation
```bash
pip install -e .
```

## Quick Start
```bash
# Initialize feature store
feature-store init --remote-url s3://my-bucket/features

# Add a feature
feature-store feature add customer demographics customer_data.parquet

# List all features
feature-store feature list

# Push to remote
feature-store push
```

## Documentation

- [User Guide](docs/README.md)
- [Contributing](docs/CONTRIBUTING.md)
- [Architecture](docs/ARCHITECTURE.md)

## License

MIT