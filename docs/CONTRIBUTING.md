# Contributing to DVC Feature Store

## Development Setup
```bash
# Clone repository
git clone <repo-url>
cd dvc-feature-store

# Create virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1  # Windows
source .venv/bin/activate    # Linux/Mac

# Install in development mode
pip install -e ".[dev]"

# Install pre-commit hooks
pip install pre-commit
pre-commit install
```

## Running Tests
```bash
# All tests
pytest tests/ -v

# With coverage
pytest tests/ -v --cov=src --cov-report=html

# Specific test file
pytest tests/test_validator.py -v
```

## Code Style

We use Ruff for linting and formatting:
```bash
# Check
ruff check src/ tests/

# Fix automatically
ruff check --fix src/ tests/

# Format
ruff format src/ tests/
```

## Type Checking
```bash
mypy src/ --ignore-missing-imports
```

## Adding New Features

1. Create feature branch from `develop`
2. Write tests first (TDD)
3. Implement feature
4. Update documentation
5. Submit pull request

## Commit Messages

Follow conventional commits:

- `feat:` New feature
- `fix:` Bug fix
- `docs:` Documentation
- `test:` Tests
- `refactor:` Code refactoring
- `chore:` Maintenance

Example: `feat: add support for Azure Blob storage`