"""Tests for SchemaValidator."""

import pandas as pd
import pytest

from src.feature_store.models import DataType, FeatureColumn, FeatureSchema
from src.feature_store.validator import SchemaValidator, ValidationSeverity


@pytest.fixture
def sample_schema() -> FeatureSchema:
    """Create a sample schema for testing."""
    return FeatureSchema(
        name="user_features",
        version="1.0.0",
        primary_keys=["user_id"],
        columns=[
            FeatureColumn(name="user_id", dtype=DataType.STRING, nullable=False),
            FeatureColumn(name="age", dtype=DataType.INT64, nullable=False),
            FeatureColumn(name="score", dtype=DataType.FLOAT64, nullable=True),
        ],
    )


class TestSchemaValidator:
    """Tests for SchemaValidator class."""

    def test_valid_dataframe_passes(self, sample_schema: FeatureSchema) -> None:
        """Test that valid DataFrame passes validation."""
        df = pd.DataFrame({
            "user_id": ["u1", "u2", "u3"],
            "age": [25, 30, 35],
            "score": [0.9, 0.8, None],
        })
        df["age"] = df["age"].astype("int64")

        validator = SchemaValidator()
        result = validator.validate(df, sample_schema)

        assert result.is_valid
        assert len(result.errors) == 0

    def test_missing_column_fails(self, sample_schema: FeatureSchema) -> None:
        """Test that missing column causes validation failure."""
        df = pd.DataFrame({
            "user_id": ["u1", "u2"],
            "age": [25, 30],
            # missing 'score' column
        })
        df["age"] = df["age"].astype("int64")

        validator = SchemaValidator()
        result = validator.validate(df, sample_schema)

        assert not result.is_valid
        assert any("score" in e.column for e in result.errors)

    def test_unexpected_column_strict_mode(self, sample_schema: FeatureSchema) -> None:
        """Test that unexpected column fails in strict mode."""
        df = pd.DataFrame({
            "user_id": ["u1", "u2"],
            "age": [25, 30],
            "score": [0.9, 0.8],
            "extra_column": [1, 2],  # unexpected
        })
        df["age"] = df["age"].astype("int64")

        validator = SchemaValidator(strict_columns=True)
        result = validator.validate(df, sample_schema)

        assert not result.is_valid
        assert any("extra_column" in e.column for e in result.errors)

    def test_unexpected_column_lenient_mode(self, sample_schema: FeatureSchema) -> None:
        """Test that unexpected column only warns in lenient mode."""
        df = pd.DataFrame({
            "user_id": ["u1", "u2"],
            "age": [25, 30],
            "score": [0.9, 0.8],
            "extra_column": [1, 2],  # unexpected
        })
        df["age"] = df["age"].astype("int64")

        validator = SchemaValidator(strict_columns=False)
        result = validator.validate(df, sample_schema)

        assert result.is_valid  # Still valid, just warns
        assert len(result.warnings) > 0
        assert any("extra_column" in w.column for w in result.warnings)

    def test_type_mismatch_fails(self, sample_schema: FeatureSchema) -> None:
        """Test that type mismatch causes validation failure."""
        df = pd.DataFrame({
            "user_id": ["u1", "u2"],
            "age": ["twenty", "thirty"],  # wrong type
            "score": [0.9, 0.8],
        })

        validator = SchemaValidator()
        result = validator.validate(df, sample_schema)

        assert not result.is_valid
        assert any("age" in e.column and "mismatch" in e.message.lower() for e in result.errors)

    def test_duplicate_primary_key_fails(self, sample_schema: FeatureSchema) -> None:
        """Test that duplicate primary keys fail validation."""
        df = pd.DataFrame({
            "user_id": ["u1", "u1", "u2"],  # duplicate
            "age": [25, 30, 35],
            "score": [0.9, 0.8, 0.7],
        })
        df["age"] = df["age"].astype("int64")

        validator = SchemaValidator()
        result = validator.validate(df, sample_schema)

        assert not result.is_valid
        assert any("duplicate" in e.message.lower() for e in result.errors)

    def test_null_primary_key_fails(self, sample_schema: FeatureSchema) -> None:
        """Test that null primary key fails validation."""
        df = pd.DataFrame({
            "user_id": ["u1", None, "u2"],  # null
            "age": [25, 30, 35],
            "score": [0.9, 0.8, 0.7],
        })
        df["age"] = df["age"].astype("int64")

        validator = SchemaValidator()
        result = validator.validate(df, sample_schema)

        assert not result.is_valid
        assert any("null" in e.message.lower() and "user_id" in e.column for e in result.errors)

    def test_null_in_non_nullable_column_fails(self, sample_schema: FeatureSchema) -> None:
        """Test that null in non-nullable column fails."""
        df = pd.DataFrame({
            "user_id": ["u1", "u2", "u3"],
            "age": pd.array([25, None, 35], dtype=pd.Int64Dtype()),  # null in non-nullable
            "score": [0.9, 0.8, 0.7],
        })

        validator = SchemaValidator()
        result = validator.validate(df, sample_schema)

        assert not result.is_valid
        assert any("age" in e.column and "null" in e.message.lower() for e in result.errors)

    def test_validation_result_string_representation(
        self, sample_schema: FeatureSchema
    ) -> None:
        """Test ValidationResult string output."""
        df = pd.DataFrame({
            "user_id": ["u1", "u2"],
            "age": [25, 30],
            "score": [0.9, 0.8],
        })
        df["age"] = df["age"].astype("int64")

        validator = SchemaValidator()
        result = validator.validate(df, sample_schema)

        assert "passed" in str(result).lower()


class TestEventTimestampValidation:
    """Tests for event timestamp validation."""

    def test_valid_event_timestamp(self) -> None:
        """Test valid event timestamp column."""
        schema = FeatureSchema(
            name="events",
            version="1.0.0",
            primary_keys=["event_id"],
            event_timestamp_column="event_time",
            columns=[
                FeatureColumn(name="event_id", dtype=DataType.STRING),
                FeatureColumn(name="event_time", dtype=DataType.DATETIME),
            ],
        )

        df = pd.DataFrame({
            "event_id": ["e1", "e2"],
            "event_time": pd.to_datetime(["2024-01-01", "2024-01-02"]),
        })

        validator = SchemaValidator()
        result = validator.validate(df, schema)

        assert result.is_valid

    def test_missing_event_timestamp_fails(self) -> None:
        """Test that missing event timestamp column fails."""
        schema = FeatureSchema(
            name="events",
            version="1.0.0",
            primary_keys=["event_id"],
            event_timestamp_column="event_time",
            columns=[
                FeatureColumn(name="event_id", dtype=DataType.STRING),
                FeatureColumn(name="event_time", dtype=DataType.DATETIME),
            ],
        )

        df = pd.DataFrame({
            "event_id": ["e1", "e2"],
            # missing event_time
        })

        validator = SchemaValidator()
        result = validator.validate(df, schema)

        assert not result.is_valid

    def test_wrong_event_timestamp_type_fails(self) -> None:
        """Test that wrong event timestamp type fails."""
        schema = FeatureSchema(
            name="events",
            version="1.0.0",
            primary_keys=["event_id"],
            event_timestamp_column="event_time",
            columns=[
                FeatureColumn(name="event_id", dtype=DataType.STRING),
                FeatureColumn(name="event_time", dtype=DataType.DATETIME),
            ],
        )

        df = pd.DataFrame({
            "event_id": ["e1", "e2"],
            "event_time": ["2024-01-01", "2024-01-02"],  # string, not datetime
        })

        validator = SchemaValidator()
        result = validator.validate(df, schema)

        assert not result.is_valid
        assert any("timestamp" in e.message.lower() for e in result.errors)