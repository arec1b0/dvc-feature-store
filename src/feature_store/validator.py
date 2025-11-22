"""Schema validation for feature data.

Validates DataFrame contents against defined FeatureSchema contracts.
Ensures data quality and consistency before versioning.
"""

from dataclasses import dataclass
from enum import Enum

import pandas as pd

from src.feature_store.models import DataType, FeatureSchema


class ValidationSeverity(str, Enum):
    """Severity level for validation issues."""

    ERROR = "error"
    WARNING = "warning"


@dataclass(frozen=True)
class ValidationIssue:
    """Represents a single validation issue."""

    column: str
    message: str
    severity: ValidationSeverity

    def __str__(self) -> str:
        return f"[{self.severity.value.upper()}] {self.column}: {self.message}"


@dataclass(frozen=True)
class ValidationResult:
    """Result of schema validation."""

    is_valid: bool
    issues: tuple[ValidationIssue, ...]

    @property
    def errors(self) -> list[ValidationIssue]:
        """Get only error-level issues."""
        return [i for i in self.issues if i.severity == ValidationSeverity.ERROR]

    @property
    def warnings(self) -> list[ValidationIssue]:
        """Get only warning-level issues."""
        return [i for i in self.issues if i.severity == ValidationSeverity.WARNING]

    def __str__(self) -> str:
        if self.is_valid and not self.issues:
            return "Validation passed"
        lines = [f"Validation {'passed with warnings' if self.is_valid else 'failed'}:"]
        for issue in self.issues:
            lines.append(f"  {issue}")
        return "\n".join(lines)


class SchemaValidator:
    """Validates pandas DataFrames against FeatureSchema definitions.

    Performs the following checks:
    - Required columns exist
    - No unexpected columns (optional)
    - Data types match schema
    - Primary keys are unique and non-null
    - Nullable constraints are respected
    """

    # Mapping from FeatureSchema DataType to pandas dtypes
    DTYPE_MAPPING: dict[DataType, list[str]] = {
        DataType.INT32: ["int32", "Int32"],
        DataType.INT64: ["int64", "Int64"],
        DataType.FLOAT32: ["float32", "Float32"],
        DataType.FLOAT64: ["float64", "Float64"],
        DataType.STRING: ["object", "string", "str"],
        DataType.BOOLEAN: ["bool", "boolean"],
        DataType.DATETIME: ["datetime64[ns]", "datetime64[us]", "datetime64[ms]"],
        DataType.CATEGORY: ["category"],
    }

    def __init__(self, strict_columns: bool = True) -> None:
        """Initialize validator.

        Args:
            strict_columns: If True, fail on unexpected columns.
                          If False, only warn about unexpected columns.
        """
        self._strict_columns = strict_columns

    def validate(self, df: pd.DataFrame, schema: FeatureSchema) -> ValidationResult:
        """Validate DataFrame against schema.

        Args:
            df: DataFrame to validate
            schema: Schema to validate against

        Returns:
            ValidationResult with all issues found
        """
        issues: list[ValidationIssue] = []

        # Check for missing columns
        issues.extend(self._check_missing_columns(df, schema))

        # Check for unexpected columns
        issues.extend(self._check_unexpected_columns(df, schema))

        # Check data types
        issues.extend(self._check_data_types(df, schema))

        # Check primary key constraints
        issues.extend(self._check_primary_keys(df, schema))

        # Check nullable constraints
        issues.extend(self._check_nullable_constraints(df, schema))

        # Check event timestamp if defined
        if schema.event_timestamp_column:
            issues.extend(self._check_event_timestamp(df, schema))

        has_errors = any(i.severity == ValidationSeverity.ERROR for i in issues)

        return ValidationResult(
            is_valid=not has_errors,
            issues=tuple(issues),
        )

    def _check_missing_columns(
        self, df: pd.DataFrame, schema: FeatureSchema
    ) -> list[ValidationIssue]:
        """Check for columns defined in schema but missing from DataFrame."""
        issues: list[ValidationIssue] = []
        df_columns = set(df.columns)

        for col in schema.columns:
            if col.name not in df_columns:
                issues.append(
                    ValidationIssue(
                        column=col.name,
                        message="Column defined in schema but missing from DataFrame",
                        severity=ValidationSeverity.ERROR,
                    )
                )

        return issues

    def _check_unexpected_columns(
        self, df: pd.DataFrame, schema: FeatureSchema
    ) -> list[ValidationIssue]:
        """Check for columns in DataFrame but not defined in schema."""
        issues: list[ValidationIssue] = []
        schema_columns = set(schema.column_names())

        for col in df.columns:
            if col not in schema_columns:
                severity = (
                    ValidationSeverity.ERROR
                    if self._strict_columns
                    else ValidationSeverity.WARNING
                )
                issues.append(
                    ValidationIssue(
                        column=col,
                        message="Column present in DataFrame but not defined in schema",
                        severity=severity,
                    )
                )

        return issues

    def _check_data_types(
        self, df: pd.DataFrame, schema: FeatureSchema
    ) -> list[ValidationIssue]:
        """Check that column data types match schema definitions."""
        issues: list[ValidationIssue] = []

        for col in schema.columns:
            if col.name not in df.columns:
                continue

            actual_dtype = str(df[col.name].dtype)
            expected_dtypes = self.DTYPE_MAPPING.get(col.dtype, [])

            if not any(actual_dtype.startswith(exp) for exp in expected_dtypes):
                issues.append(
                    ValidationIssue(
                        column=col.name,
                        message=f"Type mismatch: expected {col.dtype.value}, got {actual_dtype}",
                        severity=ValidationSeverity.ERROR,
                    )
                )

        return issues

    def _check_primary_keys(
        self, df: pd.DataFrame, schema: FeatureSchema
    ) -> list[ValidationIssue]:
        """Check primary key uniqueness and non-null constraints."""
        issues: list[ValidationIssue] = []

        # Check all primary key columns exist
        missing_pks = [pk for pk in schema.primary_keys if pk not in df.columns]
        if missing_pks:
            for pk in missing_pks:
                issues.append(
                    ValidationIssue(
                        column=pk,
                        message="Primary key column missing from DataFrame",
                        severity=ValidationSeverity.ERROR,
                    )
                )
            return issues

        # Check for nulls in primary keys
        for pk in schema.primary_keys:
            null_count = df[pk].isna().sum()
            if null_count > 0:
                issues.append(
                    ValidationIssue(
                        column=pk,
                        message=f"Primary key contains {null_count} null values",
                        severity=ValidationSeverity.ERROR,
                    )
                )

        # Check uniqueness of composite primary key
        if len(schema.primary_keys) > 0:
            duplicate_count = df.duplicated(subset=schema.primary_keys).sum()
            if duplicate_count > 0:
                pk_str = ", ".join(schema.primary_keys)
                issues.append(
                    ValidationIssue(
                        column=pk_str,
                        message=f"Primary key has {duplicate_count} duplicate rows",
                        severity=ValidationSeverity.ERROR,
                    )
                )

        return issues

    def _check_nullable_constraints(
        self, df: pd.DataFrame, schema: FeatureSchema
    ) -> list[ValidationIssue]:
        """Check that non-nullable columns have no null values."""
        issues: list[ValidationIssue] = []

        for col in schema.columns:
            if col.name not in df.columns:
                continue

            if not col.nullable:
                null_count = df[col.name].isna().sum()
                if null_count > 0:
                    issues.append(
                        ValidationIssue(
                            column=col.name,
                            message=f"Non-nullable column contains {null_count} null values",
                            severity=ValidationSeverity.ERROR,
                        )
                    )

        return issues

    def _check_event_timestamp(
        self, df: pd.DataFrame, schema: FeatureSchema
    ) -> list[ValidationIssue]:
        """Check event timestamp column validity."""
        issues: list[ValidationIssue] = []
        ts_col = schema.event_timestamp_column

        if ts_col and ts_col not in df.columns:
            issues.append(
                ValidationIssue(
                    column=ts_col,
                    message="Event timestamp column missing from DataFrame",
                    severity=ValidationSeverity.ERROR,
                )
            )
        elif ts_col:
            if not pd.api.types.is_datetime64_any_dtype(df[ts_col]):
                issues.append(
                    ValidationIssue(
                        column=ts_col,
                        message=f"Event timestamp must be datetime, got {df[ts_col].dtype}",
                        severity=ValidationSeverity.ERROR,
                    )
                )

        return issues