# Architecture Decision Records

## ADR-001: DVC as Version Control Backend

**Status:** Accepted

**Context:** Need version control for large feature files (parquet).

**Decision:** Use DVC (Data Version Control) for tracking feature files.

**Rationale:**
- Git-like workflow familiar to developers
- Supports multiple storage backends (S3, GCS, Azure)
- Lightweight .dvc pointer files in Git
- Built-in caching and deduplication

---

## ADR-002: Pydantic for Schema Validation

**Status:** Accepted

**Context:** Need robust schema definition and validation.

**Decision:** Use Pydantic v2 for all data models.

**Rationale:**
- Type hints with runtime validation
- Automatic serialization/deserialization
- Immutable models with `frozen=True`
- Clear error messages

---

## ADR-003: Domain-Oriented Feature Organization

**Status:** Accepted

**Context:** Need logical organization for features.

**Decision:** Organize features by business domain (customer, transaction, etc.).

**Rationale:**
- Clear ownership boundaries
- Easier discovery and navigation
- Schema per domain simplifies validation
- Aligns with domain-driven design

---

## ADR-004: YAML for Configuration

**Status:** Accepted

**Context:** Need human-readable configuration format.

**Decision:** Use YAML for schemas, registry, and configuration.

**Rationale:**
- Human-readable and editable
- Supports comments
- Good Git diff experience
- Wide tooling support