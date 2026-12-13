"""Owned index-format version, independent of package release versions.

The native backend keeps equal copies in src/db/duckdb_backend/schema.rs;
tests/contracts/test_index_format_parity.py fails when they drift.
"""

INDEX_FORMAT_VERSION = 1
# Databases created before the format was stamped carry no version row.
LEGACY_INDEX_FORMAT_VERSION = 1
