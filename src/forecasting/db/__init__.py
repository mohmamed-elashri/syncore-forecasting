"""SYNCORE Part A SQLite persistence and repository layer."""

from __future__ import annotations

from forecasting.db.erp_adapter import SQLiteERPAdapter
from forecasting.db.repository import DEFAULT_QUERY_LIMIT, SyncoreDB
from forecasting.db.schema import (
    DB_DDL_SHA256,
    DB_SCHEMA_VERSION,
    DB_USER_VERSION,
    SchemaVersionError,
    connect_db,
    init_db,
    migrate_db,
)

__all__ = [
    "DB_DDL_SHA256",
    "DB_SCHEMA_VERSION",
    "DB_USER_VERSION",
    "DEFAULT_QUERY_LIMIT",
    "SQLiteERPAdapter",
    "SchemaVersionError",
    "SyncoreDB",
    "connect_db",
    "init_db",
    "migrate_db",
]
