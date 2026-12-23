"""SYNCORE Part A SQLite persistence and repository layer."""

from __future__ import annotations

from forecasting.db.erp_adapter import SQLiteERPAdapter
from forecasting.db.repository import SyncoreDB
from forecasting.db.schema import (
    DB_SCHEMA_VERSION,
    DB_USER_VERSION,
    SchemaVersionError,
    connect_db,
    init_db,
)

__all__ = [
    "DB_SCHEMA_VERSION",
    "DB_USER_VERSION",
    "SchemaVersionError",
    "connect_db",
    "init_db",
    "SyncoreDB",
    "SQLiteERPAdapter",
]
