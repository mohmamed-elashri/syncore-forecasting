"""SQLite DDL, version guarding, and connection initialization for SYNCORE Part A."""

from __future__ import annotations

from pathlib import Path
import sqlite3

__all__ = [
    "DB_SCHEMA_VERSION",
    "DB_USER_VERSION",
    "SchemaVersionError",
    "is_memory_path",
    "connect_db",
    "init_connection",
    "init_db",
]

DB_SCHEMA_VERSION = "0.3.2"
DB_USER_VERSION: int = 2
DEFAULT_BUSY_TIMEOUT_MS: int = 5000
DEFAULT_CONNECT_TIMEOUT_SECONDS: float = 5.0


class SchemaVersionError(ValueError):
    """Raised when an existing SQLite database schema version does not match ``DB_USER_VERSION``."""


_DDL_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS panel_runs (
        dataset_id TEXT PRIMARY KEY,
        contract_version TEXT NOT NULL,
        source TEXT,
        source_file TEXT,
        row_count INTEGER NOT NULL,
        updated_at TEXT NOT NULL,
        metadata_json TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS daily_sales_panel (
        dataset_id TEXT NOT NULL,
        date TEXT NOT NULL,
        product_id TEXT NOT NULL,
        warehouse_id TEXT NOT NULL,
        category_id TEXT NOT NULL,
        gross_sales_qty REAL NOT NULL,
        returned_qty REAL,
        net_sales_qty REAL,
        unit_price REAL NOT NULL,
        stockout_flag INTEGER CHECK(stockout_flag IN (0, 1)),
        availability REAL,
        is_returns_observed INTEGER NOT NULL CHECK(is_returns_observed IN (0, 1)),
        is_inventory_observed INTEGER NOT NULL CHECK(is_inventory_observed IN (0, 1)),
        CHECK(gross_sales_qty >= 0 AND unit_price > 0),
        CHECK(
            is_returns_observed != 0
            OR (returned_qty IS NULL AND net_sales_qty IS NULL)
        ),
        CHECK(
            is_returns_observed != 1
            OR (
                returned_qty IS NOT NULL
                AND net_sales_qty IS NOT NULL
                AND returned_qty >= 0
                AND ABS(net_sales_qty - (gross_sales_qty - returned_qty)) <= 1e-6
            )
        ),
        CHECK(
            is_inventory_observed != 0
            OR (availability IS NULL AND stockout_flag IS NULL)
        ),
        CHECK(
            is_inventory_observed != 1
            OR (
                availability IS NOT NULL
                AND stockout_flag IS NOT NULL
                AND availability >= 0.0
                AND availability <= 1.0
            )
        ),
        CHECK(
            is_inventory_observed = 0
            OR (
                (availability = 0.0 AND stockout_flag = 1)
                OR (availability > 0.0 AND stockout_flag = 0)
            )
        ),
        PRIMARY KEY (dataset_id, date, product_id, warehouse_id),
        FOREIGN KEY (dataset_id) REFERENCES panel_runs(dataset_id) ON DELETE CASCADE
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_daily_sales_panel_lookup
    ON daily_sales_panel (dataset_id, product_id, warehouse_id, date)
    """,
    """
    CREATE TABLE IF NOT EXISTS inventory_snapshots (
        date TEXT NOT NULL,
        product_id TEXT NOT NULL,
        warehouse_id TEXT NOT NULL,
        on_hand TEXT NOT NULL,
        reserved TEXT NOT NULL,
        quarantined TEXT NOT NULL,
        expired_non_sellable TEXT NOT NULL,
        availability REAL,
        PRIMARY KEY (date, product_id, warehouse_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_inventory_snapshots_item
    ON inventory_snapshots (product_id, warehouse_id, date)
    """,
    """
    CREATE TABLE IF NOT EXISTS item_policies (
        product_id TEXT NOT NULL,
        warehouse_id TEXT NOT NULL,
        static_lead_time_days TEXT NOT NULL,
        supplier_id TEXT NOT NULL DEFAULT '',
        pack_size TEXT NOT NULL DEFAULT '1.0000',
        min_order_qty TEXT NOT NULL DEFAULT '0.0000',
        max_order_qty TEXT,
        min_target_stock TEXT,
        max_target_stock TEXT,
        review_period_days TEXT NOT NULL DEFAULT '7.0000',
        unit_cost TEXT,
        currency TEXT NOT NULL DEFAULT 'EGP',
        PRIMARY KEY (product_id, warehouse_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS stock_movements (
        movement_id INTEGER PRIMARY KEY AUTOINCREMENT,
        event_date TEXT NOT NULL,
        product_id TEXT NOT NULL,
        warehouse_id TEXT NOT NULL,
        event_type TEXT NOT NULL CHECK(
            event_type IN ('confirmed_receipt', 'transfer_in', 'transfer_out', 'other_outflow')
        ),
        quantity TEXT NOT NULL,
        reference TEXT NOT NULL DEFAULT '',
        UNIQUE (event_date, product_id, warehouse_id, event_type, quantity, reference)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_stock_movements_lookup
    ON stock_movements (product_id, warehouse_id, event_date)
    """,
    """
    CREATE TABLE IF NOT EXISTS grn_history (
        grn_id INTEGER PRIMARY KEY AUTOINCREMENT,
        po_date TEXT NOT NULL,
        grn_date TEXT NOT NULL,
        product_id TEXT NOT NULL,
        warehouse_id TEXT NOT NULL,
        supplier_id TEXT NOT NULL DEFAULT '',
        UNIQUE (po_date, grn_date, product_id, warehouse_id, supplier_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_grn_history_lookup
    ON grn_history (product_id, warehouse_id, grn_date)
    """,
    """
    CREATE TABLE IF NOT EXISTS forecasts (
        run_id TEXT NOT NULL,
        date TEXT NOT NULL,
        product_id TEXT NOT NULL,
        warehouse_id TEXT NOT NULL,
        predicted_demand REAL NOT NULL,
        lower_bound REAL NOT NULL,
        upper_bound REAL NOT NULL,
        reorder_point REAL NOT NULL,
        is_anomaly INTEGER NOT NULL CHECK(is_anomaly IN (0, 1)),
        model_version TEXT,
        generated_at TEXT,
        CHECK(
            lower_bound >= 0
            AND predicted_demand >= lower_bound
            AND upper_bound >= predicted_demand
            AND reorder_point >= 0
        ),
        PRIMARY KEY (run_id, date, product_id, warehouse_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_forecasts_lookup
    ON forecasts (run_id, product_id, warehouse_id, date)
    """,
    """
    CREATE TABLE IF NOT EXISTS recommendations (
        run_id TEXT NOT NULL,
        item_id TEXT NOT NULL,
        warehouse_id TEXT NOT NULL,
        start_date TEXT NOT NULL,
        review_state TEXT NOT NULL,
        risk_level TEXT NOT NULL,
        suggested_order_quantity TEXT NOT NULL,
        available_to_sell TEXT NOT NULL,
        inventory_position TEXT NOT NULL,
        reorder_point TEXT NOT NULL,
        target_stock TEXT NOT NULL,
        days_of_cover TEXT,
        first_stockout_date TEXT,
        lead_time_days TEXT NOT NULL,
        lead_time_source TEXT NOT NULL,
        lead_time_confidence TEXT NOT NULL,
        estimated_order_value TEXT,
        reason_codes_json TEXT NOT NULL,
        payload_json TEXT NOT NULL,
        created_at TEXT NOT NULL,
        PRIMARY KEY (run_id, item_id, warehouse_id, start_date)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_recommendations_lookup
    ON recommendations (run_id, risk_level, start_date)
    """,
)


def is_memory_path(db_path: Path | str) -> bool:
    """Return True when ``db_path`` refers to an in-memory SQLite database."""
    return str(db_path) == ":memory:"


def _configure_connection(conn: sqlite3.Connection, *, is_memory: bool) -> None:
    conn.row_factory = sqlite3.Row
    conn.execute(f"PRAGMA busy_timeout = {DEFAULT_BUSY_TIMEOUT_MS};")
    conn.execute("PRAGMA foreign_keys = ON;")
    if not is_memory:
        conn.execute("PRAGMA journal_mode = WAL;")


def connect_db(
    db_path: Path | str,
    *,
    check_same_thread: bool = True,
) -> sqlite3.Connection:
    """Open a configured SQLite connection with foreign keys, busy_timeout, and WAL for file DBs."""
    memory = is_memory_path(db_path)
    target = ":memory:" if memory else str(Path(db_path))
    conn = sqlite3.connect(
        target,
        timeout=DEFAULT_CONNECT_TIMEOUT_SECONDS,
        check_same_thread=check_same_thread,
    )
    _configure_connection(conn, is_memory=memory)
    return conn


def init_connection(conn: sqlite3.Connection, *, is_memory: bool) -> None:
    """Validate ``PRAGMA user_version`` and apply idempotent DDL on an open connection."""
    _configure_connection(conn, is_memory=is_memory)

    current_version = int(conn.execute("PRAGMA user_version;").fetchone()[0])
    existing_tables = [
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
    ]

    if current_version == 0 and existing_tables:
        raise SchemaVersionError(
            "Detected legacy unversioned SQLite database (PRAGMA user_version=0) with "
            f"existing tables {sorted(existing_tables)}. Expected DB_USER_VERSION="
            f"{DB_USER_VERSION} (schema {DB_SCHEMA_VERSION}); rebuild or migration is required."
        )
    if current_version not in (0, DB_USER_VERSION):
        raise SchemaVersionError(
            f"SQLite schema version mismatch: found PRAGMA user_version={current_version}, "
            f"expected {DB_USER_VERSION} (schema {DB_SCHEMA_VERSION}). "
            "Rebuild or migration is required."
        )

    with conn:
        for stmt in _DDL_STATEMENTS:
            conn.execute(stmt)
        if current_version == 0:
            conn.execute(f"PRAGMA user_version = {DB_USER_VERSION};")


def init_db(db_path: Path | str) -> Path:
    """Idempotently initialize the SYNCORE SQLite database schema, indexes, and version guard."""
    memory = is_memory_path(db_path)
    path = Path(":memory:") if memory else Path(db_path)
    if not memory:
        path.parent.mkdir(parents=True, exist_ok=True)

    conn = connect_db(":memory:" if memory else path)
    try:
        init_connection(conn, is_memory=memory)
    finally:
        conn.close()
    return path
