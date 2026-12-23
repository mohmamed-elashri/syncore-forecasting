"""SQLite DDL and connection initialization for SYNCORE Part A persistence layer."""

from __future__ import annotations

from pathlib import Path
import sqlite3

__all__ = [
    "DB_SCHEMA_VERSION",
    "init_db",
]

DB_SCHEMA_VERSION = "0.3.1"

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
        reference TEXT NOT NULL DEFAULT ''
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
        supplier_id TEXT NOT NULL DEFAULT ''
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


def _is_memory_path(db_path: Path | str) -> bool:
    return str(db_path) == ":memory:"


def _configure_connection(conn: sqlite3.Connection, *, is_memory: bool) -> None:
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    if not is_memory:
        conn.execute("PRAGMA journal_mode = WAL;")


def _init_connection(conn: sqlite3.Connection, *, is_memory: bool) -> None:
    """Apply PRAGMAs and idempotent DDL on an open SQLite connection."""
    _configure_connection(conn, is_memory=is_memory)
    with conn:
        for stmt in _DDL_STATEMENTS:
            conn.execute(stmt)


def _connect_db(db_path: Path | str) -> sqlite3.Connection:
    """Open a configured SQLite connection with foreign keys (and WAL for file DBs)."""
    is_memory = _is_memory_path(db_path)
    target = ":memory:" if is_memory else str(Path(db_path))
    conn = sqlite3.connect(target)
    _configure_connection(conn, is_memory=is_memory)
    return conn


def init_db(db_path: Path | str) -> Path:
    """Idempotently initialize the SYNCORE SQLite database schema and indexes."""
    is_memory = _is_memory_path(db_path)
    path = Path(":memory:") if is_memory else Path(db_path)
    if not is_memory:
        path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(":memory:" if is_memory else str(path))
    try:
        _init_connection(conn, is_memory=is_memory)
    finally:
        conn.close()
    return path
