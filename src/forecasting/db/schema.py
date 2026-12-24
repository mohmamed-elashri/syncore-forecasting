"""SQLite DDL, version guarding, DDL hash verification, and migration for SYNCORE Part A."""

from __future__ import annotations

from functools import lru_cache
import hashlib
from pathlib import Path
import sqlite3
from typing import Any

__all__ = [
    "DB_SCHEMA_VERSION",
    "DB_USER_VERSION",
    "DB_DDL_SHA256",
    "SchemaVersionError",
    "is_memory_path",
    "connect_db",
    "init_connection",
    "init_db",
    "migrate_db",
]

DB_SCHEMA_VERSION = "0.3.3"
DB_USER_VERSION: int = 3
DEFAULT_BUSY_TIMEOUT_MS: int = 5000
DEFAULT_CONNECT_TIMEOUT_SECONDS: float = 5.0


class SchemaVersionError(ValueError):
    """Raised when an existing SQLite database schema version or DDL hash does not match."""


_SCHEMA_META_DDL = """
    CREATE TABLE IF NOT EXISTS schema_meta (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL
    )
"""

_DAILY_SALES_PANEL_DDL_TEMPLATE = """
    CREATE TABLE IF NOT EXISTS {table_name} (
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
        CHECK(gross_sales_qty >= 0 AND unit_price >= 0),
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
"""

_DAILY_SALES_PANEL_INDEX_DDL = """
    CREATE INDEX IF NOT EXISTS idx_daily_sales_panel_lookup
    ON daily_sales_panel (dataset_id, product_id, warehouse_id, date)
"""

_STOCK_MOVEMENTS_DDL_TEMPLATE = """
    CREATE TABLE IF NOT EXISTS {table_name} (
        movement_id INTEGER PRIMARY KEY AUTOINCREMENT,
        event_date TEXT NOT NULL,
        product_id TEXT NOT NULL,
        warehouse_id TEXT NOT NULL,
        event_type TEXT NOT NULL CHECK(
            event_type IN ('confirmed_receipt', 'transfer_in', 'transfer_out', 'other_outflow')
        ),
        quantity TEXT NOT NULL,
        reference TEXT NOT NULL CHECK(length(trim(reference)) > 0),
        UNIQUE (event_date, product_id, warehouse_id, event_type, reference)
    )
"""

_STOCK_MOVEMENTS_INDEX_DDL = """
    CREATE INDEX IF NOT EXISTS idx_stock_movements_lookup
    ON stock_movements (product_id, warehouse_id, event_date)
"""

_GRN_HISTORY_DDL_TEMPLATE = """
    CREATE TABLE IF NOT EXISTS {table_name} (
        grn_id INTEGER PRIMARY KEY AUTOINCREMENT,
        grn_reference TEXT NOT NULL CHECK(length(trim(grn_reference)) > 0),
        po_date TEXT NOT NULL,
        grn_date TEXT NOT NULL,
        product_id TEXT NOT NULL,
        warehouse_id TEXT NOT NULL,
        supplier_id TEXT NOT NULL DEFAULT '',
        quantity TEXT CHECK(
            quantity IS NULL OR (length(trim(quantity)) > 0 AND CAST(quantity AS REAL) >= 0)
        ),
        UNIQUE (grn_reference, po_date, grn_date, product_id, warehouse_id, supplier_id)
    )
"""

_GRN_HISTORY_INDEX_DDL = """
    CREATE INDEX IF NOT EXISTS idx_grn_history_lookup
    ON grn_history (product_id, warehouse_id, grn_date)
"""

_NON_REBUILT_DDL_STATEMENTS: tuple[str, ...] = (
    _SCHEMA_META_DDL,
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

_DDL_STATEMENTS: tuple[str, ...] = (
    _SCHEMA_META_DDL,
    _NON_REBUILT_DDL_STATEMENTS[1],  # panel_runs
    _DAILY_SALES_PANEL_DDL_TEMPLATE.format(table_name="daily_sales_panel"),
    _DAILY_SALES_PANEL_INDEX_DDL,
    _NON_REBUILT_DDL_STATEMENTS[2],  # inventory_snapshots
    _NON_REBUILT_DDL_STATEMENTS[3],  # idx_inventory_snapshots_item
    _NON_REBUILT_DDL_STATEMENTS[4],  # item_policies
    _STOCK_MOVEMENTS_DDL_TEMPLATE.format(table_name="stock_movements"),
    _STOCK_MOVEMENTS_INDEX_DDL,
    _GRN_HISTORY_DDL_TEMPLATE.format(table_name="grn_history"),
    _GRN_HISTORY_INDEX_DDL,
    _NON_REBUILT_DDL_STATEMENTS[5],  # forecasts
    _NON_REBUILT_DDL_STATEMENTS[6],  # idx_forecasts_lookup
    _NON_REBUILT_DDL_STATEMENTS[7],  # recommendations
    _NON_REBUILT_DDL_STATEMENTS[8],  # idx_recommendations_lookup
)


def _canonicalize_ddl(statements: tuple[str, ...]) -> str:
    return "\n".join(" ".join(stmt.split()) for stmt in statements)


def _canonicalize_master_sql(obj_type: str, name: str, sql: str | None) -> str:
    """Normalize whitespace and SQLite's ``ALTER TABLE RENAME`` identifier quoting."""
    normalized = " ".join((sql or "").split())
    prefix_quoted = f'CREATE {obj_type.upper()} "{name}"'
    prefix_plain = f"CREATE {obj_type.upper()} {name}"
    if normalized.upper().startswith(prefix_quoted.upper()):
        normalized = prefix_plain + normalized[len(prefix_quoted) :]
    return normalized


def _compute_live_ddl_sha256(conn: sqlite3.Connection) -> str:
    """Return a canonical SHA-256 fingerprint of the live schema in ``sqlite_master``."""
    rows = conn.execute(
        """
        SELECT type, name, tbl_name, sql
        FROM sqlite_master
        WHERE name NOT LIKE 'sqlite_%'
        ORDER BY type, name
        """
    ).fetchall()
    canonical_rows = [
        f"{row[0]}|{row[1]}|{row[2]}|{_canonicalize_master_sql(str(row[0]), str(row[1]), row[3])}"
        for row in rows
    ]
    return hashlib.sha256("\n".join(canonical_rows).encode("utf-8")).hexdigest()


@lru_cache(maxsize=1)
def _reference_live_ddl_sha256(statements: tuple[str, ...]) -> str:
    """Compute the live ``sqlite_master`` fingerprint of a fresh reference v3 schema."""
    ref_conn = sqlite3.connect(":memory:")
    try:
        for stmt in statements:
            ref_conn.execute(stmt)
        return _compute_live_ddl_sha256(ref_conn)
    finally:
        ref_conn.close()


DB_DDL_SHA256: str = hashlib.sha256(
    _canonicalize_ddl(_DDL_STATEMENTS).encode("utf-8")
).hexdigest()


def is_memory_path(db_path: Path | str) -> bool:
    """Return True when ``db_path`` refers to an in-memory SQLite database."""
    return str(db_path) == ":memory:"


def _configure_connection(conn: sqlite3.Connection, *, is_memory: bool) -> None:
    conn.row_factory = sqlite3.Row
    conn.execute(f"PRAGMA busy_timeout = {DEFAULT_BUSY_TIMEOUT_MS};")
    conn.execute("PRAGMA foreign_keys = ON;")
    if not is_memory:
        conn.execute("PRAGMA journal_mode = WAL;")


def _list_user_tables(conn: sqlite3.Connection) -> list[str]:
    return [
        str(row[0])
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
    ]


def _write_schema_meta(conn: sqlite3.Connection) -> None:
    conn.executemany(
        """
        INSERT INTO schema_meta (key, value) VALUES (?, ?)
        ON CONFLICT(key) DO UPDATE SET value = excluded.value
        """,
        [
            ("ddl_sha256", DB_DDL_SHA256),
            ("schema_version", DB_SCHEMA_VERSION),
            ("user_version", str(DB_USER_VERSION)),
        ],
    )


def _verify_ddl_hash(conn: sqlite3.Connection, existing_tables: list[str]) -> None:
    if "schema_meta" not in existing_tables:
        raise SchemaVersionError(
            f"SQLite DDL drift detected for DB_USER_VERSION={DB_USER_VERSION}: "
            "missing 'schema_meta' table. DDL was modified without a version bump."
        )
    row = conn.execute(
        "SELECT value FROM schema_meta WHERE key = 'ddl_sha256'"
    ).fetchone()
    stored_hash = None if row is None else str(row[0])
    if stored_hash != DB_DDL_SHA256:
        raise SchemaVersionError(
            f"SQLite DDL drift detected for DB_USER_VERSION={DB_USER_VERSION} "
            f"(schema {DB_SCHEMA_VERSION}): stored ddl_sha256={stored_hash!r} "
            f"does not match expected {DB_DDL_SHA256!r}. "
            "DDL changed without a version bump."
        )

    live_hash = _compute_live_ddl_sha256(conn)
    expected_live_hash = _reference_live_ddl_sha256(_DDL_STATEMENTS)
    if live_hash != expected_live_hash:
        raise SchemaVersionError(
            f"SQLite DDL drift detected for DB_USER_VERSION={DB_USER_VERSION} "
            f"(schema {DB_SCHEMA_VERSION}): live sqlite_master schema fingerprint "
            f"{live_hash!r} does not match expected v{DB_USER_VERSION} reference "
            f"{expected_live_hash!r}."
        )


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
    """Validate ``PRAGMA user_version`` and DDL hash, and apply idempotent DDL on an open connection."""
    _configure_connection(conn, is_memory=is_memory)

    current_version = int(conn.execute("PRAGMA user_version;").fetchone()[0])
    existing_tables = _list_user_tables(conn)

    if current_version == 0 and existing_tables:
        raise SchemaVersionError(
            "Detected legacy unversioned SQLite database (PRAGMA user_version=0) with "
            f"existing tables {sorted(existing_tables)}. Expected DB_USER_VERSION="
            f"{DB_USER_VERSION} (schema {DB_SCHEMA_VERSION}); call migrate_db(db_path) to upgrade."
        )
    if 0 < current_version < DB_USER_VERSION:
        raise SchemaVersionError(
            f"Outdated SQLite schema version: found PRAGMA user_version={current_version}, "
            f"expected {DB_USER_VERSION} (schema {DB_SCHEMA_VERSION}). "
            "Call migrate_db(db_path) to upgrade."
        )
    if current_version > DB_USER_VERSION:
        raise SchemaVersionError(
            f"Unsupported future SQLite schema version: found PRAGMA user_version={current_version}, "
            f"expected {DB_USER_VERSION} (schema {DB_SCHEMA_VERSION}). "
            "Upgrade the application before opening this database."
        )

    if current_version == DB_USER_VERSION:
        _verify_ddl_hash(conn, existing_tables)
        with conn:
            for stmt in _DDL_STATEMENTS:
                conn.execute(stmt)
        return

    # Fresh database (current_version == 0 and no user tables)
    with conn:
        for stmt in _DDL_STATEMENTS:
            conn.execute(stmt)
        _write_schema_meta(conn)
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


def _rebuild_daily_sales_panel(conn: sqlite3.Connection) -> None:
    tmp_name = "daily_sales_panel__v3_tmp"
    conn.execute(f"DROP TABLE IF EXISTS {tmp_name}")
    conn.execute(_DAILY_SALES_PANEL_DDL_TEMPLATE.format(table_name=tmp_name))
    conn.execute(
        f"""
        INSERT INTO {tmp_name} (
            dataset_id, date, product_id, warehouse_id, category_id,
            gross_sales_qty, returned_qty, net_sales_qty, unit_price,
            stockout_flag, availability, is_returns_observed, is_inventory_observed
        )
        SELECT
            dataset_id, date, product_id, warehouse_id, category_id,
            gross_sales_qty, returned_qty, net_sales_qty, unit_price,
            stockout_flag, availability, is_returns_observed, is_inventory_observed
        FROM daily_sales_panel
        """
    )
    conn.execute("DROP TABLE daily_sales_panel")
    conn.execute(f"ALTER TABLE {tmp_name} RENAME TO daily_sales_panel")
    conn.execute(_DAILY_SALES_PANEL_INDEX_DDL)


def _rebuild_stock_movements(conn: sqlite3.Connection) -> None:
    tmp_name = "stock_movements__v3_tmp"
    conn.execute(f"DROP TABLE IF EXISTS {tmp_name}")
    conn.execute(_STOCK_MOVEMENTS_DDL_TEMPLATE.format(table_name=tmp_name))
    conn.execute(
        f"""
        INSERT INTO {tmp_name} (
            movement_id, event_date, product_id, warehouse_id,
            event_type, quantity, reference
        )
        SELECT
            movement_id,
            event_date,
            product_id,
            warehouse_id,
            event_type,
            quantity,
            CASE
                WHEN reference IS NULL OR length(trim(reference)) = 0
                    THEN 'LEGACY_MOV_' || movement_id
                WHEN (
                    SELECT COUNT(*)
                    FROM stock_movements s2
                    WHERE s2.event_date = stock_movements.event_date
                      AND s2.product_id = stock_movements.product_id
                      AND s2.warehouse_id = stock_movements.warehouse_id
                      AND s2.event_type = stock_movements.event_type
                      AND s2.reference = stock_movements.reference
                      AND s2.movement_id < stock_movements.movement_id
                ) > 0
                    THEN reference || '__LEGACY_MOV_' || movement_id
                ELSE reference
            END
        FROM stock_movements
        ORDER BY movement_id ASC
        """
    )
    conn.execute("DROP TABLE stock_movements")
    conn.execute(f"ALTER TABLE {tmp_name} RENAME TO stock_movements")
    conn.execute(_STOCK_MOVEMENTS_INDEX_DDL)


def _rebuild_grn_history(conn: sqlite3.Connection) -> None:
    tmp_name = "grn_history__v3_tmp"
    existing_cols = {
        str(row[1]) for row in conn.execute("PRAGMA table_info(grn_history)").fetchall()
    }
    has_grn_ref = "grn_reference" in existing_cols
    has_qty = "quantity" in existing_cols

    if has_grn_ref:
        grn_ref_expr = """
            CASE
                WHEN grn_reference IS NULL OR length(trim(grn_reference)) = 0
                    THEN 'LEGACY_GRN_' || grn_id
                ELSE grn_reference
            END
        """
    else:
        grn_ref_expr = "'LEGACY_GRN_' || grn_id"

    qty_expr = "quantity" if has_qty else "NULL"

    conn.execute(f"DROP TABLE IF EXISTS {tmp_name}")
    conn.execute(_GRN_HISTORY_DDL_TEMPLATE.format(table_name=tmp_name))
    conn.execute(
        f"""
        INSERT INTO {tmp_name} (
            grn_id, grn_reference, po_date, grn_date,
            product_id, warehouse_id, supplier_id, quantity
        )
        SELECT
            grn_id,
            {grn_ref_expr},
            po_date,
            grn_date,
            product_id,
            warehouse_id,
            supplier_id,
            {qty_expr}
        FROM grn_history
        ORDER BY grn_id ASC
        """
    )
    conn.execute("DROP TABLE grn_history")
    conn.execute(f"ALTER TABLE {tmp_name} RENAME TO grn_history")
    conn.execute(_GRN_HISTORY_INDEX_DDL)


def migrate_db(db_path: Path | str) -> dict[str, Any]:
    """Atomically migrate a legacy (v0/v1/v2) SYNCORE SQLite database to ``DB_USER_VERSION=3``.

    * Idempotent when called on an already-current v3 database (verifies DDL hash).
    * Raises :class:`SchemaVersionError` on unsupported future versions (``> 3``) or DDL drift.
    * Uses ``PRAGMA foreign_keys = OFF`` outside the transaction during table rebuilds, runs
      ``PRAGMA foreign_key_check`` before ``COMMIT``, and restores ``PRAGMA foreign_keys = ON``.
    """
    if is_memory_path(db_path):
        raise ValueError("migrate_db requires a file-backed SQLite database path, not ':memory:'.")

    path = Path(db_path)
    if not path.is_file():
        raise FileNotFoundError(f"SQLite database file not found: {path}")

    # isolation_level=None gives explicit transaction control so PRAGMA foreign_keys = OFF/ON
    # executes outside any active transaction (SQLite ignores it inside a transaction).
    conn = sqlite3.connect(
        str(path),
        timeout=DEFAULT_CONNECT_TIMEOUT_SECONDS,
        isolation_level=None,
    )
    conn.row_factory = sqlite3.Row
    try:
        conn.execute(f"PRAGMA busy_timeout = {DEFAULT_BUSY_TIMEOUT_MS};")
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA foreign_keys = ON;")

        current_version = int(conn.execute("PRAGMA user_version;").fetchone()[0])
        existing_tables = _list_user_tables(conn)

        if current_version > DB_USER_VERSION:
            raise SchemaVersionError(
                f"Cannot migrate unsupported future SQLite schema version "
                f"PRAGMA user_version={current_version} (expected <= {DB_USER_VERSION})."
            )

        if current_version == DB_USER_VERSION:
            _verify_ddl_hash(conn, existing_tables)
            return {
                "db_path": str(path),
                "from_version": current_version,
                "to_version": DB_USER_VERSION,
                "schema_version": DB_SCHEMA_VERSION,
                "ddl_sha256": DB_DDL_SHA256,
                "migrated": False,
                "rebuilt_tables": [],
            }

        if current_version == 0 and not existing_tables:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                for stmt in _DDL_STATEMENTS:
                    conn.execute(stmt)
                _write_schema_meta(conn)
                conn.execute(f"PRAGMA user_version = {DB_USER_VERSION};")
                conn.execute("COMMIT;")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise
            return {
                "db_path": str(path),
                "from_version": 0,
                "to_version": DB_USER_VERSION,
                "schema_version": DB_SCHEMA_VERSION,
                "ddl_sha256": DB_DDL_SHA256,
                "migrated": True,
                "rebuilt_tables": [],
            }

        rebuilt_tables: list[str] = []
        conn.execute("PRAGMA foreign_keys = OFF;")
        conn.execute("BEGIN IMMEDIATE;")
        try:
            for stmt in _NON_REBUILT_DDL_STATEMENTS:
                conn.execute(stmt)

            if "daily_sales_panel" in existing_tables:
                _rebuild_daily_sales_panel(conn)
                rebuilt_tables.append("daily_sales_panel")
            else:
                conn.execute(
                    _DAILY_SALES_PANEL_DDL_TEMPLATE.format(table_name="daily_sales_panel")
                )
                conn.execute(_DAILY_SALES_PANEL_INDEX_DDL)

            if "stock_movements" in existing_tables:
                _rebuild_stock_movements(conn)
                rebuilt_tables.append("stock_movements")
            else:
                conn.execute(
                    _STOCK_MOVEMENTS_DDL_TEMPLATE.format(table_name="stock_movements")
                )
                conn.execute(_STOCK_MOVEMENTS_INDEX_DDL)

            if "grn_history" in existing_tables:
                _rebuild_grn_history(conn)
                rebuilt_tables.append("grn_history")
            else:
                conn.execute(_GRN_HISTORY_DDL_TEMPLATE.format(table_name="grn_history"))
                conn.execute(_GRN_HISTORY_INDEX_DDL)

            _write_schema_meta(conn)
            conn.execute(f"PRAGMA user_version = {DB_USER_VERSION};")

            fk_violations = conn.execute("PRAGMA foreign_key_check;").fetchall()
            if fk_violations:
                sample = [tuple(row) for row in fk_violations[:5]]
                raise sqlite3.IntegrityError(
                    f"Foreign key check failed during schema migration: {sample}"
                )

            conn.execute("COMMIT;")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.execute("PRAGMA foreign_keys = ON;")

        return {
            "db_path": str(path),
            "from_version": current_version,
            "to_version": DB_USER_VERSION,
            "schema_version": DB_SCHEMA_VERSION,
            "ddl_sha256": DB_DDL_SHA256,
            "migrated": True,
            "rebuilt_tables": rebuilt_tables,
        }
    finally:
        conn.close()
