"""Generic, read-only data quality profiler for the analytics database."""

from __future__ import annotations

import os
import re
import sys
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import psycopg2
from psycopg2 import sql


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "metrics.yaml"
DATE_TYPES = {"date", "timestamp without time zone", "timestamp with time zone"}
ACTIVE_STATES = {"active", "current", "enabled", "live"}
PENDING_STATES = {"pending", "scheduled", "trial"}
TERMINAL_STATES = {"cancelled", "canceled", "closed", "ended", "expired", "deleted", "terminated", "inactive"}
OPEN_STATES = {"open", "unpaid"}
TEST_NAME = re.compile(r"(?:test|demo|internal|sandbox|sample|example)|\bqa\b", re.I)
TEST_EMAIL_LOCAL = re.compile(r"(?:test|demo|internal|sandbox|sample)|\bqa\b", re.I)
TEST_EMAIL_DOMAIN = re.compile(r"(^|\.)(test|internal|example|invalid|localhost|local)(\.|$)", re.I)
LIFECYCLE_WORDS = ("cancel", "close", "end", "delete", "expire", "revoke", "terminate", "deactiv")


@dataclass(frozen=True)
class Column:
    name: str
    data_type: str
    nullable: bool


@dataclass(frozen=True)
class Finding:
    severity: str
    code: str
    relation: str
    detail: str


def as_of_date() -> date:
    """Read the simple top-level date setting without a YAML dependency."""
    match = re.search(r"(?m)^as_of_date:\s*(\d{4}-\d{2}-\d{2})\s*$", CONFIG.read_text(encoding="utf-8"))
    if not match:
        raise ValueError(f"as_of_date is missing or invalid in {CONFIG}")
    return date.fromisoformat(match.group(1))


def normalize(value: object) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    return re.sub(r"\s+", " ", text).strip()


def quote(name: str) -> sql.Identifier:
    return sql.Identifier(name)


def fetch_all(conn, statement, params=None):
    with conn.cursor() as cursor:
        cursor.execute(statement, params)
        return cursor.fetchall()


def read_catalog(conn):
    rows = fetch_all(conn, """
        SELECT table_name, column_name, data_type, is_nullable
        FROM information_schema.columns
        WHERE table_schema = 'public'
        ORDER BY table_name, ordinal_position
    """)
    tables = defaultdict(dict)
    for table, name, data_type, nullable in rows:
        tables[table][name] = Column(name, data_type, nullable == "YES")
    # key_column_usage is visible to the read-only role even when table_constraints
    # hides constraint metadata; PostgreSQL's default primary-key names end in _pkey.
    pk_rows = fetch_all(conn, """
        SELECT table_name, column_name
        FROM information_schema.key_column_usage
        WHERE table_schema = 'public' AND constraint_name LIKE '%\\_pkey' ESCAPE '\\'
    """)
    primary_keys = defaultdict(set)
    for table, column in pk_rows:
        primary_keys[table].add(column)
    return tables, primary_keys


def add(findings, severity, code, relation, detail):
    findings.append(Finding(severity, code, relation, detail))


def entity_specs(tables, primary_keys):
    """Find entity-like relations from columns rather than planted table IDs."""
    specs = []
    for table, columns in tables.items():
        names = [name for name in columns if name == "name" or name.endswith("_name")]
        emails = [name for name in columns if name == "email" or name.endswith("_email")]
        ids = sorted(primary_keys.get(table, set()))
        if ids and (names or emails) and (emails or any(token in table for token in ("customer", "account", "user", "client"))):
            specs.append((table, ids[0], names[0] if names else None, emails[0] if emails else None))
    return specs


def profile_test_like_and_duplicates(conn, tables, primary_keys, findings):
    for table, key_col, name_col, email_col in entity_specs(tables, primary_keys):
        selected = [key_col] + ([name_col] if name_col else []) + ([email_col] if email_col else [])
        stmt = sql.SQL("SELECT {cols} FROM {table}").format(
            cols=sql.SQL(", ").join(map(quote, selected)), table=quote(table))
        records = fetch_all(conn, stmt)
        name_idx = selected.index(name_col) if name_col else None
        email_idx = selected.index(email_col) if email_col else None
        test_rows = 0
        by_name = defaultdict(list)
        by_email = defaultdict(list)
        for row in records:
            name = row[name_idx] if name_idx is not None else None
            email = row[email_idx] if email_idx is not None else None
            name_norm = normalize(name)
            email_norm = normalize(email)
            is_test = bool(name and TEST_NAME.search(str(name)))
            if email:
                local, _, domain = str(email).partition("@")
                is_test = is_test or bool(TEST_EMAIL_LOCAL.search(local) or TEST_EMAIL_DOMAIN.search(domain))
            test_rows += int(is_test)
            if name_norm:
                by_name[name_norm].append(row[0])
            if email_norm:
                by_email[email_norm].append(row[0])
        if test_rows:
            add(findings, "CAVEAT", "TEST_LIKE_ENTITY", table,
                f"{test_rows} rows have test-like name or email patterns; review the population filter.")
        name_groups = [ids for ids in by_name.values() if len(ids) > 1]
        email_groups = [ids for ids in by_email.values() if len(ids) > 1]
        if name_groups:
            add(findings, "CAVEAT", "NORMALIZED_NAME_DUPLICATES", table,
                f"{len(name_groups)} normalized-name groups cover {sum(map(len, name_groups))} rows.")
        if email_groups:
            add(findings, "CAVEAT", "SHARED_EMAILS", table,
                f"{len(email_groups)} normalized-email groups cover {sum(map(len, email_groups))} rows.")


def profile_orphans(conn, tables, primary_keys, findings):
    for child, columns in tables.items():
        for column in columns:
            if not column.endswith("_id") or column in primary_keys.get(child, set()):
                continue
            targets = [table for table, keys in primary_keys.items() if column in keys and table != child]
            for target in targets:
                stmt = sql.SQL("""
                    SELECT count(*)
                    FROM {child} c LEFT JOIN {target} p ON c.{key} = p.{key}
                    WHERE c.{key} IS NOT NULL AND p.{key} IS NULL
                """).format(child=quote(child), target=quote(target), key=quote(column))
                count = fetch_all(conn, stmt)[0][0]
                if count:
                    add(findings, "CAVEAT", "ORPHAN_REFERENCE", f"{child}.{column}",
                        f"{count} non-NULL values have no matching {target}.{column}; joins can drop these rows.")


def profile_categories_and_currencies(conn, tables, findings):
    for table, columns in tables.items():
        for column, info in columns.items():
            if info.data_type not in {"text", "character varying", "character"}:
                continue
            stmt = sql.SQL("SELECT {col}::text, count(*) FROM {table} WHERE {col} IS NOT NULL GROUP BY {col}::text").format(
                col=quote(column), table=quote(table))
            values = fetch_all(conn, stmt)
            if len(values) <= 100:
                grouped = defaultdict(list)
                for raw, count in values:
                    norm = normalize(raw)
                    if norm and norm != raw:
                        grouped[norm].append((raw, count))
                collisions = [items for items in grouped.values() if len(items) > 1]
                if collisions:
                    add(findings, "CAVEAT", "CATEGORICAL_COLLISIONS", f"{table}.{column}",
                        f"{len(collisions)} case/whitespace-normalized categories have multiple raw spellings.")
            if column == "currency" or column.endswith("_currency"):
                distinct = sorted({normalize(raw).upper() for raw, _ in values if normalize(raw)})
                if len(distinct) > 1:
                    add(findings, "CAVEAT", "MIXED_CURRENCIES", f"{table}.{column}",
                        f"Contains {', '.join(distinct)}; keep monetary totals grouped by currency.")


def profile_lifecycle(conn, tables, as_of, findings):
    for table, columns in tables.items():
        status_cols = [c for c in columns if c == "status" or c.endswith("_status")]
        time_cols = [c for c, info in columns.items() if info.data_type in DATE_TYPES]
        if not status_cols or not time_cols:
            continue
        status_col = status_cols[0]
        lifecycle_cols = [c for c in time_cols if any(word in c for word in LIFECYCLE_WORDS)]
        end_cols = [c for c in time_cols if "end" in c]
        if not lifecycle_cols and not end_cols:
            continue
        selected = [status_col] + sorted(set(lifecycle_cols + end_cols))
        stmt = sql.SQL("SELECT {cols} FROM {table}").format(
            cols=sql.SQL(", ").join(map(quote, selected)), table=quote(table))
        bad = 0
        for row in fetch_all(conn, stmt):
            state = normalize(row[0])
            values = dict(zip(selected[1:], row[1:]))
            if state in ACTIVE_STATES and any(values.get(c) is not None for c in lifecycle_cols):
                bad += 1
            elif state in PENDING_STATES and any(values.get(c) is not None for c in lifecycle_cols):
                bad += 1
            elif state in ACTIVE_STATES and any(
                    isinstance(values.get(c), (date, datetime)) and values[c].date() < as_of
                    if isinstance(values.get(c), datetime) else
                    isinstance(values.get(c), date) and values[c] < as_of
                    for c in end_cols):
                bad += 1
            elif state in TERMINAL_STATES:
                state_hints = {
                    "cancelled": ("cancel",), "canceled": ("cancel",),
                    "closed": ("close",), "ended": ("end",),
                    "expired": ("expire",), "deleted": ("delete",),
                    "terminated": ("terminate",), "inactive": ("deactiv", "cancel", "close"),
                }
                matching = [c for c in lifecycle_cols
                            if any(token in c for token in state_hints.get(state, ()))]
                if matching and all(values.get(c) is None for c in matching):
                    bad += 1
        if bad:
            add(findings, "BLOCKING", "STATUS_LIFECYCLE_CONTRADICTION", table,
                f"{bad} rows pair a status with conflicting lifecycle timestamps (as of {as_of}).")


def status_family(value):
    state = normalize(value)
    if state in ACTIVE_STATES:
        return "active"
    if state in PENDING_STATES:
        return "pending"
    if state in TERMINAL_STATES:
        return "terminal"
    return None


def profile_related_statuses(conn, tables, primary_keys, findings):
    """Compare an entity status with status values on rows that reference its key."""
    priority = {"active": 3, "pending": 2, "terminal": 1}
    for parent, columns in tables.items():
        parent_status = next((c for c in columns if c == "status" or c.endswith("_status")), None)
        if not parent_status:
            continue
        for key_col in primary_keys.get(parent, set()):
            for child, child_columns in tables.items():
                if child == parent or key_col not in child_columns:
                    continue
                child_status = next((c for c in child_columns if c == "status" or c.endswith("_status")), None)
                if not child_status:
                    continue
                stmt = sql.SQL("""
                    SELECT p.{key}, p.{parent_status}, c.{child_status}
                    FROM {parent} p JOIN {child} c ON p.{key} = c.{key}
                    WHERE p.{parent_status} IS NOT NULL AND c.{child_status} IS NOT NULL
                """).format(key=quote(key_col), parent_status=quote(parent_status),
                            child_status=quote(child_status), parent=quote(parent), child=quote(child))
                by_entity = defaultdict(lambda: [None, []])
                for entity_id, stored, related in fetch_all(conn, stmt):
                    by_entity[entity_id][0] = status_family(stored)
                    family = status_family(related)
                    if family:
                        by_entity[entity_id][1].append(family)
                mismatches = 0
                for stored_family, related_families in by_entity.values():
                    if not stored_family or not related_families:
                        continue
                    derived = max(set(related_families), key=priority.get)
                    mismatches += int(stored_family != derived)
                if mismatches:
                    add(findings, "BLOCKING", "RELATED_STATUS_CONTRADICTION", f"{parent}.{parent_status} / {child}.{child_status}",
                        f"{mismatches} parent rows disagree with related status rows using active > pending > terminal priority.")


def profile_latest_period(conn, tables, as_of, findings):
    for table, columns in tables.items():
        date_cols = [c for c, info in columns.items() if info.data_type in DATE_TYPES]
        if not date_cols:
            continue
        preferred = [c for c in date_cols if any(word in c for word in ("date", "time", "timestamp"))]
        period_col = preferred[0] if preferred else date_cols[0]
        stmt = sql.SQL("SELECT max({col}) FROM {table}").format(col=quote(period_col), table=quote(table))
        latest = fetch_all(conn, stmt)[0][0]
        if latest is None:
            continue
        latest_day = latest.date() if isinstance(latest, datetime) else latest
        if latest_day < as_of:
            add(findings, "CAVEAT", "LATEST_PERIOD_BEFORE_CUTOFF", f"{table}.{period_col}",
                f"Latest observed date is {latest_day}, before the configured as-of date {as_of}.")
        status_cols = [c for c in columns if c == "status" or c.endswith("_status")]
        if not status_cols or latest_day > as_of:
            continue
        status_col = status_cols[0]
        latest_month = latest_day.replace(day=1)
        next_month = date(latest_month.year + (latest_month.month == 12), latest_month.month % 12 + 1, 1)
        stmt = sql.SQL("""
            SELECT count(*) FROM {table}
            WHERE {date_col} >= %s AND {date_col} < %s
              AND lower(btrim({status_col}::text)) = ANY(%s)
        """).format(table=quote(table), date_col=quote(period_col), status_col=quote(status_col))
        open_count = fetch_all(conn, stmt, (latest_month, next_month, list(OPEN_STATES)))[0][0]
        if open_count:
            add(findings, "CAVEAT", "OPEN_ROWS_IN_LATEST_PERIOD", table,
                f"Latest observed month {latest_month:%Y-%m} contains {open_count} open/pending rows.")


def profile_null_empty_rates(conn, tables, findings):
    for table, columns in tables.items():
        has_status = any(c == "status" or c.endswith("_status") for c in columns)
        for column, info in columns.items():
            # Lifecycle timestamps are conditional by design: while a row is active or
            # pending, end/cancel/close timestamps are normally NULL. The lifecycle
            # checker below reports only contradictions for the corresponding state.
            if has_status and info.data_type in DATE_TYPES and any(word in column for word in LIFECYCLE_WORDS):
                continue
            empty_expr = sql.SQL("count(*) FILTER (WHERE btrim({col}::text) = '')").format(col=quote(column))
            stmt = sql.SQL("""
                SELECT count(*), count(*) FILTER (WHERE {col} IS NULL), {empty}
                FROM {table}
            """).format(col=quote(column), empty=empty_expr, table=quote(table))
            total, null_count, empty_count = fetch_all(conn, stmt)[0]
            if null_count or (info.data_type in {"text", "character varying", "character"} and empty_count):
                rate = (null_count + empty_count) / total if total else 0
                add(findings, "CAVEAT", "NULL_EMPTY_RATE", f"{table}.{column}",
                    f"{null_count} NULL and {empty_count} empty values in {total} rows ({rate:.1%}).")


def profile(conn):
    as_of = as_of_date()
    tables, primary_keys = read_catalog(conn)
    findings = []
    profile_test_like_and_duplicates(conn, tables, primary_keys, findings)
    profile_orphans(conn, tables, primary_keys, findings)
    profile_categories_and_currencies(conn, tables, findings)
    profile_lifecycle(conn, tables, as_of, findings)
    profile_related_statuses(conn, tables, primary_keys, findings)
    profile_latest_period(conn, tables, as_of, findings)
    profile_null_empty_rates(conn, tables, findings)
    return findings


def main():
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    dsn = os.environ.get("AGENT_RO_URL")
    if not dsn:
        raise SystemExit("AGENT_RO_URL is required; set it to the read-only database connection string.")
    # The project stores a SQLAlchemy-style driver URL; psycopg2 expects a URI DSN.
    dsn = dsn.replace("postgresql+psycopg2://", "postgresql://", 1)
    try:
        with psycopg2.connect(dsn) as conn:
            findings = profile(conn)
    except psycopg2.Error as exc:
        raise SystemExit(f"Profiler database error: {exc.__class__.__name__}") from None
    print(f"Profiler findings: {len(findings)}")
    if not findings:
        print("No findings.")
    lifecycle_conflicts = [f for f in findings if f.code == "STATUS_LIFECYCLE_CONTRADICTION"]
    if lifecycle_conflicts:
        print(f"Status/lifecycle timestamp check: {len(lifecycle_conflicts)} finding(s).")
    else:
        print("Status/lifecycle timestamp check: no contradictions found.")
    for finding in findings:
        print(f"[{finding.severity}] {finding.code} {finding.relation}: {finding.detail}")
    counts = {severity: sum(f.severity == severity for f in findings) for severity in ("BLOCKING", "CAVEAT")}
    print(f"Severity totals: BLOCKING={counts['BLOCKING']}, CAVEAT={counts['CAVEAT']}")


if __name__ == "__main__":
    main()
