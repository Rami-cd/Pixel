"""Validate and execute read-only PostgreSQL SELECT queries."""

from __future__ import annotations

import os
import sys
import unittest
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path

import psycopg2
import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError


ROOT = Path(__file__).resolve().parents[1]
ALLOWED_TABLES = frozenset({
    "plans", "customers", "subscriptions", "invoices", "refunds", "usage_events",
})
SAFE_FUNCTIONS = frozenset({
    "abs", "avg", "bool_and", "bool_or", "btrim", "char_length", "coalesce",
    "concat", "count", "date_part", "extract", "greatest", "least", "length",
    "lower", "ltrim", "max", "min", "nullif", "replace", "round", "rtrim",
    "split_part", "string_agg", "sum", "substring", "timestamp_trunc", "to_char",
    "trim", "upper",
})
# sqlglot currently represents these SQL expressions as exp.Func subclasses,
# even though they are syntax constructs rather than function calls.
FUNCTION_LIKE_SYNTAX = (
    exp.And, exp.Or, exp.Case, exp.If, exp.Cast, exp.TryCast, exp.Exists,
)
FORBIDDEN_NODES = frozenset({
    "alter", "command", "copy", "create", "delete", "drop", "execute", "insert",
    "into", "lock", "merge", "set", "transaction", "truncate", "update",
})
DEFAULT_TIMEOUT_MS = 5_000
DEFAULT_ROW_LIMIT = 500


class ValidationError(ValueError):
    """Raised when a query falls outside the validator's read-only policy."""


class QueryExecutionError(RuntimeError):
    """Raised when the database rejects or times out an otherwise valid query."""


@dataclass(frozen=True)
class QueryResult:
    columns: tuple[str, ...]
    rows: tuple[tuple[object, ...], ...]
    truncated: bool


class SqlValidator:
    def __init__(self, allowed_tables=ALLOWED_TABLES, row_limit=DEFAULT_ROW_LIMIT,
                 timeout_ms=DEFAULT_TIMEOUT_MS):
        if not isinstance(row_limit, int) or isinstance(row_limit, bool) or row_limit < 1:
            raise ValueError("row_limit must be positive")
        if not isinstance(timeout_ms, int) or isinstance(timeout_ms, bool) or timeout_ms < 1:
            raise ValueError("timeout_ms must be positive")
        self.allowed_tables = frozenset(table.casefold() for table in allowed_tables)
        self.row_limit = row_limit
        self.timeout_ms = timeout_ms

    def validate(self, query: str) -> str:
        if not isinstance(query, str) or not query.strip():
            raise ValidationError("query must be non-empty SQL text")
        try:
            statements = sqlglot.parse(query, read="postgres")
        except ParseError as exc:
            detail = exc.errors[0].get("description", "parse error") if exc.errors else "parse error"
            raise ValidationError(f"invalid PostgreSQL SQL: {detail}") from None
        if len(statements) != 1 or statements[0] is None:
            raise ValidationError("exactly one SELECT statement is allowed")
        tree = statements[0]
        if not isinstance(tree, exp.Select):
            raise ValidationError("only a single SELECT statement is allowed")

        for node in tree.walk():
            if node.key.casefold() in FORBIDDEN_NODES:
                raise ValidationError(f"disallowed SQL construct: {node.key}")

        cte_names = {cte.alias_or_name.casefold() for cte in tree.find_all(exp.CTE)}
        for table in tree.find_all(exp.Table):
            name = table.name.casefold()
            if name in cte_names:
                continue
            schema = table.db.casefold() if table.db else None
            catalog = table.catalog.casefold() if table.catalog else None
            if schema not in (None, "public") or catalog:
                raise ValidationError("only tables in the public schema are allowed")
            if name not in self.allowed_tables:
                raise ValidationError(f"table is not allowed: {table.name}")

        for function in tree.find_all(exp.Func):
            if isinstance(function, FUNCTION_LIKE_SYNTAX):
                continue
            name = function.sql_name().casefold()
            if name == "anonymous":
                name = function.name.casefold()
            if name not in SAFE_FUNCTIONS:
                raise ValidationError(f"function is not on the safe allowlist: {name or type(function).__name__}")

        return tree.sql(dialect="postgres", pretty=False)

    def execute(self, query: str, dsn: str | None = None) -> QueryResult:
        validated = self.validate(query)
        if dsn is None:
            dsn = database_dsn()
        # The extra row tells us whether the result was clipped to row_limit.
        bounded = f"SELECT * FROM ({validated}) AS __agent_result LIMIT {self.row_limit + 1}"
        connection = None
        try:
            connection = psycopg2.connect(dsn)
            connection.set_session(readonly=True, autocommit=False)
            with connection.cursor() as cursor:
                cursor.execute(f"SET LOCAL statement_timeout = '{self.timeout_ms}ms'")
                cursor.execute(bounded)
                rows = cursor.fetchmany(self.row_limit + 1)
                columns = tuple(description.name for description in cursor.description or ())
            return QueryResult(columns, tuple(tuple(row) for row in rows[:self.row_limit]),
                               len(rows) > self.row_limit)
        except psycopg2.Error as exc:
            if getattr(exc, "pgcode", None) == "57014":
                raise QueryExecutionError(f"query exceeded {self.timeout_ms} ms timeout") from None
            raise QueryExecutionError(f"database rejected the query ({exc.__class__.__name__})") from None
        finally:
            if connection is not None:
                connection.rollback()
                connection.close()


def database_dsn() -> str:
    """Load the read-only connection URL without printing its contents."""
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    dsn = os.environ.get("AGENT_RO_URL")
    if not dsn:
        raise QueryExecutionError("AGENT_RO_URL is required for database execution")
    return dsn.replace("postgresql+psycopg2://", "postgresql://", 1)


def validate_sql(query: str) -> str:
    """Convenience wrapper for code that only needs policy validation."""
    return SqlValidator().validate(query)


def run_sql(query: str, *, row_limit=DEFAULT_ROW_LIMIT, timeout_ms=DEFAULT_TIMEOUT_MS,
            dsn: str | None = None) -> QueryResult:
    """Validate, then execute through the read-only agent connection."""
    return SqlValidator(row_limit=row_limit, timeout_ms=timeout_ms).execute(query, dsn=dsn)


class ValidatorTests(unittest.TestCase):
    def setUp(self):
        self.validator = SqlValidator()

    def test_accepts_single_select_from_allowlist(self):
        sql_text = self.validator.validate("SELECT COUNT(*) AS n FROM plans")
        self.assertIn("plans", sql_text.lower())

    def test_accepts_safe_calendar_function(self):
        self.validator.validate("SELECT date_trunc('month', invoice_date) FROM invoices")

    def test_accepts_common_safe_sql_expressions(self):
        queries = (
            "SELECT customer_id FROM customers WHERE is_test = FALSE AND status = 'active'",
            "SELECT customer_id FROM customers WHERE status = 'active' OR status = 'pending'",
            "SELECT CASE WHEN is_test THEN 'internal' ELSE 'external' END FROM customers",
            "SELECT CAST(monthly_price AS numeric) FROM plans",
            "SELECT COALESCE(email, '') FROM customers",
            "SELECT customer_id FROM customers WHERE customer_id IN (1, 2, 3)",
            "SELECT lower(btrim(email)) FROM customers WHERE email IS NOT NULL",
            "SELECT COUNT(*) FILTER (WHERE status = 'paid') FROM invoices",
        )
        for query in queries:
            with self.subTest(query=query):
                self.validator.validate(query)

    def test_rejects_non_select(self):
        for query in ("DELETE FROM customers", "UPDATE plans SET monthly_price = 0"):
            with self.subTest(query=query), self.assertRaises(ValidationError):
                self.validator.validate(query)

    def test_rejects_multiple_statements(self):
        with self.assertRaises(ValidationError):
            self.validator.validate("SELECT 1; SELECT 2")

    def test_rejects_non_allowlisted_table(self):
        with self.assertRaises(ValidationError):
            self.validator.validate("SELECT * FROM pg_catalog.pg_tables")

    def test_rejects_dangerous_and_unknown_functions(self):
        for query in ("SELECT pg_sleep(5)", "SELECT nextval('plans_plan_id_seq')"):
            with self.subTest(query=query), self.assertRaises(ValidationError):
                self.validator.validate(query)

    def test_rejects_into_and_row_locks(self):
        for query in ("SELECT * INTO copied_plans FROM plans", "SELECT * FROM plans FOR UPDATE"):
            with self.subTest(query=query), self.assertRaises(ValidationError):
                self.validator.validate(query)

    def test_rejects_volatile_clock_functions(self):
        for query in ("SELECT now()", "SELECT CURRENT_DATE"):
            with self.subTest(query=query), self.assertRaises(ValidationError):
                self.validator.validate(query)


class _MockCursor:
    def __init__(self, rows):
        self.rows = rows

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def execute(self, *_args, **_kwargs):
        pass

    def fetchall(self):
        return self.rows


class _MockConnection:
    def __init__(self, rows):
        self.rows = rows

    def cursor(self):
        return _MockCursor(self.rows)


class ProfilerLifecycleTest(unittest.TestCase):
    def test_finds_fake_active_row_with_cancellation_timestamp(self):
        try:
            from .profiler import Column, profile_lifecycle
        except ImportError:
            from profiler import Column, profile_lifecycle

        columns = {
            "status": Column("status", "text", False),
            "cancelled_at": Column("cancelled_at", "timestamp with time zone", True),
        }
        contradictory_row = [("active", datetime(2026, 11, 1, tzinfo=timezone.utc))]
        findings = []
        profile_lifecycle(_MockConnection(contradictory_row), {"example_entity": columns},
                          date(2026, 11, 30), findings)
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].code, "STATUS_LIFECYCLE_CONTRADICTION")
        self.assertEqual(findings[0].severity, "BLOCKING")


def run_self_tests():
    suite = unittest.TestSuite()
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(ValidatorTests))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(ProfilerLifecycleTest))
    return unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful()


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        raise SystemExit(0 if run_self_tests() else 1)
    print("Import run_sql or validate_sql from agent/validator.py to validate and execute a query.")
