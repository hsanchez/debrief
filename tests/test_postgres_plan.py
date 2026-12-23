"""Check the scope and semantics of PostgreSQL query pushdown."""

import duckdb
import pyarrow as pa
import pytest

from debrief.ai_sql.postgres import POSTGRES_INPUT_TABLE, PostgresSourceError
from debrief.ai_sql.postgres_plan import parse_named_postgres
from debrief.ai_sql.sqlite import SQLiteQueryError, query_batches


@pytest.mark.parametrize(
  ("where", "pushed"),
  [
    (
      "attempts >= 3 AND (0 < exit_code AND evidence IS NOT NULL)",
      '"Attempts" >= 3 AND 0 < "exit_code"',
    ),
    ("attempts = 3 OR exit_code > 0", ""),
    ("(attempts = 1 OR attempts = 2) AND exit_code <> -1", '"exit_code" <> -1'),
    ("evidence = 'failure' AND evidence <> 1", ""),
    ("attempts <= 3.0 AND attempts <= 9223372036854775808", ""),
    ("NOT attempts > 1 AND CAST(exit_code AS TEXT) = '1'", ""),
    ("attempts >= -9223372036854775808", '"Attempts" >= -9223372036854775808'),
  ],
)
def test_postgres_pushes_only_native_integer_conjuncts(where: str, pushed: str) -> None:
  query = parse_named_postgres(f"SELECT run_id FROM pg.public.spans WHERE {where}")
  source, analysis = query.plan(
    {
      query.relations[0]: {
        "run_id": False,
        "Attempts": True,
        "exit_code": True,
        "evidence": False,
        "unused": False,
      }
    }
  )
  assert source.partition(" WHERE ")[2] == pushed
  assert analysis.endswith(" WHERE " + where)


def test_postgres_rewrites_only_the_source_reference() -> None:
  query = parse_named_postgres(
    """SELECT "spans data".evidence || 'pg."team.alpha"."spans data"'
FROM pg."team.alpha"."spans data" -- preserve trace text"""
  )
  source, analysis = query.plan({query.relations[0]: {"evidence": False, "unused": False}})
  assert source == 'SELECT "evidence" FROM "team.alpha"."spans data"'
  assert analysis == (
    """SELECT "spans data".evidence || 'pg."team.alpha"."spans data"'
FROM "__debrief_postgres" AS "spans data" -- preserve trace text"""
  )


@pytest.mark.parametrize(
  ("output", "projection"),
  [
    ("COUNT(*)", "1 AS __debrief_row"),
    ("*", '"id", "unused"'),
    ("s.*", '"id", "unused"'),
  ],
)
def test_postgres_projection(output: str, projection: str) -> None:
  query = parse_named_postgres(f"SELECT {output} FROM pg.public.spans s; -- complete")
  source, _ = query.plan({query.relations[0]: {"id": True, "unused": False}})
  assert source == f'SELECT {projection} FROM "public"."spans"'


@pytest.mark.parametrize(
  ("statement", "message"),
  [
    ("SELECT * FROM public.spans", "No PostgreSQL source"),
    ("SELECT * FROM pg.public.spans JOIN pg.public.other USING (id)", "explicit INNER JOIN"),
    (
      "SELECT * FROM pg.public.spans WHERE id IN (SELECT id FROM pg.public.other)",
      "Use one SELECT",
    ),
    ("WITH recent AS (SELECT * FROM pg.public.spans) SELECT * FROM recent", "Use one SELECT"),
    ("SELECT * FROM pg.public.spans; SELECT * FROM pg.public.other", "Use one SELECT"),
    ("UPDATE pg.public.spans SET id = 1", "Use one SELECT"),
    (
      "SELECT r.id FROM pg.reviews r LEFT JOIN pg.products p ON r.product_id = p.id",
      "explicit INNER JOIN",
    ),
    (
      "SELECT r.id FROM pg.reviews r JOIN other.products p ON r.product_id = p.id",
      "single PostgreSQL attachment",
    ),
  ],
)
def test_postgres_rejects_unsupported_named_query_shapes(statement: str, message: str) -> None:
  with pytest.raises(PostgresSourceError, match=message):
    parse_named_postgres(statement, sources=("pg", "other"))


def test_postgres_projection_preserves_sqlite_boolean_column_names() -> None:
  query = parse_named_postgres("SELECT TRUE FROM pg.public.spans WHERE FALSE = 2")
  source, _ = query.plan({query.relations[0]: {"true": True, "false": True, "unused": False}})
  assert source == 'SELECT "true", "false" FROM "public"."spans"'


def test_postgres_join_preserves_sqlite_expressions_and_keeps_join_keys_remote() -> None:
  query = parse_named_postgres(
    """
    SELECT r.id, p.name || 'r.id' AS label
    FROM shop.reviews r
    INNER JOIN shop.sales.products p ON (r.product_id = p.id)
    WHERE r.rating <= 2 AND p.name LIKE 'item%'
    ORDER BY label, r.id
    """,
    sources=("shop",),
  )
  source, analysis = query.plan(
    {
      '"public"."reviews"': {"id": True, "rating": True, "product_id": True},
      '"sales"."products"': {"id": True, "name": False},
    }
  )
  projection, _, join = source.partition(" FROM ")
  assert '"r"."product_id"' not in projection
  assert '"p"."id"' not in projection
  assert join.endswith('ON "r"."product_id" = "p"."id" WHERE "r"."rating" <= 2')
  assert 'INNER JOIN "sales"."products" AS "p"' in join
  assert "|| 'r.id' AS label" in analysis
  assert 'FROM "__debrief_postgres" WHERE' in analysis
  assert "LIKE 'item%'" in analysis
  assert "ORDER BY label," in analysis


def test_postgres_join_requires_aliases_for_duplicate_output_columns() -> None:
  query = parse_named_postgres(
    "SELECT r.id, p.id FROM pg.reviews r JOIN pg.products p ON r.product_id = p.id"
  )
  _, analysis = query.plan(
    {
      '"public"."reviews"': {"id": True, "product_id": True},
      '"public"."products"': {"id": True},
    }
  )
  table = pa.table({"debrief_col_0": [1], "debrief_col_1": [2]})
  with pytest.raises(SQLiteQueryError, match="Result column names must be unique"):
    list(query_batches(analysis, {POSTGRES_INPUT_TABLE: table}))


def test_postgres_join_matches_sqlite_with_quoted_aliases_and_output_ordering() -> None:
  reviews = pa.table({"id": [2, 1, 3], "product_id": [1, 2, 1], "rating": [2, 1, 4]})
  products = pa.table({"id": [1, 2], "name": ["Zebra", "Aardvark"]})
  statement = """
    SELECT "r.parts".id, p.name, p.name || ' /* label */' AS label
    FROM shop.reviews AS "r.parts"
    JOIN shop.products p ON "r.parts".product_id = p.id
    WHERE "r.parts".rating <= 2
    ORDER /* use the projected name */ BY name
  """
  query = parse_named_postgres(statement, sources=("shop",))
  source, analysis = query.plan(
    {
      '"public"."reviews"': {"id": True, "product_id": True, "rating": True},
      '"public"."products"': {"id": True, "name": False},
    }
  )
  with duckdb.connect() as connection:
    connection.register("review_rows", reviews)
    connection.register("product_rows", products)
    connection.execute("CREATE SCHEMA public")
    connection.execute("CREATE TABLE public.reviews AS SELECT * FROM review_rows")
    connection.execute("CREATE TABLE public.products AS SELECT * FROM product_rows")
    cursor = connection.execute(source)
    assert cursor.description is not None
    columns = [column[0] for column in cursor.description]
    candidates = pa.Table.from_pylist([dict(zip(columns, row)) for row in cursor.fetchall()])

  assert list(query_batches(analysis, {POSTGRES_INPUT_TABLE: candidates})) == list(
    query_batches(statement.replace("shop.", ""), {"reviews": reviews, "products": products})
  )


def test_postgres_join_groups_by_output_aliases_like_sqlite() -> None:
  reviews = pa.table({"id": [1, 2, 3], "product_id": [1, 1, 2]})
  products = pa.table({"id": [1, 2], "name": ["Zebra", "Aardvark"]})
  statement = """
    SELECT p.name AS product, COUNT(*) AS n
    FROM pg.reviews r JOIN pg.products p ON r.product_id = p.id
    GROUP BY product HAVING n > 1
  """
  query = parse_named_postgres(statement)
  source, analysis = query.plan(
    {
      '"public"."reviews"': {"id": True, "product_id": True},
      '"public"."products"': {"id": True, "name": False},
    }
  )
  with duckdb.connect() as connection:
    connection.register("review_rows", reviews)
    connection.register("product_rows", products)
    connection.execute("CREATE SCHEMA public")
    connection.execute("CREATE TABLE public.reviews AS SELECT * FROM review_rows")
    connection.execute("CREATE TABLE public.products AS SELECT * FROM product_rows")
    candidates = connection.sql(source).to_arrow_table()

  rows = list(query_batches(analysis, {POSTGRES_INPUT_TABLE: candidates}))
  assert rows == list(
    query_batches(statement.replace("pg.", ""), {"reviews": reviews, "products": products})
  )
  assert [row for _, batch in rows for row in batch] == [{"product": "Zebra", "n": 2}]


@pytest.mark.parametrize(
  "clause",
  ["WHERE debrief_col_1 = 1", "GROUP BY debrief_col_1 HAVING debrief_col_1 = 1"],
)
def test_postgres_join_labels_avoid_user_identifiers(clause: str) -> None:
  statement = (
    "SELECT r.id AS debrief_col_1, p.name AS product "
    f"FROM pg.reviews r JOIN pg.products p ON r.product_id = p.id {clause}"
  )
  source, analysis = parse_named_postgres(statement).plan(
    {
      '"public"."reviews"': {"id": True, "product_id": True},
      '"public"."products"': {"id": True, "name": False},
    }
  )
  projection = source.removeprefix("SELECT ").partition(" FROM ")[0]
  labels = [item.rpartition(" AS ")[2].strip('"') for item in projection.split(", ")]
  assert "debrief_col_1" not in labels
  candidates = pa.table({labels[0]: [1], labels[1]: ["Bag"]})
  rows = list(query_batches(analysis, {POSTGRES_INPUT_TABLE: candidates}))
  assert [row for _, batch in rows for row in batch] == [{"debrief_col_1": 1, "product": "Bag"}]


def test_postgres_join_keeps_source_precedence_for_aliases_named_like_columns() -> None:
  query = parse_named_postgres(
    "SELECT p.name AS id FROM pg.reviews r JOIN pg.products p ON r.product_id = p.id GROUP BY id"
  )
  with pytest.raises(PostgresSourceError, match="Qualify PostgreSQL join columns"):
    query.plan(
      {
        '"public"."reviews"': {"id": True, "product_id": True},
        '"public"."products"': {"id": True, "name": False},
      }
    )


def test_postgres_allows_ordering_by_an_output_alias_named_rowid() -> None:
  source, analysis = parse_named_postgres("SELECT id AS rowid FROM pg.reviews ORDER BY rowid").plan(
    {'"public"."reviews"': {"id": True}}
  )
  assert source == 'SELECT "id" FROM "public"."reviews"'
  candidates = pa.table({"id": [2, 1]})
  rows = list(query_batches(analysis, {POSTGRES_INPUT_TABLE: candidates}))
  assert [row for _, batch in rows for row in batch] == [{"rowid": 1}, {"rowid": 2}]


@pytest.mark.parametrize(
  "statement",
  [
    "SELECT id FROM pg.reviews WHERE rowid > 1",
    "SELECT id AS rowid FROM pg.reviews GROUP BY rowid",
  ],
)
def test_postgres_rejects_implicit_sqlite_rowid(statement: str) -> None:
  with pytest.raises(PostgresSourceError, match="instead of SQLite rowid"):
    parse_named_postgres(statement).plan({'"public"."reviews"': {"id": True}})


def test_postgres_join_requires_alias_for_rewritten_expression_output() -> None:
  query = parse_named_postgres(
    "SELECT COUNT(r.id) FROM pg.reviews r JOIN pg.products p ON r.product_id = p.id"
  )
  with pytest.raises(PostgresSourceError, match="computed columns.*explicit alias"):
    query.plan(
      {
        '"public"."reviews"': {"id": True, "product_id": True},
        '"public"."products"': {"id": True},
      }
    )


def test_postgres_ignores_unused_case_collisions() -> None:
  columns = {'"public"."reviews"': {"id": True, "ID": True, "rating": True}}
  statement, _ = parse_named_postgres("SELECT rating FROM pg.reviews").plan(columns)
  assert statement == 'SELECT "rating" FROM "public"."reviews"'
  with pytest.raises(PostgresSourceError, match="Ambiguous PostgreSQL column"):
    parse_named_postgres("SELECT id FROM pg.reviews").plan(columns)
