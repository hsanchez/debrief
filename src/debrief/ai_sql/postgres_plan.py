"""Plan PostgreSQL source reads for SQLite AI-SQL statements."""

import re
from collections.abc import Callable, Collection, Iterator
from dataclasses import dataclass
from typing import cast

from sqlglot import Dialect, TokenType, exp, parse
from sqlglot.errors import SqlglotError

from debrief.ai_sql.postgres import POSTGRES_INPUT_TABLE, PostgresSourceError
from debrief.ai_sql.sqlite import SQL_TOKEN, translate_sql

_SELECT_CLAUSES = {
  "expressions",
  "from_",
  "joins",
  "where",
  "distinct",
  "group",
  "having",
  "order",
  "limit",
  "offset",
}
_COMPARISONS = {exp.EQ: "=", exp.NEQ: "<>", exp.LT: "<", exp.LTE: "<=", exp.GT: ">", exp.GTE: ">="}
_SOURCE_END = {
  TokenType.WHERE,
  TokenType.GROUP_BY,
  TokenType.HAVING,
  TokenType.ORDER_BY,
  TokenType.LIMIT,
  TokenType.OFFSET,
  TokenType.SEMICOLON,
}
_QUERY_SHAPE = "Use one SELECT from an attached PostgreSQL table or view."
_JOIN_SHAPE = "Use explicit INNER JOINs with qualified column equalities on one attachment."
_ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")


def _identifier(name: str) -> str:
  return '"' + name.replace('"', '""') + '"'


def _integer_literal(expression: exp.Expression) -> str | None:
  literal = expression.this if isinstance(expression, exp.Neg) else expression
  if not isinstance(literal, exp.Literal) or len(literal.this) > 19 or not literal.is_int:
    return None
  value = int(literal.this)
  if isinstance(expression, exp.Neg):
    value = -value
  if -(2**63) <= value < 2**63:
    return str(value)
  return None


def _conjuncts(expression: exp.Expression) -> Iterator[exp.Expression]:
  pending = [expression]
  while pending:
    predicate = pending.pop().unnest()
    if isinstance(predicate, exp.And):
      pending.extend((predicate.expression, predicate.this))
    else:
      yield predicate


def _integer_filters(
  where: exp.Where | None, integer_column: Callable[[exp.Column], str | None]
) -> list[str]:
  if where is None:
    return []
  filters = []
  for predicate in _conjuncts(where.this):
    operator = _COMPARISONS.get(type(predicate))
    if operator is None:
      continue
    left, right = predicate.this, predicate.expression
    column = left if isinstance(left, exp.Column) else right
    if not isinstance(column, exp.Column):
      continue
    name = integer_column(column)
    literal = _integer_literal(right if column is left else left)
    if name is not None and literal is not None:
      operands = (name, literal) if column is left else (literal, name)
      filters.append(f"{operands[0]} {operator} {operands[1]}")
  return filters


def _where_sql(filters: list[str]) -> str:
  return " WHERE " + " AND ".join(filters) if filters else ""


def _position(first: exp.Expression, last: exp.Expression) -> tuple[int, int]:
  start, end = first.meta.get("start"), last.meta.get("end")
  if not isinstance(start, int) or not isinstance(end, int):
    raise PostgresSourceError("Could not locate the PostgreSQL reference in the SQL statement.")
  return start, end + 1


@dataclass(frozen=True)
class _Relation:
  source_name: str
  qualified_name: str
  alias: str
  start: int
  end: int


def _relation(table: exp.Expression, sources: Collection[str]) -> _Relation:
  if not isinstance(table, exp.Table):
    raise PostgresSourceError(_QUERY_SHAPE)
  parts = table.parts
  if len(parts) not in (2, 3) or not all(isinstance(part, exp.Identifier) for part in parts):
    raise PostgresSourceError("Name a table as attachment.table or attachment.schema.table.")
  if any(
    value for key, value in table.args.items() if key not in {"this", "db", "catalog", "alias"}
  ):
    raise PostgresSourceError(_QUERY_SHAPE)
  parts = cast(list[exp.Identifier], parts)
  alias = table.args.get("alias")
  if alias is not None and alias.columns:
    raise PostgresSourceError("Use a table alias without a column list.")

  source_name = parts[0].name.translate(_ASCII_LOWER)
  if source_name not in sources:
    raise PostgresSourceError(f"No PostgreSQL source is attached as {parts[0].name!r}.")
  qualified_name = ".".join(
    _identifier(part.name if part.quoted else part.name.translate(_ASCII_LOWER))
    for part in parts[1:]
  )
  if len(parts) == 2:
    qualified_name = '"public".' + qualified_name
  start, end = _position(parts[0], parts[-1])
  return _Relation(source_name, qualified_name, table.alias_or_name, start, end)


def _column_names(columns: dict[str, bool]) -> dict[str, str | None]:
  names: dict[str, str | None] = {}
  for name in columns:
    key = name.translate(_ASCII_LOWER)
    names[key] = None if key in names else name
  return names


def _source_column(names: dict[str, str | None], key: str) -> str | None:
  name = names.get(key)
  if name is None and key in names:
    raise PostgresSourceError(f"Ambiguous PostgreSQL column {key!r}. Rename it in a view.")
  return name


def _unused_name(base: str, reserved: set[str]) -> str:
  # SQLite binds a source column before a result alias, so internal names must avoid both.
  name = base
  while name in reserved:
    name += "_"
  return name


def _orders_by_output(column: exp.Column, statement: exp.Select, output_names: set[str]) -> bool:
  # SQLite resolves an unqualified ORDER BY name to a result column before a source column.
  ordering = statement.args.get("order")
  return (
    not column.table
    and column.name.translate(_ASCII_LOWER) in output_names
    and ordering is not None
    and column.find_ancestor(exp.Order) is ordering
  )


def _mask_comments(sql: str) -> str:
  if "--" not in sql and "/*" not in sql:
    return sql

  def replace(match: re.Match[str]) -> str:
    token = match[0]
    # Keep token offsets aligned with the original SQL used for the SQLite statement.
    return re.sub(r"[^\r\n]", " ", token) if token.startswith(("--", "/*")) else token

  return SQL_TOKEN.sub(replace, sql)


@dataclass(frozen=True)
class NamedPostgresQuery:
  """A source relation and its local analysis statement."""

  relation: str
  analysis_sql: str
  statement: exp.Select
  source_name: str = "pg"

  @property
  def relations(self) -> tuple[str, ...]:
    return (self.relation,)

  def plan(self, schemas: dict[str, dict[str, bool]]) -> tuple[str, str]:
    """Return the PostgreSQL SELECT and the SQLite statement that consumes it.

    Raises:
      PostgresSourceError: The source columns cannot be represented in SQLite.
    """
    return self.source_select(schemas[self.relation]), self.analysis_sql

  def source_select(self, columns: dict[str, bool]) -> str:
    """Build the source SELECT from column names and native integer type flags.

    Raises:
      PostgresSourceError: The source columns cannot be represented in SQLite.
    """
    source_names = _column_names(columns)

    referenced = {
      column.name.translate(_ASCII_LOWER) for column in self.statement.find_all(exp.Column)
    }
    # SQLite resolves these keywords as columns when a matching column is present.
    referenced.update(
      "true" if literal.this else "false" for literal in self.statement.find_all(exp.Boolean)
    )
    output_aliases = {
      output.alias.translate(_ASCII_LOWER) for output in self.statement.expressions if output.alias
    }
    implicit_row_ids = {
      column.name.translate(_ASCII_LOWER)
      for column in self.statement.find_all(exp.Column)
      if not _orders_by_output(column, self.statement, output_aliases)
    }
    if (implicit_row_ids - source_names.keys()) & {"rowid", "_rowid_", "oid"}:
      raise PostgresSourceError("Select a named PostgreSQL column instead of SQLite rowid.")
    wildcard = any(
      isinstance(output, exp.Star) or (isinstance(output, exp.Column) and output.is_star)
      for output in self.statement.expressions
    )
    selected = (
      _source_column(source_names, key) for key in source_names if wildcard or key in referenced
    )
    projection = ", ".join(_identifier(name) for name in selected if name is not None)
    # A constant still preserves row counts for SELECT 1 and COUNT(*).
    if not projection:
      projection = f"1 AS {_unused_name('__debrief_row', referenced)}"

    def integer_column(column: exp.Column) -> str | None:
      name = source_names.get(column.name.translate(_ASCII_LOWER))
      return _identifier(name) if name is not None and columns[name] else None

    filters = _integer_filters(self.statement.args.get("where"), integer_column)
    return f"SELECT {projection} FROM {self.relation}" + _where_sql(filters)


def _join_keys(join: exp.Join) -> tuple[tuple[exp.Column, exp.Column], ...]:
  if any(
    value for key, value in join.args.items() if key not in {"this", "on", "kind"}
  ) or join.kind not in {"", "INNER"}:
    raise PostgresSourceError(_JOIN_SHAPE)
  on = join.args.get("on")
  if not isinstance(on, exp.Expression):
    raise PostgresSourceError(_JOIN_SHAPE)
  keys = []
  for condition in _conjuncts(on):
    if (
      not isinstance(condition, exp.EQ)
      or not isinstance(condition.this, exp.Column)
      or not isinstance(condition.expression, exp.Column)
      or not condition.this.table
      or not condition.expression.table
    ):
      raise PostgresSourceError(_JOIN_SHAPE)
    keys.append((condition.this, condition.expression))
  return tuple(keys)


def _source_end(sql: str, start: int) -> int:
  # Only the outer source clause is replaced. Preserve the original SQLite expressions.
  depth = 0
  for token in Dialect.get_or_raise("sqlite").tokenize(sql):
    if token.token_type is TokenType.L_PAREN:
      depth += 1
    elif token.token_type is TokenType.R_PAREN:
      depth -= 1
    elif depth == 0 and token.start > start and token.token_type in _SOURCE_END:
      return token.start
  return len(sql)


@dataclass(frozen=True)
class JoinedPostgresQuery:
  """An inner join executed by one PostgreSQL source."""

  translated: str
  statement: exp.Select
  tables: tuple[_Relation, ...]
  join_keys: tuple[tuple[tuple[exp.Column, exp.Column], ...], ...]
  source_end: int

  @property
  def source_name(self) -> str:
    return self.tables[0].source_name

  @property
  def relations(self) -> tuple[str, ...]:
    return tuple(dict.fromkeys(table.qualified_name for table in self.tables))

  def plan(self, schemas: dict[str, dict[str, bool]]) -> tuple[str, str]:
    """Build a PostgreSQL join and a SQLite statement over its projected rows.

    Raises:
      PostgresSourceError: A join, column, or result projection is unsupported.
    """
    aliases = {table.alias.translate(_ASCII_LOWER): table for table in self.tables}
    if len(aliases) != len(self.tables):
      raise PostgresSourceError("Give each PostgreSQL table a distinct alias.")
    columns = {relation: _column_names(schema) for relation, schema in schemas.items()}

    def resolve(column: exp.Column) -> tuple[_Relation, str]:
      table = aliases.get(column.table.translate(_ASCII_LOWER))
      if table is None:
        raise PostgresSourceError("Qualify PostgreSQL join columns with a table alias.")
      name = _source_column(columns[table.qualified_name], column.name.translate(_ASCII_LOWER))
      if name is None:
        raise PostgresSourceError(f"Unknown PostgreSQL column {column.table}.{column.name}.")
      return table, name

    def field(table: _Relation, name: str) -> str:
      return f"{_identifier(table.alias)}.{_identifier(name)}"

    first = self.tables[0]
    source = f"{first.qualified_name} AS {_identifier(first.alias)}"
    visible = {first}
    for table, keys in zip(self.tables[1:], self.join_keys, strict=True):
      conditions = []
      for left, right in keys:
        left_table, left_name = resolve(left)
        right_table, right_name = resolve(right)
        if table not in (left_table, right_table) or not (
          left_table in visible or right_table in visible
        ):
          raise PostgresSourceError(_JOIN_SHAPE)
        conditions.append(f"{field(left_table, left_name)} = {field(right_table, right_name)}")
      source += f" INNER JOIN {table.qualified_name} AS {_identifier(table.alias)} ON "
      source += " AND ".join(conditions)
      visible.add(table)

    outputs = self.statement.expressions
    for output in outputs:
      if isinstance(output, exp.Star):
        raise PostgresSourceError("List the columns to return from a PostgreSQL join.")
      if (
        not isinstance(output, exp.Column)
        and not output.alias
        and output.find(exp.Column) is not None
      ):
        raise PostgresSourceError("Give computed columns in a PostgreSQL join an explicit alias.")

    edits = {(first.start, self.source_end): _identifier(POSTGRES_INPUT_TABLE) + " "}
    projected: dict[tuple[_Relation, str], str] = {}
    output_names = {
      item.alias_or_name.translate(_ASCII_LOWER)
      for item in outputs
      if item.alias or isinstance(item, exp.Column)
    }
    source_keys = {key for names in columns.values() for key in names}
    reserved = {
      identifier.name.translate(_ASCII_LOWER)
      for identifier in self.statement.find_all(exp.Identifier)
    }
    for column in self.statement.find_all(exp.Column):
      if column.is_star:
        raise PostgresSourceError("List the columns to return from a PostgreSQL join.")
      start, end = _position(column.args.get("table") or column.this, column.this)
      if first.start <= start < self.source_end:
        continue
      if _orders_by_output(column, self.statement, output_names):
        continue
      key = column.name.translate(_ASCII_LOWER)
      # Projected source columns are renamed, so a name outside every source table can only bind
      # to its result column in the rewritten SQLite statement.
      if not column.table and key in output_names and key not in source_keys:
        continue
      table, name = resolve(column)
      if (table, name) not in projected:
        # PostgreSQL truncates identifiers, so keep projected labels short and distinct.
        projected[table, name] = _unused_name(f"debrief_col_{len(projected)}", reserved)
      replacement = _identifier(projected[table, name])
      if column.parent is self.statement:
        replacement += f" AS {_identifier(name)}"
      edits[start, end] = replacement

    for literal in self.statement.find_all(exp.Boolean):
      keyword = "true" if literal.this else "false"
      if any(keyword in names for names in columns.values()):
        raise PostgresSourceError(
          f"Use a qualified column or a numeric literal instead of {keyword.upper()}."
        )

    def integer_column(column: exp.Column) -> str | None:
      if not column.table:
        return None
      table, name = resolve(column)
      return field(table, name) if schemas[table.qualified_name][name] else None

    projection = ", ".join(
      f"{field(table, name)} AS {_identifier(label)}" for (table, name), label in projected.items()
    )
    filters = _integer_filters(self.statement.args.get("where"), integer_column)
    projection = projection or f"1 AS {_unused_name('__debrief_row', reserved)}"
    source_sql = f"SELECT {projection} FROM {source}" + _where_sql(filters)
    analysis_sql = self.translated
    boundary = len(analysis_sql)
    for (start, end), replacement in sorted(edits.items(), reverse=True):
      if not 0 <= start < end <= boundary:
        raise PostgresSourceError(
          "Could not rewrite the PostgreSQL join without overlapping SQL references."
        )
      analysis_sql = analysis_sql[:start] + replacement + analysis_sql[end:]
      boundary = start
    return source_sql, analysis_sql


def parse_named_postgres(
  sql: str, *, sources: Collection[str] = ("pg",)
) -> NamedPostgresQuery | JoinedPostgresQuery:
  """Parse a SELECT over one PostgreSQL attachment.

  Raises:
    PostgresSourceError: The statement falls outside the supported query shape.
    SQLiteQueryError: The statement references an unsupported AI operator.
  """
  translated = translate_sql(sql)
  parseable = _mask_comments(translated)
  try:
    statements = [
      statement
      for statement in parse(parseable, read="sqlite")
      if statement is not None and not isinstance(statement, exp.Semicolon)
    ]
  except (SqlglotError, RecursionError):
    raise PostgresSourceError(_QUERY_SHAPE) from None
  if len(statements) != 1 or not isinstance(statements[0], exp.Select):
    raise PostgresSourceError(_QUERY_SHAPE)
  statement = statements[0]
  if any(value for key, value in statement.args.items() if key not in _SELECT_CLAUSES):
    raise PostgresSourceError(_QUERY_SHAPE)
  if any(query is not statement for query in statement.find_all(exp.Query)):
    raise PostgresSourceError(_QUERY_SHAPE)
  if any(column.db or column.catalog for column in statement.find_all(exp.Column)):
    raise PostgresSourceError("Qualify columns with the table name or an alias.")

  source = statement.args.get("from_")
  if not isinstance(source, exp.From):
    raise PostgresSourceError(_QUERY_SHAPE)
  first = _relation(source.this, sources)
  joins = statement.args.get("joins") or []
  if joins:
    keys = tuple(_join_keys(join) for join in joins)
    tables = (first, *(_relation(join.this, sources) for join in joins))
    if any(table.source_name != first.source_name for table in tables):
      raise PostgresSourceError("Join tables from a single PostgreSQL attachment.")
    return JoinedPostgresQuery(
      translated, statement, tables, keys, _source_end(parseable, first.start)
    )

  replacement = _identifier(POSTGRES_INPUT_TABLE)
  if not source.this.alias:
    replacement += f" AS {_identifier(first.alias)}"
  return NamedPostgresQuery(
    first.qualified_name,
    translated[: first.start] + replacement + translated[first.end :],
    statement,
    first.source_name,
  )
