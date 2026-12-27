"""Text-to-SQL, done properly: semantic layer + schema retrieval + guarded execution + eval harness.

The pieces (each usable on its own):

* ``introspect_sqlite``  -> ``TableCard`` per table (columns, types, FKs, sample values, descriptions)
* ``SchemaRetriever``    -> BM25 over table cards + one-hop foreign-key expansion, so a warehouse
                            with hundreds of tables only puts the 3-6 relevant ones in the prompt
* ``SemanticLayer``      -> governed metric / dimension definitions; either injected into the prompt
                            or *compiled* to SQL deterministically (no LLM needed for known metrics)
* ``execute_readonly``   -> sqlite authorizer + progress handler + row cap: a real read-only guard,
                            not just a regex
* ``TextToSQL``          -> retrieve -> prompt -> LLM -> extract SQL -> execute -> repair on error
* ``load_examples`` / ``execution_accuracy`` / ``schema_recall``
                         -> an execution-accuracy (EX) harness that reads Spider- and BIRD-format JSON

Everything runs on ``sqlite3`` from the standard library and any object with ``complete(prompt) -> str``,
so the tests drive it with ``ScriptedLLM`` and never touch the network.
"""
from __future__ import annotations

import json
import re
import sqlite3
import sys
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

from .bm25 import BM25
from .embeddings import tokenize

# --------------------------------------------------------------------------------------------
# 1. Schema metadata: table cards
# --------------------------------------------------------------------------------------------


@dataclass
class Column:
    name: str
    type: str = ""
    description: str = ""
    sample_values: tuple = ()


@dataclass
class ForeignKey:
    column: str
    ref_table: str
    ref_column: str


@dataclass
class TableCard:
    """Everything the model needs to know about one table, in a compact, indexable form."""

    name: str
    description: str = ""
    columns: list[Column] = field(default_factory=list)
    foreign_keys: list[ForeignKey] = field(default_factory=list)

    def index_text(self) -> str:
        """Text used for retrieval: names (split on ``_``), descriptions and sample values."""
        parts = [self.name.replace("_", " "), self.description]
        for c in self.columns:
            parts += [c.name.replace("_", " "), c.description, " ".join(map(str, c.sample_values))]
        return " ".join(p for p in parts if p)

    def ddl(self) -> str:
        """A compact CREATE TABLE with comments: the format models read best."""
        lines = [f"-- {self.description}" if self.description else None, f"CREATE TABLE {self.name} ("]
        for i, c in enumerate(self.columns):
            note = c.description
            if c.sample_values:
                ex = ", ".join(repr(v) for v in c.sample_values)
                note = f"{note} e.g. {ex}".strip()
            comma = "," if i < len(self.columns) - 1 else ""
            lines.append(f"  {c.name} {c.type}".rstrip() + comma + (f"  -- {note}" if note else ""))
        for fk in self.foreign_keys:
            lines.append(f"  -- FK {fk.column} -> {fk.ref_table}.{fk.ref_column}")
        lines.append(");")
        return "\n".join(x for x in lines if x is not None)


def introspect_sqlite(conn: sqlite3.Connection, descriptions: dict[str, str] | None = None,
                      column_descriptions: dict[str, dict[str, str]] | None = None,
                      n_samples: int = 3) -> list[TableCard]:
    """Build a ``TableCard`` for every user table, using PRAGMA metadata plus optional descriptions.

    On Databricks the same information comes from ``information_schema`` / Unity Catalog comments;
    on Fabric from the lakehouse SQL endpoint's ``INFORMATION_SCHEMA``.
    """
    descriptions, column_descriptions = descriptions or {}, column_descriptions or {}
    names = [r[0] for r in conn.execute(
        "select name from sqlite_master where type='table' and name not like 'sqlite_%' order by name")]
    cards = []
    for t in names:
        cols = []
        for _cid, cname, ctype, *_ in conn.execute(f'pragma table_info("{t}")'):
            samples: tuple = ()
            if n_samples and ctype.upper() in ("TEXT", "VARCHAR", "STRING", ""):
                samples = tuple(r[0] for r in conn.execute(
                    f'select distinct "{cname}" from "{t}" where "{cname}" is not null limit {int(n_samples)}'))
            cols.append(Column(cname, ctype, column_descriptions.get(t, {}).get(cname, ""), samples))
        fks = [ForeignKey(r[3], r[2], r[4]) for r in conn.execute(f'pragma foreign_key_list("{t}")')]
        cards.append(TableCard(t, descriptions.get(t, ""), cols, fks))
    return cards


# --------------------------------------------------------------------------------------------
# 2. Schema retrieval for hundreds of tables
# --------------------------------------------------------------------------------------------


class SchemaRetriever:
    """Pick the few tables a question needs.

    1. BM25 over ``TableCard.index_text()`` (exact terms matter for table/column names).
    2. Optional *synonyms*: business words mapped to tables (e.g. from the semantic layer).
    3. One-hop FK expansion: a fact table pulls in the dimension tables it references, because
       questions say "by country", not "join dim_customer".
    Swap BM25 for a hybrid (BM25 + embeddings, see ``hybrid.py``) in production.
    """

    def __init__(self, cards: list[TableCard], synonyms: dict[str, list[str]] | None = None,
                 expand_fk: bool = True):
        self.cards = cards
        self.by_name = {c.name: c for c in cards}
        self.synonyms = {k.lower(): v for k, v in (synonyms or {}).items()}
        self.expand_fk = expand_fk
        self.bm25 = BM25([c.index_text() for c in cards])

    def retrieve(self, question: str, k: int = 3, max_tables: int = 6) -> list[TableCard]:
        scores: Counter = Counter()
        for i, s in self.bm25.search(question, k=k):
            scores[self.cards[i].name] += s
        q_toks = set(tokenize(question))
        for word, tables in self.synonyms.items():
            if set(tokenize(word)) <= q_toks:
                for t in tables:
                    scores[t] += 10.0  # a governed synonym beats a keyword hit
        picked = [t for t, _ in scores.most_common(k) if t in self.by_name]
        if self.expand_fk:
            for t in list(picked):
                for fk in self.by_name[t].foreign_keys:
                    if fk.ref_table not in picked and fk.ref_table in self.by_name:
                        picked.append(fk.ref_table)
        return [self.by_name[t] for t in picked[:max_tables]]


def tables_in_sql(sql: str, known_tables: Iterable[str]) -> set[str]:
    """Which known tables a SQL string mentions (good enough for schema-recall scoring)."""
    toks = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", sql.lower()))
    return {t for t in known_tables if t.lower() in toks}


# --------------------------------------------------------------------------------------------
# 3. Semantic layer: one definition of "revenue"
# --------------------------------------------------------------------------------------------


@dataclass
class Metric:
    name: str
    expr: str          # an aggregate over columns of ``table``, e.g. SUM(net_amount)
    table: str
    description: str = ""
    synonyms: tuple = ()


@dataclass
class Dimension:
    name: str
    expr: str          # a column expression on ``table``
    table: str
    description: str = ""
    synonyms: tuple = ()


@dataclass
class Join:
    left: str
    right: str
    on: str            # e.g. "fact_sales.customer_id = dim_customer.customer_id"


class SemanticLayer:
    """A tiny, dependency-free cousin of Unity Catalog metric views / Power BI semantic models.

    Two ways to use it:
    * ``prompt_block()``: give the model the governed definitions, so "revenue" is never guessed.
    * ``compile()``: for questions that map onto known metric x dimensions, skip the LLM's SQL and
      generate it deterministically (the "trusted asset" route).
    """

    def __init__(self, metrics: list[Metric], dimensions: list[Dimension], joins: list[Join] | None = None):
        self.metrics = {m.name: m for m in metrics}
        self.dimensions = {d.name: d for d in dimensions}
        self.joins = joins or []

    @staticmethod
    def _mentions(question: str, names: Iterable[str]) -> bool:
        q = set(tokenize(question))
        return any(set(tokenize(n)) and set(tokenize(n)) <= q for n in names)

    def find(self, question: str) -> tuple[list[Metric], list[Dimension]]:
        ms = [m for m in self.metrics.values() if self._mentions(question, (m.name, *m.synonyms))]
        ds = [d for d in self.dimensions.values() if self._mentions(question, (d.name, *d.synonyms))]
        return ms, ds

    def synonyms_to_tables(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for item in [*self.metrics.values(), *self.dimensions.values()]:
            for word in (item.name, *item.synonyms):
                out.setdefault(word, [])
                if item.table not in out[word]:
                    out[word].append(item.table)
        return out

    def prompt_block(self, metrics: Iterable[Metric] | None = None) -> str:
        metrics = list(metrics) if metrics is not None else list(self.metrics.values())
        lines = [f"- {m.name} = {m.expr} FROM {m.table}" + (f"  ({m.description})" if m.description else "")
                 for m in metrics]
        return "\n".join(lines)

    def _join_path(self, start: str, goal: str) -> list[Join]:
        """BFS over declared joins (treated as undirected)."""
        if start == goal:
            return []
        frontier, seen = deque([(start, [])]), {start}
        while frontier:
            node, path = frontier.popleft()
            for j in self.joins:
                for a, b in ((j.left, j.right), (j.right, j.left)):
                    if a == node and b not in seen:
                        if b == goal:
                            return path + [j]
                        seen.add(b)
                        frontier.append((b, path + [j]))
        raise ValueError(f"no declared join path from {start} to {goal}")

    def compile(self, metric: str, by: Iterable[str] = (), where: Iterable[str] = (),
                order_desc: bool = True, limit: int | None = None) -> str:
        if metric not in self.metrics:
            raise KeyError(f"unknown metric {metric!r}; known: {sorted(self.metrics)}")
        m = self.metrics[metric]
        dims = []
        for name in by:
            if name not in self.dimensions:
                raise KeyError(f"unknown dimension {name!r}; known: {sorted(self.dimensions)}")
            dims.append(self.dimensions[name])
        joins: list[Join] = []
        for d in dims:
            for j in self._join_path(m.table, d.table):
                if j not in joins:
                    joins.append(j)
        joined, sql_joins = {m.table}, []
        for j in joins:
            other = j.right if j.left in joined else j.left
            sql_joins.append(f"JOIN {other} ON {j.on}")
            joined.add(other)
        select = [f"{d.expr} AS {d.name}" for d in dims] + [f"{m.expr} AS {m.name}"]
        sql = f"SELECT {', '.join(select)} FROM {m.table}"
        if sql_joins:
            sql += " " + " ".join(sql_joins)
        where = list(where)
        if where:
            sql += " WHERE " + " AND ".join(f"({w})" for w in where)
        if dims:
            sql += " GROUP BY " + ", ".join(d.expr for d in dims)
            sql += f" ORDER BY {m.name} {'DESC' if order_desc else 'ASC'}"
        if limit:
            sql += f" LIMIT {int(limit)}"
        return sql


# --------------------------------------------------------------------------------------------
# 4. Guarded, read-only execution
# --------------------------------------------------------------------------------------------


class GuardError(PermissionError):
    """The query was refused before or during execution (not a SQL bug)."""


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[tuple]
    truncated: bool = False


_ALLOWED_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION,
                    getattr(sqlite3, "SQLITE_RECURSIVE", 33)}


def _read_only_authorizer(action, *_args):
    return sqlite3.SQLITE_OK if action in _ALLOWED_ACTIONS else sqlite3.SQLITE_DENY


def _clear_hooks(conn: sqlite3.Connection) -> None:
    if sys.version_info >= (3, 11):
        conn.set_authorizer(None)         # clearing is supported from Python 3.11
    else:                                 # pragma: no cover - on 3.10 None would deny everything
        conn.set_authorizer(lambda *a: sqlite3.SQLITE_OK)
    conn.set_progress_handler(None, 0)


def check_sql_shape(sql: str) -> str:
    """Cheap static checks before the database sees the query. Returns the cleaned SQL."""
    s = sql.strip().rstrip(";").strip()
    if not s:
        raise GuardError("empty query")
    if ";" in re.sub(r"'(?:[^']|'')*'", "''", s):
        raise GuardError("multiple statements are not allowed")
    if not re.match(r"^(select|with)\b", s, re.I):
        raise GuardError("only SELECT / WITH queries are allowed")
    return s


def execute_readonly(conn: sqlite3.Connection, sql: str, max_rows: int = 100,
                     max_vm_steps: int | None = 5_000_000) -> QueryResult:
    """Run one SELECT with three layers of defence.

    1. ``check_sql_shape``: single statement, starts with SELECT/WITH.
    2. ``set_authorizer``: SQLite itself refuses anything but reads (no INSERT, PRAGMA, ATTACH...).
       In a real warehouse this layer is the *service principal's grants* (SELECT-only on gold).
    3. ``set_progress_handler``: aborts runaway queries (the warehouse equivalent is a statement
       timeout / query-cost limit), and ``max_rows`` caps what is fetched.
    """
    s = check_sql_shape(sql)
    steps = {"n": 0}

    def _progress():
        steps["n"] += 1
        return 1 if max_vm_steps is not None and steps["n"] * 1000 > max_vm_steps else 0

    conn.set_authorizer(_read_only_authorizer)
    conn.set_progress_handler(_progress, 1000)
    try:
        cur = conn.execute(s)
        rows = cur.fetchmany(max_rows + 1)
        cols = [d[0] for d in (cur.description or [])]
    except sqlite3.DatabaseError as e:
        msg = str(e)
        if "not authorized" in msg:
            raise GuardError(f"refused by read-only guard: {msg}") from e
        if "interrupted" in msg:
            raise GuardError("query aborted: exceeded the execution budget") from e
        raise
    finally:
        _clear_hooks(conn)
    return QueryResult(cols, [tuple(r) for r in rows[:max_rows]], truncated=len(rows) > max_rows)


# --------------------------------------------------------------------------------------------
# 5. The pipeline: retrieve -> prompt -> generate -> execute -> repair
# --------------------------------------------------------------------------------------------


def extract_sql(text: str) -> str:
    """Pull SQL out of a model reply: a ```sql fenced block, else from the first SELECT/WITH."""
    m = re.search(r"```(?:sql)?\s*(.*?)```", text, re.S | re.I)
    if m:
        return m.group(1).strip()
    m = re.search(r"\b(select|with)\b.*", text, re.S | re.I)
    return m.group(0).strip() if m else text.strip()


@dataclass
class Attempt:
    sql: str
    error: str | None = None


@dataclass
class SQLAnswer:
    question: str
    sql: str | None
    result: QueryResult | None
    tables: list[str]
    attempts: list[Attempt]
    clarification: str | None = None

    @property
    def ok(self) -> bool:
        return self.result is not None


PROMPT = """You are an expert SQLite analyst. Write ONE read-only query that answers the question.
<schema>
{schema}
</schema>
<metrics>
{metrics}
</metrics>
<examples>
{examples}
</examples>
<evidence>
{evidence}
</evidence>
<question>{question}</question>
Rules:
- Use only tables and columns in <schema>. If the question cannot be answered from them, reply exactly: MISSING: <what is missing>
- When a metric in <metrics> matches the question, use its definition exactly.
- Return only SQL in a ```sql block."""

REPAIR = """The previous query failed.
<sql>
{sql}
</sql>
<error>{error}</error>
Fix it. Use only tables and columns in <schema>. Return only SQL in a ```sql block.
"""


class TextToSQL:
    def __init__(self, llm, conn: sqlite3.Connection, retriever: SchemaRetriever,
                 semantic: SemanticLayer | None = None, examples: list[tuple[str, str]] | None = None,
                 k: int = 3, max_repairs: int = 2, max_rows: int = 100):
        self.llm, self.conn, self.retriever, self.semantic = llm, conn, retriever, semantic
        self.examples, self.k, self.max_repairs, self.max_rows = examples or [], k, max_repairs, max_rows

    def build_prompt(self, question: str, evidence: str = "") -> tuple[str, list[TableCard]]:
        cards = self.retriever.retrieve(question, k=self.k)
        metrics = ""
        if self.semantic:
            found, _ = self.semantic.find(question)
            metrics = self.semantic.prompt_block(found)
        examples = "\n".join(f"Q: {q}\nSQL: {s}" for q, s in self.examples)
        prompt = PROMPT.format(schema="\n\n".join(c.ddl() for c in cards), metrics=metrics or "(none)",
                               examples=examples or "(none)", evidence=evidence or "(none)", question=question)
        return prompt, cards

    def run(self, question: str, evidence: str = "") -> SQLAnswer:
        prompt, cards = self.build_prompt(question, evidence)
        tables = [c.name for c in cards]
        attempts: list[Attempt] = []
        reply = self.llm.complete(prompt)
        for i in range(self.max_repairs + 1):
            if reply.strip().upper().startswith("MISSING:"):
                return SQLAnswer(question, None, None, tables, attempts, clarification=reply.strip())
            sql = extract_sql(reply)
            try:
                result = execute_readonly(self.conn, sql, max_rows=self.max_rows)
                attempts.append(Attempt(sql))
                return SQLAnswer(question, sql, result, tables, attempts)
            except GuardError as e:  # never "repair" a refused write: stop and surface it
                attempts.append(Attempt(sql, str(e)))
                return SQLAnswer(question, sql, None, tables, attempts)
            except sqlite3.Error as e:
                attempts.append(Attempt(sql, f"{type(e).__name__}: {e}"))
                if i == self.max_repairs:
                    break
                reply = self.llm.complete(prompt + "\n\n" + REPAIR.format(sql=sql, error=attempts[-1].error))
        return SQLAnswer(question, attempts[-1].sql, None, tables, attempts)


# --------------------------------------------------------------------------------------------
# 6. Evaluation: execution accuracy on Spider / BIRD-format data
# --------------------------------------------------------------------------------------------


@dataclass
class Example:
    question: str
    gold_sql: str
    db_id: str = ""
    evidence: str = ""
    difficulty: str = ""
    question_id: int | str | None = None


def load_examples(path: str | Path) -> list[Example]:
    """Read Spider (``query``) or BIRD (``SQL`` + ``evidence`` + ``difficulty``) JSON lists."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out = []
    for i, d in enumerate(data):
        gold = d.get("SQL", d.get("query"))
        if gold is None or "question" not in d:
            raise ValueError(f"record {i} has no question/SQL (expected Spider or BIRD format)")
        out.append(Example(d["question"], gold, d.get("db_id", ""), d.get("evidence", ""),
                           d.get("difficulty", ""), d.get("question_id", i)))
    return out


def _norm_value(v, ndigits: int):
    if isinstance(v, float):
        v = round(v, ndigits)
        return int(v) if v.is_integer() else v
    return v


def results_match(pred: list[tuple], gold: list[tuple], order_matters: bool = False,
                  ndigits: int = 6, ignore_column_order: bool = True) -> bool:
    """Execution match: same rows (as a multiset, or a list when order matters).

    * Floats are rounded (``1.0`` == ``1``) so ``AVG`` vs ``SUM/COUNT`` differences don't count.
    * ``ignore_column_order`` compares each row's values as a sorted multiset, so
      ``SELECT country, revenue`` matches ``SELECT revenue, country``.
    """
    def norm(rows):
        out = []
        for r in rows:
            vals = tuple(_norm_value(v, ndigits) for v in r)
            if ignore_column_order:
                vals = tuple(sorted(vals, key=lambda x: (type(x).__name__ != "str", repr(x))))
            out.append(vals)
        return out

    p, g = norm(pred), norm(gold)
    return p == g if order_matters else Counter(p) == Counter(g)


def _normalize_sql(sql: str) -> str:
    return re.sub(r"\s+", " ", sql.strip().rstrip(";")).lower()


@dataclass
class Failure:
    example: Example
    pred_sql: str | None
    reason: str


@dataclass
class EvalReport:
    n: int
    correct: int
    exact_match: int
    by_difficulty: dict[str, tuple[int, int]]
    failures: list[Failure]

    @property
    def execution_accuracy(self) -> float:
        return self.correct / self.n if self.n else 0.0

    @property
    def exact_match_rate(self) -> float:
        return self.exact_match / self.n if self.n else 0.0

    def summary(self) -> str:
        lines = [f"EX {self.execution_accuracy:.1%} ({self.correct}/{self.n}) · exact-match {self.exact_match_rate:.1%}"]
        for d, (c, n) in sorted(self.by_difficulty.items()):
            lines.append(f"  {d or 'unlabelled'}: {c}/{n}")
        for f in self.failures:
            lines.append(f"  ✗ [{f.example.question_id}] {f.example.question} -> {f.reason}")
        return "\n".join(lines)


def execution_accuracy(predict: Callable[[Example], str | None], examples: list[Example],
                       conn_for: Callable[[str], sqlite3.Connection], max_rows: int = 10_000) -> EvalReport:
    """Run gold and predicted SQL on the same database and compare results.

    ``predict`` maps an example to a SQL string (or ``None`` to abstain). ``conn_for(db_id)``
    returns the sqlite connection for that example (Spider/BIRD ship one ``.sqlite`` per db_id).
    """
    correct = em = 0
    by_diff: dict[str, list[int]] = {}
    failures: list[Failure] = []
    for ex in examples:
        bucket = by_diff.setdefault(ex.difficulty, [0, 0])
        bucket[1] += 1
        conn = conn_for(ex.db_id)
        gold = execute_readonly(conn, ex.gold_sql, max_rows=max_rows)
        pred_sql = predict(ex)
        if pred_sql is None:
            failures.append(Failure(ex, None, "abstained"))
            continue
        if _normalize_sql(pred_sql) == _normalize_sql(ex.gold_sql):
            em += 1
        try:
            pred = execute_readonly(conn, pred_sql, max_rows=max_rows)
        except (sqlite3.Error, GuardError) as e:
            failures.append(Failure(ex, pred_sql, f"error: {e}"))
            continue
        order = bool(re.search(r"\border\s+by\b", ex.gold_sql, re.I))
        if results_match(pred.rows, gold.rows, order_matters=order):
            correct += 1
            bucket[0] += 1
        else:
            failures.append(Failure(ex, pred_sql, f"wrong result: {pred.rows[:3]} vs gold {gold.rows[:3]}"))
    return EvalReport(len(examples), correct, em, {k: (v[0], v[1]) for k, v in by_diff.items()}, failures)


def schema_recall(retriever: SchemaRetriever, examples: list[Example], k: int = 3) -> float:
    """Share of gold tables that the retriever put in the prompt (averaged over examples)."""
    known = list(retriever.by_name)
    scores = []
    for ex in examples:
        gold = tables_in_sql(ex.gold_sql, known)
        if not gold:
            continue
        got = {c.name for c in retriever.retrieve(ex.question, k=k)}
        scores.append(len(gold & got) / len(gold))
    return sum(scores) / len(scores) if scores else 0.0


# --------------------------------------------------------------------------------------------
# 7. A small demo warehouse (+ decoy tables) and a BIRD-format dev set
# --------------------------------------------------------------------------------------------

DEMO_DESCRIPTIONS = {
    "dim_customer": "One row per customer: name, country and segment.",
    "dim_product": "One row per product with its category.",
    "fact_sales": "One row per order line: date, customer, product, quantity, net amount after "
                  "discount, and whether it was returned.",
}
DEMO_COLUMN_DESCRIPTIONS = {
    "fact_sales": {"net_amount": "line amount after discount, in EUR",
                   "is_returned": "1 if the line was returned and refunded",
                   "sale_date": "ISO date YYYY-MM-DD"},
    "dim_customer": {"segment": "Enterprise or SMB"},
}

_DECOY_DOMAINS = ["hr", "ops", "finance", "marketing", "iot", "support", "logistics", "security",
                  "legal", "procurement"]
_DECOY_ENTITIES = ["employee", "ticket", "invoice", "campaign", "sensor_reading", "shipment", "audit_log",
                   "contract", "vendor", "budget"]


def build_demo_warehouse(conn: sqlite3.Connection, n_decoys: int = 0) -> dict[str, str]:
    """Create a 3-table star schema plus ``n_decoys`` unrelated tables. Returns table descriptions."""
    conn.executescript("""
    create table dim_customer(customer_id integer primary key, name text, country text, segment text);
    create table dim_product(product_id integer primary key, name text, category text);
    create table fact_sales(
        sale_id integer primary key, sale_date text,
        customer_id integer references dim_customer(customer_id),
        product_id integer references dim_product(product_id),
        quantity integer, net_amount real, is_returned integer);
    insert into dim_customer values
        (1,'Contoso','Germany','Enterprise'),(2,'Fabrikam','France','SMB'),
        (3,'Northwind','Germany','SMB'),(4,'Tailspin','Spain','Enterprise');
    insert into dim_product values
        (10,'Lakehouse Pro','Software'),(11,'Edge Gateway','Hardware'),(12,'Support Plan','Services');
    insert into fact_sales values
        (100,'2026-10-03',1,10,2,2000.0,0),(101,'2026-10-15',2,11,1,500.0,0),
        (102,'2026-10-20',3,12,3,300.0,1),(103,'2026-11-02',1,11,4,2000.0,0),
        (104,'2026-11-09',4,10,1,1000.0,0),(105,'2026-11-21',2,12,2,200.0,0),
        (106,'2026-11-28',3,10,1,1000.0,1),(107,'2026-12-01',4,12,5,500.0,0);
    """)
    descriptions = dict(DEMO_DESCRIPTIONS)
    for i in range(n_decoys):
        dom, ent = _DECOY_DOMAINS[i % len(_DECOY_DOMAINS)], _DECOY_ENTITIES[(i // len(_DECOY_DOMAINS)) % len(_DECOY_ENTITIES)]
        name = f"{dom}_{ent}_{i}"
        conn.execute(f"create table {name}(id integer primary key, {ent}_code text, status text, "
                     f"created_at text, amount real)")
        descriptions[name] = f"{dom.title()} {ent.replace('_', ' ')} records with status and amount."
    return descriptions


DEMO_SEMANTIC = SemanticLayer(
    metrics=[
        Metric("revenue", "SUM(CASE WHEN fact_sales.is_returned = 0 THEN fact_sales.net_amount ELSE 0 END)",
               "fact_sales", "net amount of order lines that were not returned", ("sales", "turnover")),
        Metric("orders", "COUNT(DISTINCT fact_sales.sale_id)", "fact_sales", "number of order lines",
               ("order count",)),
        Metric("units", "SUM(fact_sales.quantity)", "fact_sales", "quantity sold incl. returns",
               ("quantity", "units sold")),
    ],
    dimensions=[
        Dimension("country", "dim_customer.country", "dim_customer", synonyms=("countries",)),
        Dimension("segment", "dim_customer.segment", "dim_customer"),
        Dimension("category", "dim_product.category", "dim_product", synonyms=("product category",)),
        Dimension("month", "substr(fact_sales.sale_date, 1, 7)", "fact_sales", synonyms=("monthly",)),
    ],
    joins=[
        Join("fact_sales", "dim_customer", "fact_sales.customer_id = dim_customer.customer_id"),
        Join("fact_sales", "dim_product", "fact_sales.product_id = dim_product.product_id"),
    ],
)

# BIRD-style records (question / evidence / SQL / difficulty). Written for this repo, not copied.
DEMO_DEV_SET = [
    {"question_id": 0, "db_id": "demo", "difficulty": "simple",
     "question": "How many customers are there in Germany?", "evidence": "",
     "SQL": "SELECT COUNT(*) FROM dim_customer WHERE country = 'Germany'"},
    {"question_id": 1, "db_id": "demo", "difficulty": "simple",
     "question": "List the product names in the Software category.", "evidence": "",
     "SQL": "SELECT name FROM dim_product WHERE category = 'Software'"},
    {"question_id": 2, "db_id": "demo", "difficulty": "moderate",
     "question": "What is the revenue by country, highest first?",
     "evidence": "revenue = SUM(net_amount) of order lines where is_returned = 0",
     "SQL": "SELECT c.country, SUM(CASE WHEN s.is_returned = 0 THEN s.net_amount ELSE 0 END) AS revenue "
            "FROM fact_sales s JOIN dim_customer c ON s.customer_id = c.customer_id "
            "GROUP BY c.country ORDER BY revenue DESC"},
    {"question_id": 3, "db_id": "demo", "difficulty": "moderate",
     "question": "How many units were sold per product category?", "evidence": "",
     "SQL": "SELECT p.category, SUM(s.quantity) FROM fact_sales s JOIN dim_product p "
            "ON s.product_id = p.product_id GROUP BY p.category"},
    {"question_id": 4, "db_id": "demo", "difficulty": "moderate",
     "question": "What was the revenue in November 2026?",
     "evidence": "revenue excludes returned lines; November 2026 means sale_date starting with '2026-11'",
     "SQL": "SELECT SUM(net_amount) FROM fact_sales WHERE is_returned = 0 AND sale_date LIKE '2026-11%'"},
    {"question_id": 5, "db_id": "demo", "difficulty": "challenging",
     "question": "Which Enterprise customer has the highest revenue?",
     "evidence": "revenue excludes returned lines",
     "SQL": "SELECT c.name FROM fact_sales s JOIN dim_customer c ON s.customer_id = c.customer_id "
            "WHERE c.segment = 'Enterprise' AND s.is_returned = 0 GROUP BY c.customer_id "
            "ORDER BY SUM(s.net_amount) DESC LIMIT 1"},
]
