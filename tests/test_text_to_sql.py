"""Offline tests for the text-to-SQL deep dive (Deep Dive 9). No network, no keys: ScriptedLLM only."""
import json
import sqlite3

import pytest

from ailearn.llm import ScriptedLLM
from ailearn.text_to_sql import (
    DEMO_COLUMN_DESCRIPTIONS, DEMO_DEV_SET, DEMO_SEMANTIC, Example, GuardError, SchemaRetriever, TextToSQL,
    build_demo_warehouse, execute_readonly, execution_accuracy, extract_sql, introspect_sqlite, load_examples,
    results_match, schema_recall, tables_in_sql,
)


@pytest.fixture
def wh():
    conn = sqlite3.connect(":memory:")
    desc = build_demo_warehouse(conn, n_decoys=150)
    cards = introspect_sqlite(conn, desc, DEMO_COLUMN_DESCRIPTIONS)
    retriever = SchemaRetriever(cards, synonyms=DEMO_SEMANTIC.synonyms_to_tables())
    return conn, cards, retriever


def examples():
    return [Example(d["question"], d["SQL"], d["db_id"], d["evidence"], d["difficulty"], d["question_id"])
            for d in DEMO_DEV_SET]


# ---------------- metadata & retrieval ----------------

def test_introspection_builds_cards_with_fks_and_samples(wh):
    _, cards, _ = wh
    fact = next(c for c in cards if c.name == "fact_sales")
    assert {fk.ref_table for fk in fact.foreign_keys} == {"dim_customer", "dim_product"}
    country = next(c for c in next(c for c in cards if c.name == "dim_customer").columns if c.name == "country")
    assert "Germany" in country.sample_values
    ddl = fact.ddl()
    assert "net_amount REAL,  -- line amount after discount" in ddl and "FK customer_id -> dim_customer" in ddl


def test_retriever_finds_star_schema_among_150_decoys(wh):
    _, cards, retriever = wh
    assert len(cards) == 153
    got = [c.name for c in retriever.retrieve("What is the revenue by country?", k=3)]
    assert {"fact_sales", "dim_customer"} <= set(got)
    assert all(not n.startswith(("hr_", "ops_", "finance_")) for n in got)


def test_fk_expansion_adds_dimension_tables():
    conn = sqlite3.connect(":memory:")
    build_demo_warehouse(conn)
    cards = introspect_sqlite(conn)
    plain = SchemaRetriever(cards, expand_fk=False).retrieve("returned order lines quantity", k=1)
    expanded = SchemaRetriever(cards).retrieve("returned order lines quantity", k=1)
    assert [c.name for c in plain] == ["fact_sales"]
    assert {"dim_customer", "dim_product"} <= {c.name for c in expanded}


def test_schema_recall_on_demo_dev_set(wh):
    _, _, retriever = wh
    assert schema_recall(retriever, examples(), k=3) == 1.0
    assert tables_in_sql("select * from fact_sales s join dim_customer c on 1", ["fact_sales", "dim_customer",
                                                                                  "dim_product"]) == {
        "fact_sales", "dim_customer"}


# ---------------- semantic layer ----------------

def test_semantic_layer_compiles_metric_by_dimension(wh):
    conn, _, _ = wh
    sql = DEMO_SEMANTIC.compile("revenue", by=["country"])
    assert "JOIN dim_customer" in sql
    assert execute_readonly(conn, sql).rows == [("Germany", 4000.0), ("Spain", 1500.0), ("France", 700.0)]


def test_semantic_layer_two_joins_filters_and_errors(wh):
    conn, _, _ = wh
    sql = DEMO_SEMANTIC.compile("units", by=["category", "segment"], where=["dim_customer.segment = 'SMB'"])
    rows = execute_readonly(conn, sql).rows
    assert ("Services", "SMB", 5) in rows and all(r[1] == "SMB" for r in rows)
    with pytest.raises(KeyError):
        DEMO_SEMANTIC.compile("profit")
    with pytest.raises(KeyError):
        DEMO_SEMANTIC.compile("revenue", by=["region"])


def test_semantic_find_uses_synonyms():
    metrics, dims = DEMO_SEMANTIC.find("Show monthly turnover per product category")
    assert [m.name for m in metrics] == ["revenue"]
    assert {d.name for d in dims} == {"month", "category"}
    assert "is_returned = 0" in DEMO_SEMANTIC.prompt_block(metrics)


# ---------------- guarded execution ----------------

@pytest.mark.parametrize("sql", [
    "DELETE FROM fact_sales",
    "select 1; drop table fact_sales",
    "PRAGMA table_info(fact_sales)",
    "WITH x AS (SELECT 1) DELETE FROM fact_sales",
])
def test_guard_refuses_non_reads(wh, sql):
    conn, _, _ = wh
    with pytest.raises(GuardError):
        execute_readonly(conn, sql)
    assert conn.execute("select count(*) from fact_sales").fetchone()[0] == 8  # nothing changed


def test_guard_allows_cte_semicolon_in_string_and_caps_rows(wh):
    conn, _, _ = wh
    r = execute_readonly(conn, "WITH g AS (SELECT * FROM dim_customer WHERE country = 'Germany') "
                               "SELECT name, 'a;b' FROM g;")
    assert sorted(r.rows) == [("Contoso", "a;b"), ("Northwind", "a;b")] and r.columns[0] == "name"
    capped = execute_readonly(conn, "SELECT * FROM fact_sales", max_rows=3)
    assert len(capped.rows) == 3 and capped.truncated
    # hooks are removed afterwards: the connection works normally again
    assert conn.execute("pragma table_info(dim_product)").fetchall()


def test_guard_aborts_runaway_query(wh):
    conn, _, _ = wh
    runaway = "WITH RECURSIVE r(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM r) SELECT count(*) FROM r"
    with pytest.raises(GuardError, match="budget"):
        execute_readonly(conn, runaway, max_vm_steps=200_000)


def test_extract_sql():
    assert extract_sql("Sure!\n```sql\nSELECT 1\n```\nDone") == "SELECT 1"
    assert extract_sql("Here you go: select a from t") == "select a from t"


# ---------------- pipeline ----------------

def test_pipeline_prompt_has_only_relevant_schema_metrics_and_evidence(wh):
    conn, _, retriever = wh
    llm = ScriptedLLM(["```sql\n" + DEMO_SEMANTIC.compile("revenue", by=["country"]) + "\n```"])
    ans = TextToSQL(llm, conn, retriever, semantic=DEMO_SEMANTIC).run(
        "What is the revenue by country?", evidence="fiscal year = calendar year")
    assert ans.ok and ans.result.rows[0] == ("Germany", 4000.0) and len(ans.attempts) == 1
    prompt = llm.calls[0]
    assert "CREATE TABLE fact_sales" in prompt and "CREATE TABLE hr_" not in prompt
    assert "revenue = SUM(CASE WHEN fact_sales.is_returned = 0" in prompt
    assert "fiscal year = calendar year" in prompt


def test_pipeline_repairs_with_error_feedback(wh):
    conn, _, retriever = wh
    llm = ScriptedLLM([
        "```sql\nSELECT country, SUM(amount) FROM fact_sales GROUP BY country\n```",
        "```sql\nSELECT c.country, SUM(s.net_amount) FROM fact_sales s JOIN dim_customer c "
        "ON s.customer_id = c.customer_id WHERE s.is_returned = 0 GROUP BY c.country\n```",
    ])
    ans = TextToSQL(llm, conn, retriever).run("revenue by country")
    assert ans.ok and len(ans.attempts) == 2
    assert "no such column" in ans.attempts[0].error
    assert "<error>OperationalError: no such column" in llm.calls[1]


def test_pipeline_gives_up_after_max_repairs(wh):
    conn, _, retriever = wh
    llm = ScriptedLLM(["SELECT nope FROM fact_sales"] * 3)
    ans = TextToSQL(llm, conn, retriever, max_repairs=2).run("revenue")
    assert not ans.ok and len(ans.attempts) == 3 and len(llm.calls) == 3


def test_pipeline_does_not_retry_a_refused_write(wh):
    conn, _, retriever = wh
    llm = ScriptedLLM(["DELETE FROM fact_sales WHERE is_returned = 1", "should not be used"])
    ans = TextToSQL(llm, conn, retriever).run("remove returned sales")
    assert not ans.ok and "only SELECT" in ans.attempts[0].error and len(llm.calls) == 1
    assert conn.execute("select count(*) from fact_sales").fetchone()[0] == 8


def test_pipeline_surfaces_missing_information(wh):
    conn, _, retriever = wh
    ans = TextToSQL(ScriptedLLM(["MISSING: there is no profit or cost column"]), conn, retriever).run(
        "What is our profit margin?")
    assert ans.sql is None and ans.clarification.startswith("MISSING:")


# ---------------- evaluation harness ----------------

def test_results_match_rules():
    assert results_match([("b", 2), ("a", 1)], [("a", 1), ("b", 2)])                     # order-insensitive
    assert not results_match([("b", 2), ("a", 1)], [("a", 1), ("b", 2)], order_matters=True)
    assert results_match([(1.0000000001,)], [(1,)])                                       # float tolerance
    assert results_match([(4000.0, "Germany")], [("Germany", 4000)])                      # column order
    assert not results_match([("a",), ("a",)], [("a",)])                                  # multiset, not set


def test_load_examples_spider_and_bird_formats(tmp_path):
    spider = tmp_path / "spider_dev.json"
    spider.write_text(json.dumps([{"db_id": "concert_singer", "question": "How many singers?",
                                   "query": "SELECT count(*) FROM singer"}]))
    bird = tmp_path / "bird_dev.json"
    bird.write_text(json.dumps(DEMO_DEV_SET))
    s, b = load_examples(spider), load_examples(bird)
    assert s[0].gold_sql == "SELECT count(*) FROM singer" and s[0].db_id == "concert_singer"
    assert len(b) == 6 and b[2].evidence.startswith("revenue") and b[5].difficulty == "challenging"
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([{"question": "x"}]))
    with pytest.raises(ValueError):
        load_examples(bad)


def test_execution_accuracy_vs_exact_match(wh):
    conn, _, _ = wh
    exs = examples()
    rewrites = {  # same answers, different SQL text -> EX counts them, exact-match doesn't
        2: DEMO_SEMANTIC.compile("revenue", by=["country"]),
        3: "SELECT SUM(s.quantity), p.category FROM dim_product p JOIN fact_sales s USING (product_id) "
           "GROUP BY p.category",
    }

    def predict(ex):
        if ex.question_id == 4:
            return "SELECT SUM(net_amount) FROM fact_sales WHERE sale_date LIKE '2026-11%'"  # forgot returns
        if ex.question_id == 5:
            return None
        return rewrites.get(ex.question_id, ex.gold_sql)

    rep = execution_accuracy(predict, exs, lambda _db: conn)
    assert (rep.correct, rep.exact_match) == (4, 2)
    assert rep.execution_accuracy == pytest.approx(4 / 6)
    assert rep.by_difficulty == {"simple": (2, 2), "moderate": (2, 3), "challenging": (0, 1)}
    reasons = {f.example.question_id: f.reason for f in rep.failures}
    assert reasons[4].startswith("wrong result") and reasons[5] == "abstained"
    assert "EX 66.7%" in rep.summary()


def test_end_to_end_eval_of_pipeline_with_scripted_model(wh):
    conn, _, retriever = wh
    exs = examples()[:3]
    llm = ScriptedLLM([
        "```sql\nSELECT COUNT(*) FROM dim_customer WHERE country = 'Germany'\n```",
        "```sql\nSELECT name FROM dim_product WHERE category = 'software'\n```",  # case bug -> wrong result
        "```sql\n" + DEMO_SEMANTIC.compile("revenue", by=["country"]) + "\n```",
    ])
    system = TextToSQL(llm, conn, retriever, semantic=DEMO_SEMANTIC)
    rep = execution_accuracy(lambda ex: system.run(ex.question, ex.evidence).sql, exs, lambda _db: conn)
    assert rep.correct == 2 and rep.failures[0].example.question_id == 1
