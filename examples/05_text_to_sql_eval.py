"""Text-to-SQL with a semantic layer, schema retrieval, guarded execution and an EX eval harness.

Offline by default: a scripted "model" answers the 6 demo questions (one of them wrongly, on purpose)
over a warehouse with 200 decoy tables, then the harness scores it.

    python examples/05_text_to_sql_eval.py

Real model:   USE_REAL_LLM=1 OPENAI_API_KEY=... python examples/05_text_to_sql_eval.py
              (or set OPENAI_BASE_URL=http://localhost:11434/v1 MODEL=qwen3 for Ollama)

Public dataset (BIRD mini-dev or Spider 1.0, downloaded yourself; not run in CI):
    USE_REAL_LLM=1 python examples/05_text_to_sql_eval.py \
        --dataset path/to/mini_dev_sqlite.json --db-root path/to/dev_databases --limit 50
    # expects <db-root>/<db_id>/<db_id>.sqlite, which is how BIRD and Spider ship their databases
"""
import argparse
import os
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ailearn.llm import ScriptedLLM  # noqa: E402
from ailearn.text_to_sql import (  # noqa: E402
    DEMO_COLUMN_DESCRIPTIONS, DEMO_DEV_SET, DEMO_SEMANTIC, Example, SchemaRetriever, TextToSQL,
    build_demo_warehouse, execution_accuracy, introspect_sqlite, load_examples, schema_recall,
)


def make_llm(scripted: list[str]):
    if os.getenv("USE_REAL_LLM"):
        from ailearn.llm import OpenAICompatibleLLM
        return OpenAICompatibleLLM(model=os.getenv("MODEL", "gpt-6-luna"), base_url=os.getenv("OPENAI_BASE_URL"))
    return ScriptedLLM(scripted)


def demo() -> None:
    conn = sqlite3.connect(":memory:")
    desc = build_demo_warehouse(conn, n_decoys=200)
    cards = introspect_sqlite(conn, desc, DEMO_COLUMN_DESCRIPTIONS)
    retriever = SchemaRetriever(cards, synonyms=DEMO_SEMANTIC.synonyms_to_tables())
    exs = [Example(d["question"], d["SQL"], d["db_id"], d["evidence"], d["difficulty"], d["question_id"])
           for d in DEMO_DEV_SET]
    print(f"{len(cards)} tables in the warehouse; schema recall@3 on the dev set = "
          f"{schema_recall(retriever, exs, k=3):.0%}\n")

    # What a decent model would write (q4 forgets to exclude returns: the classic metric bug).
    llm = make_llm([
        "```sql\nSELECT COUNT(*) FROM dim_customer WHERE country = 'Germany'\n```",
        "```sql\nSELECT name FROM dim_product WHERE category = 'Software'\n```",
        "```sql\n" + DEMO_SEMANTIC.compile("revenue", by=["country"]) + "\n```",
        "```sql\nSELECT p.category, SUM(s.quantity) FROM fact_sales s JOIN dim_product p "
        "ON s.product_id = p.product_id GROUP BY p.category\n```",
        "```sql\nSELECT SUM(net_amount) FROM fact_sales WHERE sale_date LIKE '2026-11%'\n```",
        "```sql\nSELECT c.name FROM fact_sales s JOIN dim_customer c ON s.customer_id = c.customer_id "
        "WHERE c.segment = 'Enterprise' AND s.is_returned = 0 GROUP BY c.name "
        "ORDER BY SUM(s.net_amount) DESC LIMIT 1\n```",
    ])
    system = TextToSQL(llm, conn, retriever, semantic=DEMO_SEMANTIC)
    answers = {ex.question_id: system.run(ex.question, ex.evidence) for ex in exs}
    a = answers[2]
    print("Q:", a.question, "\nTables in prompt:", a.tables, "\nSQL:", a.sql, "\nRows:", a.result.rows, "\n")
    report = execution_accuracy(lambda ex: answers[ex.question_id].sql, exs, lambda _db: conn)
    print(report.summary())
    print("\nSemantic-layer route (no LLM):", DEMO_SEMANTIC.compile("revenue", by=["month"]))


def public_dataset(dataset: str, db_root: str, limit: int) -> None:  # pragma: no cover - needs data + model
    exs = load_examples(dataset)[:limit]
    conns: dict[str, sqlite3.Connection] = {}

    def conn_for(db_id: str) -> sqlite3.Connection:
        if db_id not in conns:
            path = Path(db_root) / db_id / f"{db_id}.sqlite"
            conns[db_id] = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        return conns[db_id]

    llm = make_llm([])
    systems: dict[str, TextToSQL] = {}

    def predict(ex: Example):
        if ex.db_id not in systems:
            conn = conn_for(ex.db_id)
            systems[ex.db_id] = TextToSQL(llm, conn, SchemaRetriever(introspect_sqlite(conn)), k=4)
        return systems[ex.db_id].run(ex.question, ex.evidence).sql

    print(execution_accuracy(predict, exs, conn_for).summary())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset")
    ap.add_argument("--db-root")
    ap.add_argument("--limit", type=int, default=50)
    a = ap.parse_args()
    if a.dataset:
        public_dataset(a.dataset, a.db_root, a.limit)
    else:
        demo()
