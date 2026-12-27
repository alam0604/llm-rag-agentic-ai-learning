# Deep Dive 9 · Text-to-SQL that you can trust

> **Code:** [`src/ailearn/text_to_sql.py`](../../src/ailearn/text_to_sql.py) (semantic layer, schema retrieval, read-only guard, repair loop, EX harness) · **Tests:** [`tests/test_text_to_sql.py`](../../tests/test_text_to_sql.py) (23 offline tests with `ScriptedLLM`) · **Demo:** [`examples/05_text_to_sql_eval.py`](../../examples/05_text_to_sql_eval.py)
> **Prereq:** [Lesson 08 §3](../08-for-data-engineers.md#3-use-case-text-to-sql-talk-to-your-warehouse-agent) (the basic text-to-SQL agent), [Lesson 03](../03-embeddings-and-vector-databases.md) (BM25 / hybrid retrieval), [Deep Dive 5](05-evaluation-and-observability.md) (evaluation).
> Standard library `sqlite3` only (Python ≥ 3.10; `set_authorizer(None)` needs 3.11+, with a fallback). Platform facts checked against the Databricks, Microsoft Learn, BIRD and Spider 2.0 pages in December 2026.

## 🎯 Learning goals
By the end you can:
1. Explain why "just give the model the schema" fails on a real warehouse, and name the four fixes.
2. Build a **semantic layer** so "revenue" has one governed definition, and compile metric queries without an LLM.
3. Do **schema retrieval** over hundreds of tables with table cards, sample values and foreign-key expansion.
4. Execute model-written SQL behind a **real read-only guard** (authorizer + budget + row cap), not a regex.
5. Run a **generate → execute → repair** loop that knows when *not* to retry.
6. Measure **execution accuracy (EX)** on Spider/BIRD-format data and explain why exact-match lies.
7. Map all of this onto **Databricks Genie + metric views** and **Fabric data agents**.

## Contents
1. [Why text-to-SQL is hard](#1-why-text-to-sql-is-hard)
2. [The architecture](#2-the-architecture)
3. [A semantic layer: one definition of revenue](#3-a-semantic-layer)
4. [Schema retrieval for hundreds of tables](#4-schema-retrieval-for-hundreds-of-tables)
5. [Guarded execution](#5-guarded-execution)
6. [Generate, execute, repair](#6-generate-execute-repair)
7. [Evaluation: execution accuracy on public datasets](#7-evaluation-execution-accuracy)
8. [Worked example](#8-worked-example)
9. [Data-engineer angle: Databricks & Fabric](#9-data-engineer-angle)
10. [Developer angle](#10-developer-angle)

---

## 1. Why text-to-SQL is hard

Demos use three tables with obvious names. Production has 400 tables, three columns called `amount`, and a CFO who means "net of returns" when she says revenue. The failures fall into four groups:

| Failure | Example | Fix in this deep dive |
|---|---|---|
| **Ambiguous business terms** | "revenue" summed over returned lines too | semantic layer (§3) |
| **Too much schema** | 400 table DDLs don't fit, or drown the right 3 | schema retrieval (§4) |
| **Unsafe or runaway SQL** | `DELETE`, a cross join over 2 billion rows | guarded execution (§5) |
| **Silently wrong answers** | query runs, number is wrong, nobody notices | execution-accuracy evals (§7) |

The last one is the dangerous one. A SQL error is loud; a plausible wrong number goes into a board deck. That is why this deep dive spends as long on **measuring** as on generating.

Benchmarks show the gap. On **BIRD** (12,751 question/SQL pairs over 95 real databases, 33.4 GB), the best listed system reaches about 83.6% execution accuracy on the test set, against about 93% for human data engineers and students. On **Spider 2.0** (enterprise workflows on BigQuery, Snowflake and SQLite, ICLR 2025), even the best agents in the *Lite* setting sit around 76%. Those are curated datasets with clean questions; your users ask messier ones.

---

## 2. The architecture

```mermaid
flowchart LR
    Q["Question<br/>'revenue by country?'"] --> SL{"Matches a governed<br/>metric x dimensions?"}
    SL -->|yes| C["Compile SQL<br/>from the semantic layer"]
    SL -->|no| R["Retrieve 3-6 tables<br/>(table cards + FK expansion)"]
    R --> P["Prompt: schema + metric defs<br/>+ examples + evidence"]
    P --> L["LLM writes SQL"]
    L --> G["Guarded execution<br/>(read-only, budget, row cap)"]
    C --> G
    G -->|SQL error| L
    G -->|refused| X["Stop and show why"]
    G -->|rows| A["Answer + show the SQL"]
```

Two routes. The **trusted route** (left branch) handles the questions you can predict: governed metrics sliced by known dimensions, compiled to SQL with no model involvement. The **generative route** handles everything else, with retrieval to keep the prompt small and a guard to keep the database safe. Both end in the same executor, and both show the user the SQL.

Every box maps to code:

| Box | `ailearn.text_to_sql` |
|---|---|
| Table cards | `introspect_sqlite`, `TableCard.ddl()` |
| Retrieve | `SchemaRetriever.retrieve` |
| Semantic layer | `SemanticLayer.find / prompt_block / compile` |
| Guarded execution | `execute_readonly` |
| Generate + repair | `TextToSQL.run` |
| Evaluate | `load_examples`, `execution_accuracy`, `schema_recall` |

---

## 3. A semantic layer

A **semantic layer** stores business definitions once: *metrics* (aggregates such as revenue), *dimensions* (country, month) and the *joins* between their tables. Text-to-SQL uses it in two ways.

**(a) As prompt context.** `SemanticLayer.find(question)` matches metric and dimension names and synonyms ("turnover" → revenue) and `prompt_block()` writes the definitions into `<metrics>`. The model still writes the SQL, but it no longer guesses what "revenue" means.

**(b) As a compiler.** If the question is "metric by dimensions", `compile()` builds the SQL itself, finding join paths with a breadth-first search over the declared joins:

```python
from ailearn.text_to_sql import DEMO_SEMANTIC
DEMO_SEMANTIC.compile("revenue", by=["country"])
# SELECT dim_customer.country AS country,
#        SUM(CASE WHEN fact_sales.is_returned = 0 THEN fact_sales.net_amount ELSE 0 END) AS revenue
# FROM fact_sales JOIN dim_customer ON fact_sales.customer_id = dim_customer.customer_id
# GROUP BY dim_customer.country ORDER BY revenue DESC
```

```mermaid
flowchart TD
    M["metric: revenue<br/>SUM(net_amount) where not returned<br/>table: fact_sales"] --> J{"dimension table<br/>= metric table?"}
    D["dimension: country<br/>dim_customer.country"] --> J
    J -->|no| BFS["BFS over declared joins<br/>fact_sales to dim_customer"]
    J -->|yes| S["no join"]
    BFS --> SQL["SELECT dims, metric<br/>FROM fact JOIN ...<br/>GROUP BY dims"]
    S --> SQL
```

Why bother when the model can write a join? Because the compiled route is **deterministic, reviewable and testable**: the same question gives the same SQL every time, and a change to the revenue definition is one reviewed edit. In the demo, the scripted model forgets to exclude returns for "revenue in November" (4,200 instead of 3,200) even with the definition in the prompt. The compiled route can't make that mistake.

> 💡 **Rule of thumb:** compile what you can predict, generate what you can't, and track how often you fall back to generation. That ratio tells you which metrics to add next.

---

## 4. Schema retrieval for hundreds of tables

Putting every table's DDL in the prompt stops working somewhere between 30 and 100 tables: it costs tokens on every question, and the right tables get lost among look-alikes. Treat the schema like a document collection and **retrieve** from it.

### 4.1 Table cards
`introspect_sqlite()` builds one `TableCard` per table: name, description, columns with types and descriptions, foreign keys and a few **sample values** for text columns. `ddl()` renders it as commented `CREATE TABLE`, the format models read best:

```sql
-- One row per order line: date, customer, product, quantity, net amount after discount, ...
CREATE TABLE fact_sales (
  sale_id INTEGER,
  sale_date TEXT,  -- ISO date YYYY-MM-DD e.g. '2026-10-03', '2026-10-15', '2026-10-20'
  ...
  net_amount REAL,  -- line amount after discount, in EUR
  is_returned INTEGER  -- 1 if the line was returned and refunded
  -- FK customer_id -> dim_customer.customer_id
);
```

Sample values earn their place: the question "How many customers are there in **Germany**?" retrieves `dim_customer` because "Germany" appears among its sample values, not because any name matches. They also show the model that it is `'Germany'`, not `'DE'`.

### 4.2 Retrieve, then expand
```mermaid
flowchart LR
    Q["question"] --> B["BM25 over<br/>table cards"]
    Q --> S["semantic-layer synonyms<br/>(turnover to fact_sales)"]
    B --> TOP["top-k tables"]
    S --> TOP
    TOP --> FK["+ FK parents<br/>(one hop)"]
    FK --> CAP["cap at max_tables"]
    CAP --> PROMPT["prompt schema"]
```

1. **Lexical retrieval** (BM25) over `index_text()`, which splits `fact_sales` into "fact sales". Table and column names are exact terms, which is where keyword search shines; add embeddings with [`hybrid.py`](../../src/ailearn/hybrid.py) when users paraphrase a lot.
2. **Synonyms** from the semantic layer get a big boost, so a governed term always pulls in its table.
3. **Foreign-key expansion**: users say "by country", not "join `dim_customer`". Adding each retrieved table's FK parents brings in the dimensions a fact table needs.

The tests build the 3-table star schema plus **150 decoy tables** (`hr_employee_0`, `logistics_invoice_37`, …) and check that "revenue by country" retrieves `fact_sales` and `dim_customer` and none of the decoys.

### 4.3 Measure retrieval separately
If the right table never reaches the prompt, no model can recover. `schema_recall(retriever, examples, k)` extracts the gold tables from each gold SQL and reports what share were retrieved. Track it next to EX: a drop in EX with stable recall points at generation; a drop in recall points at metadata.

**At real scale:** go two stages (pick tables, then columns for wide tables), keep descriptions in the catalog (Unity Catalog comments, Purview / OneLake catalog descriptions) so every tool benefits, and generate missing descriptions with an LLM plus human review ([Lesson 08](../08-for-data-engineers.md)).

---

## 5. Guarded execution

A regex that checks for `SELECT` at the start is a speed bump, not a guard: `WITH x AS (SELECT 1) DELETE FROM fact_sales` starts with `WITH`. `execute_readonly()` stacks three layers:

```mermaid
flowchart TD
    SQL["model SQL"] --> L1{"1 · shape check<br/>one statement?<br/>starts SELECT/WITH?"}
    L1 -->|no| R1["GuardError"]
    L1 -->|yes| L2{"2 · engine authorizer<br/>only READ / SELECT /<br/>FUNCTION / RECURSIVE"}
    L2 -->|denied| R2["GuardError"]
    L2 -->|ok| L3{"3 · budget<br/>VM steps, row cap"}
    L3 -->|over| R3["GuardError: budget"]
    L3 -->|ok| OK["QueryResult(columns, rows, truncated)"]
```

1. **Shape check** (`check_sql_shape`): strips one trailing `;`, refuses a second statement (ignoring semicolons inside string literals) and anything that doesn't start with `SELECT`/`WITH`.
2. **Engine-level authorizer**: `sqlite3.Connection.set_authorizer` lets SQLite ask permission for every action while it compiles the statement. We allow only reads, so `INSERT`, `DELETE`, `PRAGMA` and `ATTACH` are refused by the engine itself, wherever they hide. The hooks are removed afterwards.
3. **Budget**: `set_progress_handler` aborts a runaway query (a recursive CTE without an end, say), and `fetchmany(max_rows + 1)` caps rows and sets `truncated`.

In a warehouse, layer 2 is **the identity's grants**: run the agent as a service principal with `SELECT` on the curated schema only, and let Unity Catalog / OneLake security, row filters and column masks do the enforcing. Layer 3 is a **statement timeout** and a small, dedicated SQL warehouse or capacity. Prompt rules ("never write DELETE") are the last line, not the first.

---

## 6. Generate, execute, repair

`TextToSQL.run()` is a small, explicit loop:

```mermaid
stateDiagram-v2
    [*] --> Prompt
    Prompt --> Generate
    Generate --> Missing: reply starts MISSING
    Generate --> Execute: SQL extracted
    Execute --> Done: rows
    Execute --> Refused: GuardError
    Execute --> Repair: SQL error and tries left
    Repair --> Generate: prompt + failed SQL + error
    Execute --> GiveUp: SQL error, no tries left
    Missing --> [*]
    Done --> [*]
    Refused --> [*]
    GiveUp --> [*]
```

Design choices worth copying:
- **Error feedback, not blind retries.** The repair prompt carries the failed SQL and the exact error (`OperationalError: no such column: amount`). Models fix most column-name and type errors in one round.
- **Never repair a refusal.** If the guard refused the query, retrying invites the model to find a workaround. Stop and show the user why.
- **Let the model say it can't.** The prompt says to reply `MISSING: <what>` when the schema can't answer. A clarification beats an invented `profit` column.
- **Cap the loop** (`max_repairs=2`) and record every `Attempt`, so traces show how often repair was needed. That number is a quality metric too.

---

## 7. Evaluation: execution accuracy

**Exact match** (is the predicted SQL text the gold SQL text?) undercounts badly: `JOIN ... USING (product_id)` and `JOIN ... ON s.product_id = p.product_id` are equally right. **Execution accuracy (EX)** runs both queries and compares results, which is the main metric on BIRD and Spider.

`results_match()` implements the comparison rules most harnesses use:

| Rule | Why |
|---|---|
| Rows compared as a **multiset** unless the gold SQL has `ORDER BY` | row order is arbitrary without `ORDER BY`; duplicates still count |
| Floats rounded (`ndigits=6`) | `AVG(x)` vs `SUM(x)/COUNT(x)` |
| Column order ignored (per-row sorted values) | `SELECT country, revenue` vs `SELECT revenue, country` |

`execution_accuracy(predict, examples, conn_for)` runs the gold and predicted SQL through the same guard, and reports EX, exact match, a breakdown by difficulty and every failure with a reason (`error`, `wrong result`, `abstained`). In the test, two rewrites that return the same rows score **EX 4/6 but exact match 2/6**.

### 7.1 Public datasets
| Dataset | What it tests | Format `load_examples` reads |
|---|---|---|
| **Spider 1.0** (Yale, CC BY-SA 4.0) | cross-domain SQL; 7,000 train / 1,034 dev pairs | `{"db_id", "question", "query"}` |
| **BIRD / BIRD mini-dev** (CC BY-SA 4.0) | dirty values, external knowledge (`evidence`), efficiency; mini-dev has 500 pairs over 11 databases in SQLite, MySQL and PostgreSQL | `{"db_id", "question", "evidence", "SQL"}` + `difficulty`, `question_id` where present |
| **Spider 2.0** | enterprise workflows on BigQuery / Snowflake / SQLite, plus a dbt agent setting | its own harness (answers are compared as CSVs) |

Both Spider 1.0 and BIRD ship one `.sqlite` file per `db_id`, so `conn_for` is a lookup. The example script runs any of them against a real model (not in CI):

```bash
USE_REAL_LLM=1 python examples/05_text_to_sql_eval.py \
    --dataset mini_dev_sqlite.json --db-root dev_databases --limit 50
```

Two cautions from the dataset maintainers. Spider 2.0 asks people not to fine-tune on its gold SQL, because that undermines the benchmark. BIRD's annotations have been corrected several times (a cleaned dev split in November 2025 and a mini-dev update in October 2026), so record which version you scored.

### 7.2 Your own golden set matters more
Public benchmarks tell you how a model does on *their* schemas. What you ship against is **your** warehouse. Build 50–200 questions from real user logs, with gold SQL written by the data team and a `difficulty` tag, store them as BIRD-format JSON next to the code, and run `execution_accuracy` in CI on every prompt or metadata change, the same way you'd gate a dbt model on tests.

```mermaid
flowchart LR
    LOGS["real user questions"] --> GOLD["gold SQL by the data team<br/>(BIRD-format JSON in git)"]
    GOLD --> CI["CI: execution_accuracy<br/>+ schema_recall"]
    CHANGE["prompt / metadata /<br/>model change"] --> CI
    CI -->|EX dropped| BLOCK["block merge"]
    CI -->|EX ok| SHIP["ship"]
```

---

## 8. Worked example

The demo warehouse: `fact_sales` (8 order lines, two of them returned), `dim_customer`, `dim_product`, plus 200 decoy tables. Running `python examples/05_text_to_sql_eval.py`:

```text
203 tables in the warehouse; schema recall@3 on the dev set = 100%

Q: What is the revenue by country, highest first?
Tables in prompt: ['dim_customer', 'fact_sales', 'dim_product']
SQL: SELECT dim_customer.country AS country, SUM(CASE WHEN fact_sales.is_returned = 0 ...
Rows: [('Germany', 4000.0), ('Spain', 1500.0), ('France', 700.0)]

EX 83.3% (5/6) · exact-match 50.0%
  challenging: 1/1
  moderate: 2/3
  simple: 2/2
  ✗ [4] What was the revenue in November 2026? -> wrong result: [(4200.0,)] vs gold [(3200.0,)]
```

Read it like a data-quality report:
- **Recall is 100%**, so retrieval did its job among 203 tables.
- **Exact match is 50%, EX is 83%**: three answers were right but phrased differently. Exact match would have sent you chasing non-problems.
- **The one failure is a metric-definition bug.** The model summed returned lines too (4,200 vs 3,200). The fix isn't a better prompt; it is sending "revenue by month" down the compiled route (`DEMO_SEMANTIC.compile("revenue", by=["month"])`).

A repair trace from the tests:

| Attempt | SQL | Outcome |
|---|---|---|
| 1 | `SELECT country, SUM(amount) FROM fact_sales GROUP BY country` | `OperationalError: no such column: amount` |
| 2 | `... SUM(s.net_amount) FROM fact_sales s JOIN dim_customer c ... WHERE s.is_returned = 0 ...` | rows ✅ |

---

## 9. Data-engineer angle

```mermaid
flowchart LR
    subgraph Ours["This deep dive"]
      SLx["SemanticLayer"]
      RTx["SchemaRetriever + table cards"]
      EXx["TextToSQL + guard"]
      EVx["execution_accuracy"]
    end
    subgraph DBX["Databricks"]
      MV["UC metric views<br/>MEASURE()"]
      GK["Genie knowledge store<br/>+ UC comments"]
      GS["Genie space / agent"]
      GB["Genie benchmarks"]
    end
    subgraph FAB["Microsoft Fabric"]
      SM["Power BI semantic model<br/>(DAX)"]
      DI["data agent instructions<br/>+ example queries"]
      DA["Fabric data agent"]
      FE["your eval set + Foundry"]
    end
    SLx --- MV
    SLx --- SM
    RTx --- GK
    RTx --- DI
    EXx --- GS
    EXx --- DA
    EVx --- GB
    EVx --- FE
```

**Databricks**
- **Unity Catalog metric views** are the managed version of `SemanticLayer`. You declare a `source`, `joins`, `fields` (the older keyword `dimensions` is still accepted) and `measures` in YAML (spec `version: 1.1`), and query measures with `MEASURE()`, e.g. `` SELECT o_orderstatus, MEASURE(`SUM(o_totalprice)`) FROM orders_metrics GROUP BY o_orderstatus ``. Fields and measures can carry `synonyms` (up to 10), which plays the same role as our `Metric.synonyms`. Since **8 Dec 2026**, publishing metric views to Power BI is GA, so one definition can serve Databricks SQL, Genie and Power BI.
- **Genie spaces** add knowledge on top of the tables: example SQL queries (optionally parameterized; answers that use them exactly are labelled *Trusted*), Unity Catalog SQL functions (also *Trusted*), plain-text instructions, and a **knowledge store** of table descriptions, join relationships and SQL expressions (measures, filters, dimensions). Limits: 100 instructions and 200 knowledge-store snippets per space. Docs advice that matches §3: put question-specific logic in example queries or functions, not global instructions, and remove contradictions.
- **Genie benchmarks** are execution evals with an LLM judge: up to 500 questions, each with an optional SQL answer and an evaluation note. The judge ignores alias, column/row order, type and small rounding differences by default, which are close to the rules in `results_match`. Run them on every space change, like CI.
- **Permissions:** Genie runs queries with the user's own permissions, so row filters and column masks apply. For a custom agent, use a service principal with `SELECT` on gold only.

**Microsoft Fabric**
- A **Fabric data agent** (GA) generates read-only **SQL** for lakehouses and warehouses, **DAX** for Power BI semantic models and **KQL** for KQL databases, across up to five sources. You steer it with **agent instructions** (term definitions, routing: "financial metrics → semantic model") and **example queries** (up to 100 per source; a close match runs the authored query, much like the compiled route). The semantic-model route plays the role of our `SemanticLayer`: measures defined in DAX once, queried by the agent.
- Watch the documented limits: English only, you can't choose the LLM, and the concept page caps answers at 25 rows × 25 columns (a preview on the What's-new page raises the row limit to 1,000). Data agents can be called from Microsoft 365 Copilot, Copilot Studio and Microsoft Foundry.
- Fabric has no built-in benchmark runner like Genie's. Keep a BIRD-format golden set, call the agent from a notebook, compare its result to your gold SQL run on the SQL endpoint, and log EX per run to a Delta table.

**Lakehouse pattern (both):** land every question, generated SQL, attempt count, row count and EX/judge result in a Delta table (`text_to_sql_runs`). Then "which tables cause most repairs?" and "which metrics should we compile next?" are ordinary SQL questions.

---

## 10. Developer angle
- **Structured output instead of fences.** Ask for `{"sql": ..., "tables": [...], "assumptions": [...]}` with native structured outputs ([Lesson 02 §4](../02-working-with-llms.md#4-structured-output-json--critical-for-engineers), [`structured.py`](../../src/ailearn/structured.py)); showing assumptions to the user catches ambiguity.
- **Use a real SQL parser for dialects.** For Spark SQL / T-SQL, parse with a library such as sqlglot to check dialect, extract tables and enforce `LIMIT`, instead of regexes. Keep the engine-level guard anyway.
- **Cache by normalized question + schema version**, and invalidate when metadata changes (the Semantic caching item in the [backlog](../../BACKLOG.md)).
- **Expose it as a tool.** Wrap `TextToSQL.run` as an MCP tool ([Deep Dive 6](06-mcp-hands-on.md)) or as the `sql_agent` worker in [Deep Dive 8](08-multi-agent-supervisor.md), and return the SQL with the rows.
- **Trace it.** Log retrieved tables, attempts and errors as span attributes ([Deep Dive 5](05-evaluation-and-observability.md)).

---

## ✅ Check your understanding
<details><summary>1. Why is execution accuracy a better metric than exact match?</summary>Many different SQL strings return the same correct result (different join syntax, aliases, column order). Exact match marks those wrong. EX runs both queries and compares results, so it measures what the user sees. In the demo, EX was 83% while exact match was 50%.</details>
<details><summary>2. What two jobs can a semantic layer do in a text-to-SQL system?</summary>It can give the model governed definitions in the prompt (so "revenue" excludes returns), and it can compile SQL deterministically for questions that are "metric by known dimensions", skipping LLM generation entirely for those.</details>
<details><summary>3. Why add foreign-key expansion after BM25 retrieval?</summary>Questions name business concepts ("by country"), and the fact table that matches the metric often doesn't contain the dimension. Adding each retrieved table's FK parents brings in the dimension tables needed for the joins, without retrieving them by keyword.</details>
<details><summary>4. Give a query that passes a "starts with SELECT/WITH" check but must still be refused. What stops it?</summary><code>WITH x AS (SELECT 1) DELETE FROM fact_sales</code>. The engine-level authorizer (in a warehouse, the identity's SELECT-only grants) refuses the DELETE action itself, regardless of how the statement starts.</details>
<details><summary>5. Why does the pipeline stop instead of repairing when the guard refuses a query?</summary>A refusal isn't a bug to fix. Feeding it back asks the model to find another way to do something forbidden. Stopping and showing the reason keeps a human in charge.</details>
<details><summary>6. EX dropped from 82% to 70% after a metadata change, but schema recall stayed at 98%. Where do you look?</summary>At generation, not retrieval: the right tables still reach the prompt. Check changed descriptions or synonyms that now mislead the model, prompt changes, and the failures list for a shared pattern (e.g. a metric definition).</details>
<details><summary>7. When comparing results, why treat rows as a multiset unless the gold query has ORDER BY?</summary>Without ORDER BY, SQL guarantees no row order, so order differences aren't errors. A multiset (not a set) still counts duplicates, so returning a row twice is caught. With ORDER BY in the gold query, order is part of the answer and is compared.</details>
<details><summary>8. In Genie or a Fabric data agent, what plays the role of the compiled route?</summary>Trusted assets in Genie (parameterized example queries and Unity Catalog SQL functions, labelled Trusted) and example queries in a Fabric data agent (a close match runs the authored query). Metric views and semantic-model measures provide the governed definitions.</details>

## 🏋️ Exercises
1. **Add a metric:** define `average_order_value = revenue / orders` in `DEMO_SEMANTIC` (hint: it can't be a plain `SUM`; write the expression), compile it by `segment`, and add a test with the expected numbers.
2. **Hybrid schema retrieval:** combine `SchemaRetriever` with `HashingEmbedder` + RRF from [`hybrid.py`](../../src/ailearn/hybrid.py). Write paraphrased questions ("turnover per nation") and show recall improves.
3. **Score a public dataset:** download BIRD mini-dev (SQLite), run the example script with a real model on 50 questions, then again with `evidence` blanked out. How much does the external knowledge field matter?
4. **Self-consistency:** generate 3 candidate SQLs, execute all, and return the result most candidates agree on. Measure EX and cost against the single-shot pipeline.
5. **Databricks / Fabric:** turn `DEMO_SEMANTIC` into a UC metric view YAML (or Power BI measures) for a gold table at work, add 20 benchmark questions to a Genie space or a notebook harness for a Fabric data agent, and log EX per run to a Delta table.

## 📚 Go deeper
- 📊 [BIRD benchmark](https://bird-bench.github.io) · [BIRD mini-dev (GitHub)](https://github.com/bird-bench/mini_dev) · [BIRD paper (arXiv 2305.03111)](https://arxiv.org/abs/2305.03111)
- 📊 [Spider 2.0](https://spider2-sql.github.io/) · [Spider 2.0 paper (arXiv 2411.07763)](https://arxiv.org/abs/2411.07763) · [Spider 1.0 on Hugging Face](https://huggingface.co/datasets/xlangai/spider)
- 🧱 [Unity Catalog metric views](https://docs.databricks.com/aws/en/metric-views) · [Metric view YAML reference (Azure Databricks)](https://learn.microsoft.com/en-us/azure/databricks/uc-semantics/metric-views/yaml-reference)
- 🧱 [Genie: add SQL examples and instructions](https://learn.microsoft.com/en-ca/azure/Databricks/genie/add-instructions) · [Genie trusted assets](https://learn.microsoft.com/da-dk/azure/databricks/genie/trusted-assets) · [Genie benchmarks](https://docs.databricks.com/aws/en/genie/benchmarks) · [Genie best practices](https://learn.microsoft.com/azure/databricks/genie/best-practices)
- ☁️ [Fabric data agent concepts](https://learn.microsoft.com/fabric/data-science/concept-data-agent) · [Data agent example queries](https://learn.microsoft.com/en-us/fabric/data-science/data-agent-example-queries) · [Add data sources](https://learn.microsoft.com/en-us/fabric/data-science/data-agent-add-datasources)
- 🐍 [SQLite authorizer callback](https://sqlite.org/c3ref/set_authorizer.html) (what `set_authorizer` wraps)
