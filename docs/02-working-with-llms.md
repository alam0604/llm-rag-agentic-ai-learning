# 02 · Working with LLMs — APIs, Prompting, Structured Output

> **Level:** Basic → Medium · **Time:** ~1 week · **Code:** [`src/ailearn/llm.py`](../src/ailearn/llm.py), [`examples/04_tool_calling_native.py`](../examples/04_tool_calling_native.py)

> 🆕 **Updated 2026-12-27:** model IDs refreshed (`claude-sonnet-4-5` was retired on 30 Nov 2026; `gpt-4o-mini` shuts down on 14 Jan 2027). The OpenAI examples now use the Responses API (`responses.create` / `responses.parse`), and §4 shows Claude's native structured outputs (`messages.parse`, GA). Claude 5.6 models always think, which changes how you read the response (see §2).

## Learning goals
- Call hosted and local models through an API.
- Choose a model (closed vs open weights, size, cost, latency).
- Write prompts that are reliable, testable and safe.
- Get **structured JSON** out of a model.
- Estimate cost and latency.

---

## 1. The model landscape (how to think about it)

Model names change every few months — learn the **categories**, then check the current leaderboard.

| Category | Examples (families) | Pros | Cons |
|---|---|---|---|
| **Closed / hosted frontier** | OpenAI GPT, Anthropic Claude, Google Gemini | best quality, zero infra | cost per token, data leaves your network (unless enterprise/VNet) |
| **Cloud-hosted via your tenant** | Azure OpenAI / Azure AI Foundry, AWS Bedrock, Databricks Model Serving, Vertex AI | enterprise security, private networking, billing on your cloud | region/model availability varies |
| **Open-weights** | Llama, Mistral, Qwen, Gemma, DeepSeek, Phi | run anywhere, fine-tune, no per-token fee | you own GPUs, serving and safety |
| **Small / local** | 1–14B models via Ollama, LM Studio, llama.cpp | free, offline, private | weaker reasoning |

👉 Compare current models on [LMArena](https://lmarena.ai/) and [Artificial Analysis](https://artificialanalysis.ai/) (quality vs price vs speed).

**Practical selection checklist:** quality on *your* eval set → context length → latency → cost → data residency / compliance → tool-calling & JSON support.

---

## 2. Anatomy of an API call

```mermaid
flowchart LR
    subgraph Request
      S["system: role, rules, format"]
      H["messages: user / assistant turns"]
      T["tools: JSON schemas (optional)"]
      P["params: model, temperature, max_tokens, response_format"]
    end
    Request --> API[(LLM API)]
    API --> R["Response:<br/>content / tool_calls<br/>usage: input_tokens, output_tokens<br/>stop_reason"]
```

**OpenAI (Responses API):**
```python
from openai import OpenAI
client = OpenAI()
r = client.responses.create(
    model="gpt-6-luna",  # check the models page; names change every few months
    instructions="You are a senior data engineer. Answer in <=3 bullet points.",
    input="When should I use a Delta MERGE instead of overwrite?")
print(r.output_text, r.usage)
```

**OpenAI-compatible Chat Completions (Azure OpenAI, Ollama, vLLM, Groq, Together…):** the older `chat.completions` shape is still the common denominator for local servers and other providers.
```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")  # local Ollama
r = client.chat.completions.create(
    model="llama3.1", temperature=0,
    messages=[
        {"role": "system", "content": "You are a senior data engineer. Answer in <=3 bullet points."},
        {"role": "user", "content": "When should I use a Delta MERGE instead of overwrite?"},
    ])
print(r.choices[0].message.content, r.usage)
```
> ⚠️ Some hosted reasoning models reject or ignore sampling parameters such as `temperature`. Send them only when the model's docs say they're supported.

**Anthropic (Claude):**
```python
import anthropic
client = anthropic.Anthropic()
r = client.messages.create(
    model="claude-sonnet-5-6", max_tokens=4000,
    system="You are a senior data engineer. Answer in <=3 bullet points.",
    messages=[{"role": "user", "content": "When should I use a Delta MERGE instead of overwrite?"}])
print("".join(b.text for b in r.content if b.type == "text"), r.usage)
```
> ⚠️ On Claude Opus 5.6 / Sonnet 5.6, thinking is always on (a request that turns it off returns an error). The response can start with a thinking block, so read the `text` blocks instead of `r.content[0]`, and leave room in `max_tokens`, which covers thinking too.

**Run locally for free with [Ollama](https://ollama.com/):**
```bash
ollama pull llama3.1      # or qwen2.5, mistral, phi3...
ollama run llama3.1 "Explain Z-ordering in one paragraph"
```

> 💡 The `ailearn.llm` module wraps all of these behind `complete(prompt) -> str`, and provides a `MockLLM` so your **unit tests never call a paid API**.

---

## 3. Prompt engineering — the techniques that matter

### 3.1 Principles
1. **Be explicit** — say the task, audience, format, length, and what to do when unsure.
2. **Give context** — the model only knows what's in the prompt (and its training data).
3. **Separate instructions from data** using delimiters / XML tags: `<context>…</context>`.
4. **Show examples** (few-shot) for format-sensitive tasks.
5. **Ask for reasoning** before the answer on hard problems (or use a reasoning model).
6. **Specify the output format** (JSON schema) and validate it in code.
7. **Iterate against a test set**, not vibes.

### 3.2 Technique catalogue

| Technique | Template | When |
|---|---|---|
| **Zero-shot** | "Classify this log line as INFO/WARN/ERROR: …" | simple tasks |
| **Few-shot** | 2–5 input→output examples, then the new input | consistent formatting, edge cases |
| **Role / persona** | "You are a Spark performance expert…" | sets vocabulary and depth |
| **Chain-of-thought** | "Think step by step, then give the final answer after `ANSWER:`" | maths, multi-step logic |
| **Decomposition / prompt chaining** | step 1 extract → step 2 transform → step 3 validate | complex pipelines; each step testable |
| **Self-consistency** | sample N answers, take the majority | high-stakes reasoning |
| **ReAct** | Thought → Action → Observation loop | agents ([05](05-agentic-ai.md)) |
| **Structured output** | JSON schema / `response_format` | anything parsed by code |

### 3.3 Example — before & after

❌ **Weak:**
```
Write a SQL query for top customers.
```
✅ **Strong:**
```
You are an expert in Databricks SQL.
<schema>
gold.fact_orders(order_id BIGINT, customer_id BIGINT, order_ts TIMESTAMP, amount DECIMAL(18,2))
gold.dim_customer(customer_id BIGINT, name STRING, country STRING)
</schema>
Task: Return the top 10 customers by total amount in the last 90 days, with name and country.
Rules:
- Use only tables/columns in <schema>. If something is missing, reply exactly: MISSING: <what>
- Output only SQL in a ```sql block, no explanation.
```

### 3.4 Few-shot example (data-quality classification)
```text
Classify each data-quality issue. Labels: NULLS, DUPLICATES, SCHEMA_DRIFT, OUTLIER, FRESHNESS.

Issue: "customer_id is empty in 4% of rows" -> NULLS
Issue: "new column 'promo_code' appeared in source" -> SCHEMA_DRIFT
Issue: "table last updated 3 days ago, SLA is 24h" -> FRESHNESS

Issue: "order_amount has values of 9,999,999 in 12 rows" ->
```

---

## 4. Structured output (JSON) — critical for engineers

Never regex-parse free text if you can avoid it. Options, from strongest to weakest:
1. **Native structured outputs** with a JSON schema: OpenAI `text_format` / `response_format`, Anthropic `output_config.format` (GA; the beta `output_format` request field is deprecated), Gemini `response_format` with a schema.
2. **Tool calling** where the "tool" is just your schema (Anthropic: `strict: true` tools).
3. **Prompted JSON** + validation + retry.

```python
from pydantic import BaseModel, Field
from openai import OpenAI

class DQIssue(BaseModel):
    column: str
    issue_type: str = Field(description="NULLS|DUPLICATES|SCHEMA_DRIFT|OUTLIER|FRESHNESS")
    severity: int = Field(ge=1, le=5)
    suggested_fix: str

client = OpenAI()
r = client.responses.parse(
    model="gpt-6-luna",
    input="orders.amount has negative values in 0.3% of rows",
    text_format=DQIssue)
issue: DQIssue = r.output_parsed   # validated Python object
```

The same with Claude: the SDK turns the Pydantic model into `output_config.format` and validates the reply.
```python
import anthropic
r = anthropic.Anthropic().messages.parse(
    model="claude-sonnet-5-6", max_tokens=4000,
    messages=[{"role": "user", "content": "orders.amount has negative values in 0.3% of rows"}],
    output_format=DQIssue)
issue: DQIssue = r.parsed_output
```
Check the stop reason before trusting the parse: a refusal or hitting `max_tokens` can still cut a response short.

Library options: [Pydantic](https://docs.pydantic.dev/), [Instructor](https://python.useinstructor.com/), [Outlines](https://github.com/dottxt-ai/outlines) (constrained decoding for local models).

---

## 5. Cost & latency maths

```
cost = input_tokens × price_in + output_tokens × price_out
```
Example: a RAG call with 2,500 input tokens and 300 output tokens at an illustrative small-model price of $0.15 / $0.60 per 1M tokens (look up today's prices; frontier models cost tens of times more)
= 2,500×0.15/1e6 + 300×0.60/1e6 = **$0.000555** per question → ~$555 per 1M questions.

Latency ≈ *time-to-first-token* + output_tokens / tokens-per-second. **Output tokens dominate latency** — ask for concise answers.

**Cost levers:** smaller model for easy steps (routing) · prompt caching for repeated system prompts/context · semantic caching of answers · fewer/shorter retrieved chunks · batch APIs for offline jobs (often ~50% cheaper).

---

## 6. Safety basics you must know from day 1
- **Prompt injection:** untrusted text (a web page, a PDF, a user ticket) can contain "ignore previous instructions…". Treat retrieved text as *data*, isolate it in tags, and never give the model tools more powerful than the user is allowed.
- **Secrets:** never put API keys or PII in prompts or logs. Use a secrets manager (Azure Key Vault, Databricks secrets).
- **Validate outputs** before executing them (SQL, code, shell). See the read-only SQL tool in [`agent.py`](../src/ailearn/agent.py).

More in [06 · Advanced → Security](06-advanced-topics.md#6-security--owasp-top-10-for-llm-apps).

---

## ✅ Check your understanding
<details><summary>1. Why separate instructions and data with tags?</summary>
It reduces ambiguity about what is instruction vs content, makes prompts easier to template, and partially mitigates prompt injection (the model is told that tag contents are data).</details>
<details><summary>2. You need 50,000 table descriptions generated overnight. Which API features reduce cost?</summary>
Batch API (asynchronous, discounted), a smaller model, prompt caching for the shared instructions, and short outputs.</details>
<details><summary>3. Your JSON parse fails 2% of the time. What do you do?</summary>
Switch to native structured outputs / schema-constrained decoding; otherwise validate with Pydantic and retry with the validation error in the prompt; lower temperature.</details>
<details><summary>4. When is a small local model the right choice?</summary>
Simple classification/extraction, strict data-privacy requirements, offline environments, very high volume where cost dominates — after verifying quality on an eval set.</details>

## 🏋️ Exercises
1. Install Ollama, run a 3–8B model, and call it through `OpenAICompatibleLLM(base_url="http://localhost:11434/v1", api_key="ollama", model="llama3.1")`.
2. Write a prompt that converts an English request into Spark SQL for one of your real schemas. Create 10 test questions and measure how many queries run successfully.
3. Build a Pydantic schema that extracts `{table, owner, sla_hours, pii_columns}` from free-text dataset documentation.

## 📚 Go deeper
- 📖 [Prompt Engineering Guide (promptingguide.ai)](https://www.promptingguide.ai/)
- 📖 [Anthropic prompt engineering docs](https://docs.claude.com/en/docs/build-with-claude/prompt-engineering/overview) · [Anthropic interactive courses (GitHub)](https://github.com/anthropics/courses)
- 📖 [OpenAI Cookbook](https://cookbook.openai.com/)
- 📖 Structured outputs: [OpenAI guide](https://developers.openai.com/api/docs/guides/structured-outputs) · [Claude guide](https://platform.claude.com/docs/en/build-with-claude/structured-outputs) · [Gemini guide](https://ai.google.dev/gemini-api/docs/interactions/structured-output)
- 🗓️ Model retirements: [OpenAI deprecations](https://developers.openai.com/api/docs/deprecations) · [Claude model deprecations](https://platform.claude.com/docs/en/about-claude/model-deprecations)
- 🎓 [DeepLearning.AI — ChatGPT Prompt Engineering for Developers & other short courses](https://www.deeplearning.ai/short-courses/)
- 🎓 [Microsoft — Generative AI for Beginners (21 lessons)](https://github.com/microsoft/generative-ai-for-beginners)
