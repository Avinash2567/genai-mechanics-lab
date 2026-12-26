### 1.1 Token Budget & Truncation (Offline)

| Format | Mode | Chars | Words | Tokens | Chars/Token |
| --- | --- | --- | --- | --- | --- |
| English | offline | 126 | 19 | 21 | 6.0 |
| JSON | offline | 85 | 1 | 41 | 2.07 |
| Java | offline | 92 | 17 | 28 | 3.29 |

Cutoff checks:

| Case | OK | Status | Error |
| --- | --- | --- | --- |
| mid-JSON cutoff | False | incomplete | Expecting ',' delimiter: line 1 column 59 (char 58) |
| status==incomplete | False | incomplete | status==incomplete |

### 1.2 Lost in the Middle (Offline Mock)

| Needle Position | Trials | Accuracy |
| --- | --- | --- |
| 0% | 2 | 100.0% |
| 25% | 2 | 100.0% |
| 50% | 2 | 50.0% |
| 75% | 2 | 100.0% |
| 100% | 2 | 100.0% |

### 1.3 Temperature & Top-p Matrix (Local Softmax Simulator)

Local softmax + top-p JSON validity matrix (`temp`/`top_p` are ignored on Gemini 3.5+):

| Temp | Top-p | Valid | Trials | Valid Rate |
| --- | --- | --- | --- | --- |
| 0.2 | 0.9 | 40 | 40 | 100.0% |
| 0.7 | 0.9 | 40 | 40 | 100.0% |
| 1.2 | 0.95 | 39 | 40 | 97.5% |
| 1.5 | 1.0 | 29 | 40 | 72.5% |

### 1.3 Citation Guard (Offline Mock)

| Mode | Case | Outcome | Response Preview |
| --- | --- | --- | --- |
| naive | answerable | ungrounded_answer | Service A supports 100 requests per minute. |
| naive | unanswerable | hallucinated_citation | Service B offers a 99.9% SLA with 10% credit [doc:D99]. |
| strict | answerable | grounded_answer | Service A supports up to 100 requests per minute [doc:D1]. |
| strict | unanswerable | correct_refusal | Insufficient information in the provided documents to answer |

---

## Part 2 — Prompt Engineering

Uses `client.interactions.create(..., store=False)` with `system_instruction` and `thinking_level="minimal"`.

### Offline (0 API calls)

```bash
python part02_prompt_engineering/01_roles_and_instructions/run.py
python part02_prompt_engineering/02_few_shot_eval/run.py
python part02_prompt_engineering/03_delimiters_and_edge_cases/run.py
```

### Live (Free-tier guarded)

```bash
python part02_prompt_engineering/01_roles_and_instructions/run.py --live   # max 2 calls
python part02_prompt_engineering/02_few_shot_eval/run.py --live             # max 9 calls
python part02_prompt_engineering/03_delimiters_and_edge_cases/run.py --live  # max 8 calls
```

### Part 2 Output Tables

#### Lab 2.1 — Roles & Instructions Rubric Compliance
_Paste Markdown output from `01_roles_and_instructions/run.py` here._

#### Lab 2.2 — Few-Shot Eval & Prompt-Token Delta
_Paste Markdown output from `02_few_shot_eval/run.py` here._

#### Lab 2.3 — Delimiters & Edge-Case Resilience
_Paste Markdown output from `03_delimiters_and_edge_cases/run.py` here._

---

## Part 3 — Calling LLM APIs

Uses `client.interactions.create(...)` with `.steps` (no legacy `.outputs` or `generate_content()`) and `thinking_level="minimal"`.
Dec 2026 `gemini-3.5-flash-lite` pricing used in Lab 3.3: `$0.30 / 1M` input tokens, `$0.03 / 1M` cached input tokens, `$2.50 / 1M` output tokens (thinking tokens billed at the output rate).

### Offline (0 API calls)

```bash
python part03_calling_llm_apis/01_api_anatomy/run.py
python part03_calling_llm_apis/02_streaming_vs_sync/run.py
python part03_calling_llm_apis/03_resilience_and_costs/run.py
```

### Live (Free-tier guarded)

```bash
python part03_calling_llm_apis/01_api_anatomy/run.py --live          # max 3 calls
python part03_calling_llm_apis/02_streaming_vs_sync/run.py --live    # max 2 calls
python part03_calling_llm_apis/03_resilience_and_costs/run.py --live # max 1 call
```

### Part 3 Output Tables

#### Lab 3.1 — Interactions API Anatomy & Chaining
_Paste Markdown output from `01_api_anatomy/run.py` here._

#### Lab 3.2 — Streaming TTFT vs Blocking Latency
_Paste Markdown output from `02_streaming_vs_sync/run.py` here._

#### Lab 3.3 — Retry Backoff & Cost Breakdown
_Paste Markdown output from `03_resilience_and_costs/run.py` here._

---

## Part 4 — Structured JSON Outputs

Uses `client.interactions.create(..., store=False)` with `thinking_level="minimal"`, `.steps`, and Pydantic v2 validation.

### Offline (0 API calls)

```bash
python part04_structured_json/01_json_mode_vs_schema/run.py
python part04_structured_json/02_schemas_and_enums/run.py
python part04_structured_json/03_app_side_validation/run.py
```

### Live (Free-tier guarded)

```bash
python part04_structured_json/01_json_mode_vs_schema/run.py --live  # max 9 calls
python part04_structured_json/02_schemas_and_enums/run.py --live    # max 2 calls
python part04_structured_json/03_app_side_validation/run.py --live  # max 3 calls
```

### Part 4 Output Tables

#### Lab 4.1 — JSON Mode vs Strict Schema Conformance
_Paste Markdown output from `01_json_mode_vs_schema/run.py` here._

#### Lab 4.2 — Schema Complexity & Constraint Sanitization
_Paste Markdown output from `02_schemas_and_enums/run.py` here._

#### Lab 4.3 — App-Side Validation & Repair Loop
_Paste Markdown output from `03_app_side_validation/run.py` here._

---

## Part 5 — RAG: Connecting LLMs to Your Own Data

Pure Python stdlib vector search + chunking + grounded citation verification.
`--live` embeddings use `GEMINI_EMBED_MODEL` (default `gemini-embedding-001`) via `client.models.embed_content(...)` and `client.interactions.create(..., store=False)` with `thinking_level="minimal"`.

> **Warning:** Never mix vectors from incompatible embedding models or dimensions (e.g. `gemini-embedding-001` vs `gemini-embedding-2`) in the same index—`EmbeddingIndex` rejects model and dimension mismatches.

### Offline (0 API calls)

```bash
python part05_rag/01_embeddings_search/run.py
python part05_rag/02_chunking_and_vectordb/run.py
python part05_rag/03_rag_with_citations/run.py
```

### Live (Free-tier guarded)

```bash
python part05_rag/01_embeddings_search/run.py --live      # max 9 calls
python part05_rag/02_chunking_and_vectordb/run.py --live  # max 15 calls
python part05_rag/03_rag_with_citations/run.py --live     # max 12 calls
```

### Part 5 Output Tables

#### Lab 5.1 — Embeddings & Cosine Similarity Search
_Paste Markdown output from `01_embeddings_search/run.py` here._

#### Lab 5.2 — Chunking Strategies & Recall@k
_Paste Markdown output from `02_chunking_and_vectordb/run.py` here._

#### Lab 5.3 — Grounded RAG with Citation Verification
_Paste Markdown output from `03_rag_with_citations/run.py` here._

---

## Part 6 — Stage 1 Milestone App: Grounded Q&A CLI + Eval Harness

Combines Parts 1–5 into a single end-to-end pipeline:

`load_docs` → `chunk_token_aware` (Part 5) → `EmbeddingIndex` (Part 5) → `bookend_reorder` & token-budget packing (Part 1/5) → `wrap_delimited` + `escape_delimiters` (Part 2) → `retry_with_backoff` + `client.interactions.create(..., store=False)` with `thinking_level="minimal"` (Part 3/4) → `validate_and_repair` against `GroundedAnswer` (Part 4/5) → `verify_citations` + `estimate_cost_usd` (Part 1/3/5).

### CLI Usage (Offline by default, 0 API calls)

```bash
python part06_milestone_app/app.py --query "What is the free-tier API rate limit?" --format text
python part06_milestone_app/app.py --query "What is the database backup retention?" --format json
python part06_milestone_app/eval_run.py
```

### Live (Free-tier guarded)

```bash
python part06_milestone_app/app.py --query "What is the free-tier API rate limit?" --live  # max 8 calls
python part06_milestone_app/eval_run.py --live                                               # max 8 calls
```

### Part 6 Output Table

#### Lab 6 — Milestone Eval Scorecard
_Paste Markdown output from `part06_milestone_app/eval_run.py` here._
