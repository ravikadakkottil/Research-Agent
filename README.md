# Research Agent

Ask a question about any research topic and get a **balanced reading list**
(foundational, influential and recent papers) plus a **grounded summary**
that only cites papers from that list. Ask follow-up questions in a chat, and switch between
a fixed pipeline, a tool-calling agent and a multi-section deep-research report.

```
"diffusion models for image generation"
   → 12 papers: Denoising Diffusion Probabilistic Models (2020), Latent Diffusion (2022), …,
     the most-cited recent work
   → summary: foundational findings · recent developments · how the field evolved · gaps
```

Built with Python, LangGraph, FastAPI, Groq-hosted LLMs, the [OpenAlex](https://openalex.org)
scholarly database and Gemini embeddings. Retrieval quality is measured with an evaluation
suite (golden dataset + LLM judge).

---

## Features

- **Multi-perspective retrieval:** three parallel searches (relevance, recent, highly
  cited), so a reading list covers both landmark papers and current work.
- **Adaptive "recent" window:** respects time ranges in the question ("since 2020",
  "last 5 years"). Otherwise it adapts to how fast the field moves (LLM research: 1–2 years;
  clinical medicine: 4–6).
- **Citation expansion:** landmark papers that don't use the topic's keywords are found
  through the reference lists of the best results. *The spread of true and false news
  online* never says "misinformation", but the field's top papers all cite it.
- **Second source for biomedical topics:** Europe PMC (PubMed abstracts + full text) runs
  alongside OpenAlex and fills in abstracts OpenAlex lacks, so landmarks whose titles don't
  name the topic are still found. It is optional and fail-soft: a slow or failed response
  never blocks a question.
- **Semantic rerank:** candidates are scored by meaning against the question with
  `gemini-embedding-001`, so keyword collisions ("diffusion **models**" vs "diffusion of
  innovations") are filtered out.
- **Grounded synthesis:** the summary is validated JSON, and it may cite only papers that
  were actually retrieved.
- **Tool-calling agent mode:** the LLM chooses its own tools (search, paper lookup,
  citations, references) for open-ended questions. Every paper it cites is checked against
  what the tools actually returned. The answer comes with a verified Sources list, and
  unknown IDs are flagged. Citations whose title or year in the text doesn't match the
  cited paper are flagged too. Answers render as Markdown with math (KaTeX), sanitized
  before display.
- **Deep-research mode:** for broad questions ("How has CRISPR delivery evolved, and what are
  the open problems?"). The question is split into 2–3 sub-questions. Each is researched by
  the full retrieval pipeline, in parallel. The result is one report: a section per
  sub-question, each written only from that part's papers, plus an introduction, how the
  parts connect, and open problems. Every citation is checked against the papers that
  section was given. Takes 1–2 minutes and ~20–25k LLM tokens.
- **Tracing (optional):** with [Langfuse](https://langfuse.com) keys set, every question
  becomes a trace: each step's inputs and outputs, LLM prompts, replies and token counts,
  embedding calls, and every OpenAlex query (with cache hits). Eval runs attach their scores
  (recall, precision, …) to their traces and share a session, so weak runs can be filtered and
  opened step by step. API keys never appear in traces.
- **Chat web app:**
  - sign in with an email; conversations are kept in the sidebar, and old answers reopen
    instantly;
  - a mode picker next to the input;
  - follow-up questions use the conversation so far;
  - live progress streamed over Server-Sent Events;
  - voice: speak a question (Groq Whisper; the text lands in the input box so you can check it)
    and listen to answers with the browser's own voice. Citations, formulas and table markup
    are turned into readable sentences, and deep reports have a short spoken summary plus a
    play button per section.
- **HTTP API:** every mode is also available as a JSON or streaming endpoint, with
  interactive OpenAPI docs.
- **Resilient and efficient:** async I/O, bounded concurrency, retries with backoff that
  honour server rate-limit hints, and on-disk caches for API and LLM responses.
- **Evaluated:** recall and precision on a 13-topic golden set across AI, biology, medicine,
  materials science and social science.

## Results

Retrieval quality on the golden set (13 topics × 3 runs, judged by `gpt-oss-120b`):

| Version | Recall | Precision | Recent-paper precision |
|---|---|---|---|
| Baseline (single keyword query) | 0.42 | 0.49 | 0.19 |
| + title/abstract scope, citation-sorted recent bucket | 0.19 | 0.72 | 0.60 |
| + short core query and alternative phrasings | 0.53 | 0.65 | 0.41 |
| + semantic rerank | 0.58 | 0.79 | 0.62 |
| + citation expansion | 0.71 | 0.76 | 0.58 |
| + similarity-ordered citation picks | 0.78 | 0.80 | 0.58 |
| + Europe PMC for biomedical topics | 0.74 | 0.81 | 0.60 |
| LangGraph orchestration, same retrieval | 0.79 | 0.78 | 0.55 |
| **+ recent picks ranked by similarity (current)** | **0.74** | **0.83** | **0.72** |

Citation expansion and Europe PMC raised the share of must-include papers that are retrieved
at all from 0.65 to 0.93–1.00. Repeated evals of unchanged code differ by up to ±0.04
(planning is an uncached LLM call), so the Europe PMC and LangGraph rows reflect the same
retrieval quality.

Recent picks used to be the newest papers in the window. With a generic core query, those
were popular but general papers. Ranking them by similarity to the question raised
recent-paper precision from 0.55 to 0.72 and overall precision from 0.78 to 0.83. The latest
row is based on 28 of 39 runs, because the LLM provider's daily token limit cut off the
rest. Its recall change (−0.04 on the same runs) is within noise.

Deep research, measured on the union of its sections' papers (13 topics × 1 run): **recall
0.82, precision 0.82**, and 0.97 of the must-include papers are among its candidates.

## How it works

```
question
  → LLM: search plan (relevance query, short core query, alternative phrasings, time window)
  → recent window: user's range > field pace > default
  → OpenAlex, in parallel:
        relevant      full-text search, ranked by relevance
        recent        title+abstract, inside the window, ranked by citations
        highly cited  title+abstract, core query + alternatives, ranked by citations
        + Europe PMC  biomedical topics only, ranked by citations, mapped onto OpenAlex by DOI
  → dedupe (DOI / OpenAlex ID / title)
  → semantic scoring (Gemini embeddings, cosine similarity to the question)
  → citation expansion: papers cited by ≥ 3 of the top 15 candidates
  → similarity threshold (drops off-topic papers; stricter for citation-only papers)
  → balanced selection (quotas per perspective; recent and co-cited picks ranked by similarity)
  → LLM: grounded synthesis (validated JSON)
```

The steps run as a [LangGraph](https://langchain-ai.github.io/langgraph/) graph, one node
per step. Optional steps (semantic scoring, citation expansion, similarity filter) are
conditional edges that follow the configuration. `research-agent --graph` prints the graph
as a Mermaid diagram.

The agent is a LangGraph graph too: an `llm` node and a `tools` node loop until the model
answers without calling a tool, then a `ground` node checks every cited paper against what
the tools returned. A step limit ends the loop if the model never stops calling tools.
Every step re-sends the conversation, so a size budget keeps each request under the model's
limit. Older tool results are shortened to IDs and titles. If that still isn't enough, a
`finish` node asks for an answer from what was found so far. `research-agent --graph
agent` prints it.

Deep research is a third graph built on the pipeline:

```
plan → research ×N (parallel) → merge → write ×N → assemble → ground
```

`plan` splits the question into sub-questions. `research` runs the retrieval pipeline once
per sub-question; LangGraph's `Send` starts the tasks in parallel. `merge` keeps each paper
once and remembers which sections chose it. Each `write` task sees only its own section's
~12 papers, which keeps every request under the model's size limit. `assemble` writes the
frame from the finished section texts. `ground` checks each section's citations against
its own papers. If one sub-question or section fails, the rest of the report is still
returned. `research-agent --graph deep` prints the graph.

## Quick start

Requires Python 3.11+ and three free API keys:
[Groq](https://console.groq.com), [OpenAlex](https://openalex.org/settings/api) and
[Gemini](https://aistudio.google.com/apikey). Gemini is optional: without it the rerank
step is skipped. [Langfuse](https://cloud.langfuse.com) keys are optional too: without them
tracing is off.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
```

Create a file named `.env` in the project folder with your keys:

```ini
GROQ_API_KEY=...            # required
OPENALEX_API_KEY=...        # recommended: without it, requests share a small anonymous budget
GEMINI_API_KEY=...          # optional: semantic rerank (skipped without it)

# Optional: Langfuse tracing (tracing is off without these)
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_BASE_URL=https://cloud.langfuse.com
```

Any setting from [Configuration](#configuration) can be added to `.env` the same way.

### Web app

```bash
python main.py
```

| URL | |
|---|---|
| http://127.0.0.1:8000 | Chat UI: sign in with an email, conversations in the sidebar, mode picker next to the input, live progress |
| http://127.0.0.1:8000/docs | Interactive API docs |

In the chat:
- **Modes**: *Pipeline* (a reading list and a summary), *Agent* (it picks its own tools; good for
  "who cites X") and *Deep research* (a sectioned report; 1–2 minutes). You can switch modes between messages.
- **Follow-ups**, such as "only the ones after 2022" or "who cites the second paper?", use the
  conversation so far. The memory has a fixed size: a running summary of older turns, the last
  two answers in compact form, and every paper the conversation cited. Long chats stay within
  the model's request limit.
- **Old conversations** reopen instantly: each answer is stored with its full result.
- **Stop** (or leaving the chat) cancels a running answer. The question stays in the history.
- **🎤** records a question (up to 60 s), and **🔊 Listen** reads an answer aloud (speed picker in
  the header). In a conversation, its recent questions and paper titles are sent to Whisper as
  hints, so technical terms are recognized more reliably. The microphone needs a browser
  with MediaRecorder support; reading aloud uses `speechSynthesis` (all modern browsers).

### API

| Endpoint | Description |
|---|---|
| `POST /api/search` | Reading list + summary (JSON) |
| `POST /api/agent` | Tool-calling agent answer (Markdown) + verified `sources` + `unverified_ids` + `mislabeled` |
| `POST /api/deep` | Deep research: sectioned report + verified `sources` + `unverified_ids` + `mislabeled` (1–2 min) |
| `GET /api/search/stream?question=…` | Same as `/api/search`, streamed as SSE events (`step`, `result`, `failure`) |
| `GET /api/agent/stream?question=…` | Agent, streamed |
| `GET /api/deep/stream?question=…` | Deep research, streamed |
| `GET /health` | Health check |

**Chat API** (needs a login; conversations are stored per user):

| Endpoint | Description |
|---|---|
| `POST /auth/login` `{email}` | sign in with an email (sets a signed session cookie); `GET /auth/me`, `POST /auth/logout` |
| `GET` / `POST /api/conversations` | list your conversations (newest first) / start one |
| `GET` / `PATCH` / `DELETE /api/conversations/{id}` | a conversation with all its messages and results / rename / delete |
| `POST /api/transcribe` (multipart: `audio`, optional `conversation_id`) | speech-to-text with Groq Whisper → `{text}` |
| `GET /api/conversations/{id}/messages/{message_id}/speech` | an answer as speakable text: `summary` parts, and `sections` for deep reports |
| `GET /api/conversations/{id}/stream?mode=search\|agent\|deep&question=…` | run one turn and save it. Follow-ups use the conversation: the agent reads the earlier turns and may cite their papers; pipeline and deep first rewrite a follow-up into a standalone question |

> **Login is email only:** it identifies a user, it doesn't authenticate them. Anyone who
> can reach the server and types your email sees your history. Keep the server on
> `127.0.0.1` (the default), and don't expose it on a network.

```bash
curl -X POST http://127.0.0.1:8000/api/search \
  -H "Content-Type: application/json" \
  -d '{"question": "CRISPR delivery methods since 2020"}'
```

### CLI

```bash
research-agent "perovskite solar cell stability"
research-agent --agent "find 'Attention Is All You Need' and 3 papers citing it"
research-agent --no-cache "..."      # bypass caches
research-agent --clear-cache
research-agent --graph               # print the pipeline graph (Mermaid)
research-agent --graph agent         # print the agent graph (Mermaid)
research-agent --deep "how has CRISPR delivery evolved, and what are the open problems?"
research-agent --graph deep          # print the deep-research graph (Mermaid)
```

## Configuration

All settings live in `src/research_agent/config.py` and can be overridden in `.env`:

| Setting | Default | Purpose |
|---|---|---|
| `LLM_MODEL` | `openai/gpt-oss-20b` | planning + synthesis model (Groq) |
| `DEFAULT_RECENT_YEARS` | `3` | "recent" window when nothing else applies |
| `TARGET_FINAL_PAPERS` | `12` | reading-list size |
| `RERANK_ENABLED` | `true` | semantic rerank on/off |
| `RERANK_MIN_SIMILARITY` | `0.66` | similarity threshold (calibrated on the golden set) |
| `CITATION_EXPANSION_ENABLED` | `true` | citation expansion on/off |
| `EXPANSION_MIN_CITERS` | `3` | top papers that must cite a paper before it's added |
| `EXPANSION_MIN_SIMILARITY` | `0.68` | stricter similarity bar for papers found only through citations |
| `MAX_AGENT_STEPS` | `8` | agent: maximum LLM turns per question |
| `AGENT_MAX_INPUT_TOKENS` | `5000` | agent: size budget per LLM request; older tool results are shortened above it |
| `AGENT_MAX_OUTPUT_TOKENS` | `2048` | agent: output cap per step, the model's hidden reasoning included. A step that reasons past it without answering is retried once with low reasoning effort |
| `DEEP_MAX_SUB_QUESTIONS` | `3` | deep research: maximum sub-questions (each is one pipeline run) |
| `DEEP_PARALLEL_WRITERS` | `1` | deep research: section writers at once (raise on a paid LLM tier) |
| `DEEP_WRITER_MAX_INPUT_TOKENS` | `5000` | deep research: size budget per section writer; abstracts are shortened to fit |
| `CHAT_DB_PATH` | `<cache dir>/chat.sqlite` | users, conversations and messages (keep it outside synced folders) |
| `SESSION_SECRET` | generated once | signs the login cookie; if unset, a random key is kept in `<cache dir>/session.key` |
| `CHAT_CONTEXT_TURNS` | `2` | recent question/answer pairs a follow-up sees as compact digests |
| `CHAT_CONTEXT_ANSWER_CHARS` | `1000` | each recent answer's digest is shortened to this |
| `CHAT_SUMMARY_ENABLED` | `true` | older turns are folded into a running summary (one small LLM call when a turn leaves the window); `false` = they're forgotten |
| `CHAT_SUMMARY_WORDS` | `150` | length limit of that summary |
| `STT_MODEL` | `whisper-large-v3-turbo` | speech-to-text model (Groq; has its own audio-seconds limit, separate from LLM tokens) |
| `STT_LANGUAGE` | `en` | language of spoken questions |
| `STT_MAX_UPLOAD_MB` | `5` | largest accepted recording |
| `EUROPEPMC_ENABLED` | `true` | Europe PMC search for biomedical questions |
| `EUROPEPMC_TIMEOUT_SECONDS` | `20` | time limit for that step (then OpenAlex only) |
| `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` | none | Langfuse project keys; tracing is on when both are set |
| `LANGFUSE_BASE_URL` | `https://cloud.langfuse.com` | Langfuse region (US: `https://us.cloud.langfuse.com`) or a self-hosted URL |
| `TRACING_ENABLED` | `true` | turn tracing off without removing the keys |
| `CACHE_TTL_HOURS` | `24` | API / LLM response cache lifetime |
| `HTTP_MAX_CONCURRENCY` | `5` | parallel OpenAlex requests |

## Evaluation

```bash
python evals/run_eval.py --label my-change          # 13 topics × 3 runs
python evals/run_eval.py --topics rag,crispr --runs 1
python evals/run_eval.py --mode deep --runs 1 --label deep   # deep-research retrieval
python evals/compare.py evals/results/A.json evals/results/B.json
```

| Metric | Meaning |
|---|---|
| `recall` | must-include papers (from `evals/golden.yaml`) present in the final list |
| `candidate_recall` / `shortlist_recall` | the same, after retrieval / after rerank: locates where papers are lost |
| `precision` | share of the final list an LLM judge rates relevant to the question |
| `recent_precision` / `expansion_precision` | precision of the papers chosen as "recent" / via citation expansion |
| `grounding` | summary citations that exist in the reading list (`--mode full`) |

Each run is repeated to measure natural LLM variance. `compare.py` marks differences
within that spread as noise. With tracing on, each run's metrics are also attached to its
Langfuse trace as scores, and all runs of one eval share a session.

## Development

```bash
pytest                  # unit tests (no network: fake HTTP server, fake LLM/embedder)
ruff check . && ruff format .
```

```
src/research_agent/
  config.py  models.py  prompts.py      settings, data models, prompts
  sources/                              async OpenAlex + Europe PMC clients (retries, cache)
  llm.py  embeddings.py                 Groq JSON calls, Gemini embeddings
  planning.py  synthesis.py             LLM steps
  retrieval/                            recent window, buckets, second source, rerank,
                                        citation expansion, selection
  pipeline.py                           orchestration (LangGraph graph: state, nodes, edges)
  deep.py                               deep research (sub-questions, parallel research, report)
  tracing.py                            Langfuse tracing helpers (no-op without keys)
  agent/                                tool-calling agent (LangGraph loop), tools, history
                                        budget, grounding
  chat/                                 chat store (SQLite), memory (summary + recent turns),
                                        follow-up context, one chat turn
  voice/                                speech-to-text (Whisper), speakable text for answers
  api/                                  FastAPI app, chat + voice routes, SSE streaming
  api/static/                           chat web page (HTML, CSS, result renderers, chat logic)
  evals/                                golden matching, LLM judge, metrics, runner
evals/                                  golden dataset, eval + compare scripts, results
tests/
```

## Acknowledgements

Paper metadata from [OpenAlex](https://openalex.org) (CC0) and
[Europe PMC](https://europepmc.org).
