# Agent OS: Phase 0 plan

Status: **Phase 1 built, waiting for your review.** Phase 0 discovery ran 2026-12-22.

## 0. Decisions (2026-12-22)

| Topic | Decision |
| --- | --- |
| Runtime | Set in config. `config.yaml` has `llm.profiles.{ollama,sglang}` and `llm.active` picks one (now `ollama`). Switch with `llm.active: sglang` or `AGENTOS_LLM__ACTIVE=sglang` |
| Model | Whatever is installed: `qwen3.5:2b` on Ollama. The SGLang profile is pre-filled with the running `mlx-community/Qwen3-0.6B-4bit` |
| Thinking switch | Probed once per runtime and model, cached in `data/cache/llm_capabilities.json`. Both runtimes resolved to `reasoning_effort: none` |
| Structured output | Validate and retry on both runtimes. JSON schema is unsupported on Ollama MLX and gives a grammar error on SGLang MLX. The probe turns constrained decoding on automatically once it works |
| Reasoning field | `ChatOpenAI` drops non-OpenAI fields, so `ReasoningChatOpenAI` keeps `reasoning` (Ollama) and `reasoning_content` (SGLang) |
| Thinking budget | `thinking.max_thinking_tokens` (1024). On overflow the call is retried with thinking off, because `reasoning_effort: low` does not cap anything |
| Embeddings | `nomic-embed-text` on Ollama (768 dims, set in config). Resume chunks get a pgvector `ivfflat` index, with `lists` sized from the row count and rebuilt after each re-index |
| Postgres | Docker Compose `pgvector/pgvector:pg16`. Data is bind-mounted to `./data/postgres` on the Mac, so it survives container crashes and removal and Docker resets. Durability defaults are left on, `restart: unless-stopped`, and `agent-os db backup` writes `pg_dump` files to `./backups` |
| Without Postgres | Chat still runs, with in-memory history and a yellow warning |
| Resumes | `~/Desktop/JobHunt/Resumes` (17 variants). `Downloaded/` is excluded |
| Gmail credentials | OAuth client and `gmail.send` token copied from the cold mail app into `.env` and `secrets/coldmail_gmail_token.json`, both git-ignored and owner-only. The read-only inbox token is still needed (Phase 4) |
| Cold mail repo | Read only. Templates are imported from `app.py`. Sending is reimplemented in the MCP server (Q3 recommendation) |
| Remaining Q defaults | Q4 personal line in the wrapper, Q5 one-time read-only import, Q9 Langfuse Cloud. Work happens on a branch per phase |
| Test tooling | `openai` 3.x uses `httpx2`, so the gateway takes one injectable `httpx2` client and tests use `httpx2.MockTransport` instead of respx |
| Layout | `app/` package at the repo root, as in the spec. `app/runtime.py` (run loop) and `app/prompts.py` (prompt loader) were added |
| MCP SDK | mcp 2.x renamed FastMCP to `MCPServer` (`mcp.server.mcpserver`) and uses snake_case fields (`input_schema`, `is_error`, `structured_content`). `app/mcp/hub.py` keeps one stdio session per server open and registers each tool as `<server>.<tool>`. Side effects come from config, never from the server |
| Gmail (Q6) | Our own read-only server, `mcp_servers/gmail_readonly`. It uses GET requests only, accepts only a token whose scope is exactly `gmail.readonly`, and the hub drops write-like tool names. Sign-in is `agent-os gmail auth` (loopback with PKCE) |
| Interviews (Q8) | Notes, scores and evidence live in Postgres (`interviews`). Add them in chat (`add_interview`); a folder import is optional and only reads files. A score counts only if its evidence quote is really in the notes |
| Drafts and logs | Langfuse `mask` hides drafts (unless `langfuse.trace_drafts`) and always hides tokens and received email text. Interrupt payloads are `Sealed` dicts so their repr never leaks a draft into a trace status. JSONL logs mask the same keys |
| Follow-ups | Steps are decided in code from Postgres state and dates. The inbox watcher lists due follow-ups, and the job starts one outreach run each that stops at approval. A rejected follow-up stops automatic re-queueing |
| Machine | The 16 GB M3 swaps heavily with Ollama MLX, SGLang MLX and Docker all running (a 274-token rank call took 126 s). Run one model runtime at a time. Ollama's default context is 4096; raise it with `OLLAMA_CONTEXT_LENGTH=8192` if long JDs get cut off |
| Chat memory | Every finished chat turn goes to `chat_memory` (secrets scrubbed, truncated) with a nomic embedding and a generated tsvector; search fuses ivfflat and keyword hits (RRF). Idle sessions are summarized nightly. General chat recalls other sessions automatically; `/private` pauses recording |
| Contacts | `import coldmail-contacts` reads `data/app.db` and `contacts*.csv`. Status comes from the app's Reached Out / Followed Up / Replied columns; Apollo's Status column is kept as a note only. Phone numbers are not imported |
| Sectors | "AV" and other groups are company lists in `config.yaml` → `sectors` (substring match, `=` exact). AV includes carmakers with autonomy teams (Rivian, Lucid, GM, ...). Contact search and the DB assistant's prompt use them |
| DB from chat | Reads: one SELECT in a READ ONLY transaction under NOLOGIN role `agentos_reader` (data tables only). Writes: previewed in a rolled-back transaction, then run under `agentos_writer` with a one-time approval token for the exact SQL. Approvals, idempotency, checkpoints are unreachable |
| Revising drafts | Approval cards have [c]hange: an instruction makes the agent rewrite and show a new card; no token is issued until approve |

All earlier open questions are resolved.

## 1. Environment (what I found)

| Item | Finding | Consequence |
| --- | --- | --- |
| Repo | Empty git repo on `main`, no commits | Phase 1 starts from scratch |
| Machine | Apple M3, **16 GB RAM** | `max_concurrency: 1`, modest context, keep Docker usage small |
| Python | System 3.9.6 (too old). Available via uv/Homebrew: 3.11.17, 3.12.15, 3.13.4, 3.14.8 | Pin `requires-python = ">=3.11"`, develop on **3.13** |
| uv | 0.13.0 | OK |
| ruff | Not installed globally | Add as a uv dev dependency, no global install |
| Docker | 28.4.0 installed, **daemon not running** | Needs Docker Desktop started for Postgres (see Q7) |
| psql | Not installed | Not needed; use `docker exec` or Python |
| LLM runtime | **Ollama 0.40.2** running on `:11434`, OpenAI-compatible `/v1` works | `LLM_RUNTIME = Ollama` |
| Models pulled | Only `qwen3.5:2b` (2.2B params, mxfp8, **MLX runner**, 262k ctx, capabilities: completion, vision, thinking, tools) | See Q1: spec says "Qwen3 4-bit" |
| Embedding model | **None pulled** | See Q2 |

### 1.1 LLM capability probe (Ollama `/v1/chat/completions`, `qwen3.5:2b`)

| Capability | Result | Gateway design impact |
| --- | --- | --- |
| Thinking default | On. Reasoning comes back in a **separate `message.reasoning` field**, not inline `<think>` tags | Parse the separate field first; keep inline `<think>` parsing for other runtimes |
| `chat_template_kwargs: {enable_thinking: false}` | **Ignored** (still thinks) | Spec's primary method does not work here |
| `/no_think` in system prompt | **Ignored** (still thinks) | Spec's fallback does not work here either |
| `reasoning_effort: "none"` | **Works**: no reasoning, 2 completion tokens vs 568 to 1622 with thinking | Use this as the primary off-switch on Ollama |
| `response_format: json_schema` | **Error: "structured output is unavailable"** | No constrained decoding with this model |
| `response_format: json_object` | Same error | |
| Native `/api/chat` `format` schema | Same error | Likely an MLX-runner limitation, not a model one |
| Streaming deltas | Works. Delta keys are `role`, `content`, `reasoning`. Reasoning streams token by token in `delta.reasoning` | The adapter can emit live `Thinking` events, if the client keeps the field (R3) |
| `reasoning_effort: "low"` | **Does not cap thinking.** "Say hi in 3 words" was still reasoning after 90 s and about 1,600 chunks, and produced no content | Only `none` is a real control. Thinking-enabled nodes need a token or time budget (R4) |
| Tool calling | Works (OpenAI `tool_calls`, correct args on a simple case) | Native tool calling is fine for agents |
| Embeddings with the chat model | Error | A separate embedding model is required (Q2) |

Cost of thinking: "What is 17*3?" took **1,622 completion tokens** with thinking on and 2 with it off. Per-node thinking defaults matter a lot for latency on this machine.

**Proposed thinking control (deviation from spec 5.2):** at startup the gateway probes the runtime once and caches which strategy works, trying in order:
1. `reasoning_effort: "none"` (Ollama, confirmed)
2. `chat_template_kwargs.enable_thinking` (vLLM, SGLang, LM Studio, some MLX-LM builds)
3. `/no_think` suffix (older Qwen3 chat templates)
4. none available: thinking is always on, so we parse it and hide it if disabled

**Structured output:** the `validate + retry with the error fed back` path from the spec becomes the **main path** for this model, not the fallback. The gateway still probes `json_schema` at startup, so switching to a model or runtime that supports it turns constrained decoding on with no code change.

## 2. Cold mail app: how it works today (read only, not modified)

Path: `/Users/vishwajeethogale/Desktop/Master's/Cold-emailing-automation/app.py` (944 lines) plus `database.py` and `gmail_auth.py`. It is a Streamlit app, run locally or via Docker on port 8080.

I did **not** open `.env`, `.streamlit/secrets.toml`, or either `credentials.json`; they contain secrets. Note that this repo has uncommitted changes in its working tree. I left them alone.

**Storage.** SQLite at `data/app.db`, table `contacts` with columns first_name, last_name, title, company, email (unique), and the flags reached_out, followed_up, replied_to_mail (`'Yes'`/`'No'` strings), plus timestamp. It holds roughly 465 contacts (the counts come from `contacts.csv` and `contacts-AV.csv`). There is one follow-up flag, with no follow-up count and no Gmail thread id.

**Templates.** These are plain Python functions that build f-strings from a contact dict with keys `First Name`, `Last Name`, `Title`, `Company`. There are two categories in a `CATEGORIES` dict:

| Category | Resume attached | Functions |
| --- | --- | --- |
| `ML, Evaluation & Agentic` | `VishwajeetHogaleGeneral.pdf` | `reach_out_template_ml`, `follow_up_template_ml`, `follow_up_subject_ml` |
| `Computer Vision & Deep Learning` | `VishwajeetHogaleRobotics.pdf` | `reach_out_template_cv`, `follow_up_template_cv`, `follow_up_subject_cv` |

The reach-out subject is the constant `"Application for Machine Learning Engineer Roles"`. Each category has **one** follow-up template, while the spec wants `follow_up_1` and `follow_up_2`. The templates have **no slot for model-written personal lines**.

**Sending.** `send_email_gmail(service, recipient, subject, body, attachment_path, from_addr)` builds a `multipart/alternative` message (plain text in quoted-printable with `format=flowed`, plus an HTML version of the same text), attaches the resume, and calls `users.messages.send`. Auth uses the Gmail **`gmail.send` scope only**, from `st.secrets["token_json"]`, then `token.json`, then an interactive browser OAuth flow.

**Problems with wrapping it as-is:**
1. `send_email_gmail` **swallows all exceptions** (it calls `st.error`) and **returns nothing**. An MCP wrapper cannot tell success from failure and gets no Gmail message or thread id, but the spec needs `gmail_thread_id`.
2. `authenticate_gmail` depends on Streamlit (`st.secrets`, `st.cache_resource`) and can open a browser. That is wrong for a background MCP server.
3. Importing `app.py` pulls in Streamlit and runs its decorators at import time. `database.py` has a hard-coded absolute DB path. Both still import fine, just noisily.

**Proposed wrapper (see Q3):** `mcp_servers/coldmail/server.py` **imports the template functions and `CATEGORIES` from `app.py`**, so your templates stay the single source of truth, but **implements sending itself**. It copies the same MIME construction, uses its own non-Streamlit Gmail credentials with the `gmail.send` scope, raises on error, and returns `{message_id, thread_id}`. `app.py` stays untouched.

## 3. Library versions to pin

Latest on PyPI as of 2026-12-22. I will pin with `~=` (compatible minor) in `pyproject.toml` and commit `uv.lock`. In Phase 1, before writing code against each library, I will read its **installed** source and docs, since the APIs listed below change often.

| Package | Version | Verify in Phase 1 |
| --- | --- | --- |
| langgraph | 1.3.6 | v2 stream format, `get_stream_writer`, `Send`, `interrupt`/`Command(resume=)`, subgraph streaming namespaces |
| langgraph-checkpoint-postgres | 3.3.0 | `AsyncPostgresSaver`, `AsyncPostgresStore` setup and pgvector index config |
| langchain-core | 1.9.6 | |
| langchain-openai | 1.8.11 | **whether `ChatOpenAI` keeps Ollama's `reasoning` delta field** (see risk R3) |
| langchain-mcp-adapters | 0.3.2 | compatibility with mcp 2.x, `MultiServerMCPClient` API |
| mcp | 2.4.0 | where FastMCP lives in 2.x |
| langfuse | 5.3.0 | LangChain callback import path, how session, user, tags and scores are set in v5 |
| pydantic / pydantic-settings | 2.14.4 / 2.16.4 | YAML settings source |
| typer | 0.29.5 | |
| rich | 15.0.0 | Rich `Live` for the TUI; Textual 8.2.8 only if Rich gets awkward |
| apscheduler | 3.11.4 (3.x line; 4.x is not the PyPI latest) | `AsyncIOScheduler` |
| sqlalchemy / alembic | 2.1.10 / 1.20.1 | async engine with psycopg |
| psycopg[binary,pool] | 3.3.10 | |
| pgvector | 0.5.1 | SQLAlchemy `Vector` type |
| pypdf | 7.4.2 | pure Python. PyMuPDF 2.3 extracts better but is AGPL; only if pypdf output is poor |
| dev: ruff, pytest, pytest-asyncio, respx | 0.17.8, 9.2.0, 1.5.0, 0.23.1 | respx mocks the LLM HTTP server in gateway tests |

## 4. Derived config for this machine

```yaml
llm:
  base_url: http://localhost:11434/v1
  model: qwen3.5:2b            # pending Q1
  max_concurrency: 1           # 16 GB: one generation at a time
  request_timeout_s: 180
  structured_output: auto      # probe at startup; resolves to validate_retry for qwen3.5:2b
  thinking_control: auto       # probe at startup; resolves to reasoning_effort on Ollama
```

Context length: Ollama's OpenAI endpoint does not take `num_ctx` per request. I will set it once with `OLLAMA_CONTEXT_LENGTH`, or with a small Modelfile alias such as `agentos-qwen`, to **8192**. That is enough for one resume variant set or one JD per prompt. Raise it to 16k only if a larger model is still fast enough.

## 5. Open questions (please answer)

**Q1. Model.** Only `qwen3.5:2b` (mxfp8, MLX) is installed, but the spec says "Qwen3, 4-bit". A 2B model will struggle with intent classification, planning, and multi-variant resume ranking, and on this runner it has **no structured output**. Options:
   - (a) keep `qwen3.5:2b` for now, and rely on retries, few-shot prompts and evals
   - (b) pull a larger Qwen3.x model in a **GGUF/llama.cpp** build (about 7 to 9B at 4-bit, about 5 to 6 GB). On Ollama's llama.cpp runner, JSON-schema constrained decoding usually works. I would probe it before committing to it.
   - (c) use 2B for routing and slot filling, and a larger model for planner, matcher and coach (per-node model in the gateway)

   My recommendation is (b), or (c) if latency is a problem. Pulling a model counts as a heavy install, so I need your OK and the exact tag.

**Q2. Embeddings.** No embedding model is pulled. I suggest a small one through Ollama, about 0.3 to 0.6 GB. Which one, and may I pull it?

**Q3. Cold mail sending.** Do you agree with the wrapper in section 2: reuse your templates from `app.py`, and have the MCP server send with its own Gmail client so it gets errors and thread ids? The alternative is to call `send_email_gmail` unchanged and accept no thread ids and no failure detection. That would push inbox matching onto search by recipient address.

**Q4. Personal lines and follow-ups.** Your templates have no place for model-written lines and only one follow-up each. My proposal:
   - insert an optional `personal_line` paragraph after the greeting **in the wrapper** (your templates are unchanged)
   - use your existing follow-up template for both `follow_up_1` (day 5) and `follow_up_2` (day 10), or you write a second one later as a skill or template file

   Is that OK?

**Q5. Existing contacts.** Your SQLite DB has about 465 contacts with reached-out, followed-up and replied flags. Should agent-os:
   - (a) ignore them
   - (b) do a **one-time read-only import** into Postgres, so that it knows who you already emailed and the follow-up logic is correct (recommended)
   - (c) keep both in sync, which means writing to your app's DB and so changing your app's data

**Q6. Gmail MCP (read-only).** Which Gmail MCP server do you use (command or URL)? It needs a **`gmail.readonly`** credential separate from the cold-mail `gmail.send` one. Regardless of the server, I will also enforce read-only in the tool registry with an allowlist of read tools.

**Q7. Postgres.** Docker Desktop is installed but not running, and on 16 GB its VM costs about 2 to 4 GB next to the model. Choose between:
   - (a) Docker Compose as in the spec, with a capped VM memory
   - (b) Homebrew `postgresql@16` plus `pgvector`, which is lighter. The spec's `docker-compose.yml` would stay in the repo for portability.

**Q8. Folder paths.**
   - **Resumes:** about 20 PDFs sit in the cold mail folder, including several `_old` variants. Indexing all of them would let stale versions win. Should I use a dedicated folder with only current variants? If so, which path, and which files go in it?
   - **Interviews:** `~/Desktop/Master's/Interview_prep` has Python/MNIST code, not notes. Where are your interview notes and transcripts, and in what format (md, txt, pdf, docx)?
   - **LinkedIn PDFs:** `~/Desktop/Master's/LinkedIn` has scraper and bot code, no profile PDFs. Which folder should I use?

**Q9. Langfuse.** Cloud or self-hosted? On 16 GB I recommend **Langfuse Cloud** with keys in `.env`. Traces will not include email bodies unless `observability.trace_drafts: true`.

**Q10. Commits.** The repo has no commits yet. Should I commit straight to `main` phase by phase, or work on a branch per phase? Should I also commit your spec as `SPEC.md`, so later sessions can read it?

## 6. Risks

| # | Risk | Mitigation |
| --- | --- | --- |
| R1 | A 2B model gives poor routing, planning and ranking | Q1. Keep schemas small, few-shot prompts in `.md`, deterministic code wherever possible (follow-up decision, slot validation), confidence threshold that asks you instead of guessing, evals from Phase 2 onward instead of waiting for Phase 7 |
| R2 | No constrained decoding means JSON retries add latency | Short schemas, `reasoning_effort: none` on structured calls, retry with the validation error, typed error turned into a question to you |
| R3 | `ChatOpenAI` may drop Ollama's non-standard `reasoning` delta, so thinking would not stream | Check langchain-openai source in Phase 1. If it drops the field, the gateway uses a thin wrapper that reads raw deltas, or `langchain-ollama` behind the same gateway interface. Both are invisible to agents |
| R4 | Thinking is very verbose (1.6k tokens or more for trivial prompts, and it can run past 90 s), and `reasoning_effort: low` does not limit it | Thinking off by default except planner, coach and curator. Per-node `max_thinking_tokens` budget: the gateway streams, counts reasoning tokens, and when the budget is hit it aborts and re-asks with thinking off. UI shows thinking collapsed |
| R5 | Memory pressure from model + Postgres + Docker VM + embeddings + IDE | Q7. Concurrency 1, 8k context, embeddings computed in batches only when resume hashes change |
| R6 | Two sources of truth for outreach state (your SQLite and agent-os Postgres) | Q5. Agent-os never writes to your app's DB unless you choose (c) |
| R7 | LangGraph checkpointer and store tables are created by their own `.setup()`, not Alembic | Alembic owns app tables only. A `agent-os db init` command runs both. Documented |
| R8 | MCP stdio subprocesses in a long-running scheduler worker | Open an MCP session per job and close it at job end. Health-check before each job |
| R9 | Mac sleeps and cron jobs are missed | The `runs` table records the last success. On startup, compare it with the previous cron fire time and run missed jobs once, without stacking up repeats |
| R10 | Accidental sends | Three gates: `outreach.dry_run`, an approval token checked by the tool registry, and `DRY_RUN` in the MCP server env. Idempotency key `contact_id:status_step`. Daily cap. Gmail read-only enforced by an allowlist |

## 7. Phase 1 preview (after your answers)

- `pyproject.toml` (uv, Python 3.13), `config.yaml`, `.env.example`, `app/config.py`: Pydantic settings, YAML plus env overrides
- `docker-compose.yml` with `pgvector/pgvector:pg16`, or Homebrew setup notes depending on Q7. Alembic skeleton with the `runs` table only
- `app/llm/gateway.py`, `thinking.py`, `structured.py`: capability probe, semaphore, thinking parsing (separate field, inline tags, empty block), validate+retry, `healthy()`
- `app/streaming/events.py`, `adapter.py`, `sinks.py`: event union, LangGraph stream adapter, TUI and JSONL sinks
- `app/ui/tui.py`: minimal Rich Live view (stages, thinking dimmed, token stream)
- `app/observability/langfuse.py`: callback on every run config
- `agent-os chat` with an echo graph that streams tokens and thinking
- Tests: gateway against a respx mock (thinking on/off, inline `<think>`, empty think block, invalid JSON then valid on retry, capability probe), adapter against recorded stream parts, config loading
- Done when: chat streams with thinking toggled by config, a trace appears in Langfuse, `uv run pytest` and `uv run ruff check` pass
