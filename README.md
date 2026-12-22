# agent-os

Personal multi-agent system on LangGraph with a local Qwen model. See `PLAN.md` for decisions and phases.

## Run (Phase 1)

```bash
uv sync                                   # install
uv run agent-os health                    # model runtime, embeddings, Postgres, Langfuse
uv run agent-os chat                      # streaming chat (echo agent); /think /new /exit
uv run agent-os chat --no-thinking        # thinking off for this session
AGENTOS_LLM__ACTIVE=sglang uv run agent-os chat   # use the SGLang profile instead of Ollama
uv run agent-os llm probe                 # re-probe thinking switch + JSON-schema support
```

Durable history (optional; chat works without it):

```bash
docker compose up -d db                   # Postgres 16 + pgvector, data in ./data/postgres
uv run agent-os db init                   # pgvector extension, migrations, LangGraph tables
uv run agent-os db backup                 # pg_dump into ./backups (keeps the newest 14)
```

Tracing: put `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` in `.env`.

## Config

`config.yaml` holds structure (runtime profiles, thinking per node, paths); `.env` holds secrets.
Override any setting with `AGENTOS_<SECTION>__<KEY>`, e.g. `AGENTOS_THINKING__ENABLED=false`.

## Develop

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
```
