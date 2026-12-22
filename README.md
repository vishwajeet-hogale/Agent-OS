# agent-os

A personal multi-agent system on LangGraph, running on a local Qwen model. `PLAN.md` has the
decisions; `GO_LIVE.md` covers what to check before real emails go out.

## Setup

```bash
uv sync
docker compose up -d db                   # Postgres 16 + pgvector, data in ./data/postgres
uv run agent-os db init                   # migrations + LangGraph tables
uv run agent-os health                    # model, embeddings, Postgres, Langfuse, MCP servers
uv run agent-os import coldmail-contacts  # one-time, reads the cold mail app's SQLite read-only
uv run agent-os gmail auth                # one-time browser sign-in, gmail.readonly only
```

## Use

```bash
uv run agent-os chat                      # talk to all agents; /think /tools /new /exit
uv run agent-os approvals                 # review emails and memory changes waiting for you
uv run agent-os worker                    # scheduled jobs (inbox 08:00, memory 23:00, backup 03:30)
uv run agent-os run-job inbox_watcher     # run one job now
uv run agent-os import interviews ~/notes # optional: interview notes from a folder into Postgres
uv run agent-os eval intent               # also: inbox_classify, resume_matcher
uv run agent-os golive                    # checks before outreach.dry_run: false
uv run agent-os db backup
```

Things to say in chat:

| Agent | Example |
|---|---|
| resume_matcher | "which resume should I use for this JD: ~/Downloads/jd.pdf" |
| outreach | "reach out to this person: ~/Downloads/Profile.pdf" · "follow up with Ada Lovelace" |
| inbox_watcher | "did anyone reply to my cold emails?" |
| interview_log | "add this interview with Acme, phone screen: <notes>" |
| interview_coach | "how have my interviews been going?" |
| memory_curator | "update your memory from today" |
| general_chat | anything else; it uses `memory.md` and skills in `skills/` |

Every email goes through an approval card (approve / edit / reject / later). While
`outreach.dry_run` is true (the default), approved emails are not sent.

## Config

`config.yaml` holds structure: runtime profiles, thinking per node, paths, schedule and MCP
servers. `.env` holds secrets. Override any setting with `AGENTOS_<SECTION>__<KEY>`, e.g.
`AGENTOS_LLM__ACTIVE=sglang` to use the SGLang MLX profile, or `AGENTOS_THINKING__ENABLED=false`.

Adding an agent: create `app/agents/<name>/` with `manifest.yaml`, `schemas.py` and `graph.py`
(`build_graph(ctx)` plus `summarize(result)`), with prompts in `prompts/*.md`.

## Develop

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
```
