# Go-live checklist

Turning `outreach.dry_run` to `false` makes approved emails real. Until then, every send is a
dry run: the cold mail MCP server gets `DRY_RUN=true` and never contacts Gmail.

Even when live, nothing is sent without your approval, a one-time token bound to the exact
email you approved, and the daily cap (`outreach.max_sends_per_day`).

## 1. Automated checks

```bash
uv run agent-os golive
```

All required checks (✓/✗) must pass. Warnings (!) are worth fixing:

| Check | What it means | How to fix |
|---|---|---|
| postgres, migrations | Durable state at the latest schema | `docker compose up -d db`, `uv run agent-os db init` |
| backup | A dump from the last 2 days | `uv run agent-os db backup` (the worker does it nightly) |
| coldmail mcp, templates | The server starts and every category's resume file exists | Check `COLDMAIL_APP_PATH` in `.env` |
| send token | `secrets/coldmail_gmail_token.json` has only `gmail.send`, chmod 600 | Recopy from the cold mail app, `chmod 600` |
| dry-run rehearsal | At least one approved send went through the token check | Step 2 below |
| daily send limit | `outreach.max_sends_per_day` is between 1 and 50 | `config.yaml` |
| gmail read-only (warning) | The inbox watcher can read replies | `uv run agent-os gmail auth` |
| drafts kept out of traces (warning) | `langfuse.trace_drafts` is false | `config.yaml` |

## 2. Rehearse in dry run (manual)

1. `uv run agent-os chat`, then: `reach out to this person: <path to a LinkedIn PDF>`.
2. Check the approval card: recipient, subject, attachment and personal line. Approve it.
3. The answer should say "Dry run … approved but not sent". Run `uv run agent-os approvals`
   to confirm nothing is still pending.
4. Ask `follow up with <same name>` and confirm it says the follow-up is not due yet.
5. Reject one draft and edit one draft (press `e`, change the body), and confirm both behave
   as expected.

## 3. Evals (manual)

```bash
uv run agent-os eval intent
uv run agent-os eval inbox_classify
uv run agent-os eval resume_matcher
```

Suggested bars for going live with the current model: intent ≥ 80% (primary intent ≥ 90%),
inbox_classify ≥ 80%, resume_matcher top-3 ≥ 80%. The seed datasets are small: review the
labels in `evals/datasets/` and add your own real cases. Re-run after any model or prompt change.
Every run is scored in Langfuse (tag `eval`) so you can compare.

## 4. Send one real email to yourself (manual)

1. Set `outreach.dry_run: false` in `config.yaml`.
2. Create a contact with your own second address, or a friend who agreed to it, and send the
   first email through chat. Approve it.
3. Confirm it arrived with the right attachment and formatting, and that it is in the sent
   folder of the cold mail Gmail account.
4. Run the same request again and confirm it is refused, because the step was already sent.

## 5. Daily operation

- `uv run agent-os worker` in a terminal (or a login item) runs the inbox watcher at 08:00, the
  memory curator at 23:00 and a backup at 03:30. Jobs missed while the laptop slept run when it
  starts.
- `uv run agent-os approvals` reviews follow-ups and memory changes queued by scheduled runs.
- To stop sending at once, set `outreach.dry_run: true`. It takes effect on the next start of
  `chat` or `worker`.
