# EU Funding Scout

Screens Horizon Europe calls against a group profile (`profiles/<group>.md`).

## Deploy (Nomad on the team Raspberry Pi)

```bash
cat-agent deploy --config cat-agent.config.toml --dir .
```

Stack lives at `192.168.1.128`. Change `nomad_addr` / `vault_addr` in `cat-agent.config.toml` if the Pi IP changes.

## Run (local)

**Terminal 1 — server:**

```bash
cd /Users/kcb/PycharmProjects/eu-funding-agent
python3.10 app.py
# or: cat-agent serve --factory app:registry
```

**Terminal 2 — request:**

```bash
curl -s http://127.0.0.1:8080/agents/funding-scout/run \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Find open Horizon Europe calls about edge-cloud and agentic systems, judge fit for our group"}]}' \
  | python3 -c "import sys,json; print(json.load(sys.stdin)['content'])"
```

## User-facing result

The API returns JSON with three parts:

| Field | What it is |
|-------|------------|
| **`content`** | **The report for humans** — summary paragraph, Markdown table, Notes |
| `messages` | Full transcript (tool calls, portal JSON, etc.) — for debugging only |
| `agent` | Agent name (`funding-scout`) |

With `jq`:

```bash
curl -s ... | jq -r '.content'
```

## Group profile

Set `CAT_AGENT_GROUP=computer-science` (default) or add `profiles/<name>.md`.

## Model

Set LLM via cat-agent env (e.g. `.env` or `CAT_AGENT_MODEL`). Swap models without code changes.

## Benchmark (decode vs prefill hypothesis)

```bash
cd eu-funding-agent
FUNDING_BENCHMARK=1 python3.10 scripts/benchmark_scout.py
```

Prints per-round `prompt` / `completion` tokens, TTFT, and a **VERDICT** on whether the final report round is decode- or prefill-dominated. Optional on serve: `FUNDING_BENCHMARK=1 python3.10 app.py` logs the same on each `/agents/funding-scout/run` request.

### Context size tuning

| Env | Default | Effect |
|-----|---------|--------|
| `FUNDING_DESCRIPTION_MAX_CHARS` | 4000 | Trims scope/description in `sedia_get_call` |
| `FUNDING_CONDITIONS_MAX_CHARS` | 12000 | Safety cap on eligibility text (usually untouched) |
| `FUNDING_MAX_OUTPUT_TOKENS` | 2048 | Caps final report length. **Do not go below ~1500** — the table gets truncated mid-row. Put table-first in the prompt so Notes drop before rows do. |
| `CAT_AGENT_PII_REDACT_PROMPTS` | `0` | Off here so DOI suffixes are not replaced with `[PII]` before the LLM sees tool JSON. |
