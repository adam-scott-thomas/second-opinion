# second-opinion

MCP server that cross-examines your AI with other AIs. Three providers, seven tools, graceful degradation.

## Providers

| Provider | Models | Env var |
|----------|--------|---------|
| OpenAI | gpt-5.2, o3, o4-mini, gpt-4o, gpt-4o-mini | `OPENAI_API_KEY` |
| xAI (Grok) | grok-3, grok-3-mini | `XAI_API_KEY` |
| Anthropic | claude-sonnet, claude-haiku | `ANTHROPIC_API_KEY` |

Any provider can be missing. If a provider runs out of credits mid-session, the server circuit-breaks it and routes to the next available provider. No crashes, no error walls — it just keeps going with what's left.

## Tools

| Tool | What it does |
|------|-------------|
| `consult` | Ask one model a question |
| `debate` | Two models argue FOR/AGAINST, a third judges |
| `panel` | N models answer independently, then synthesis |
| `roast` | Brutal dual code review from two providers |
| `gut_check` | Quick YES/NO/MAYBE from 3 models at once |
| `brainstorm` | Multi-turn back-and-forth until convergence |
| `maelstrom` | Full 5-agent forced-debate pipeline with contract enforcement |

## Install

```bash
pip install fastmcp openai
```

## Configure

Add to `~/.claude/mcp.json`:

```json
{
  "mcpServers": {
    "second-opinion": {
      "command": "python",
      "args": ["/path/to/second-opinion/server.py"],
      "env": {
        "OPENAI_API_KEY": "sk-...",
        "XAI_API_KEY": "xai-...",
        "ANTHROPIC_API_KEY": "sk-ant-..."
      }
    }
  }
}
```

All three keys are optional. The server works with just one provider.

## Graceful Degradation

The server tracks consecutive failures per provider. After 3 failures (or any billing/quota error), that provider is circuit-broken for the session. All tools automatically fall back to the next available provider.

```
[second-opinion] providers up: [openai, xai], down: [anthropic] (missing API keys)
```

If a provider comes back (e.g., rate limit clears), reset the session by restarting Claude Code.

## Maelstrom

The `maelstrom` tool is a port of the Quorum Protocol pipeline — a 5-agent forced-debate system:

1. **Divergence** — Force conceptual expansion (no agreement allowed)
2. **Historian** — Cite real systems and failure modes as constraints
3. **Adversarial** — Attack the entire premise ("this is the wrong game")
4. **Synthesis** — Collapse to decisions, discard 40%+ of input
5. **Termination** — Circuit breaker, kills the loop when novelty is exhausted

Agents are spread across providers for genuine diversity of thought. Kill phrases cause contract violations. The pipeline loops until the termination judge says stop.

## Requirements

- Python 3.10+
- `fastmcp` >= 3.0
- `openai` >= 1.0
