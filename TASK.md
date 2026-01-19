# Agent comparison CLI
Your task is create a simple CLI wrapper so that:
- I point it to an input file to provide as context,
- it calls multiple agent SDKs simultaneously,
- it writes each of their outputs to files.

## Usage
Something like
```bash
$ uv run agents.py ./cases/fish.md
```

Results in:
```
$ ls cases/
fish.md
gpt_5-2_fish.json # the raw HTTP response
gpt_5-2_fish.md # the text response, if parseable
gemini_flash_3-0_fish.json
parallel_pro_fish.json
# etc.
```

The agent SDKs to compare:

| Agents' docs                                                          |
| --------------------------------------------------------------------- |
| [Agent SDK](https://platform.claude.com/docs/en/agent-sdk/overview)   |
| [Agents SDK](https://openai.github.io/openai-agents-python/)          |
| [Task API](https://docs.parallel.ai/task-api/task-quickstart)         |
| [Pro Search](https://docs.perplexity.ai/guides/pro-search-quickstart) |
| [Google ADK](https://google.github.io/adk-docs/)                      |
| [Manus API](https://manus.im/docs/integrations/manus-api)             |

Additional instructions:
- Manage dependencies with uv.
- Use Typer for the CLI.
- I haven't given you a .env yet. Do your best without it, then I'll give it to you tro try again.
