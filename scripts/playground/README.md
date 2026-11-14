# Playground: start and stop

The playground is a local web UI for asking questions as a chosen user. It shows the plan, the steps, the
citations and per-stage timings. It listens on http://127.0.0.1:8790 (this machine only).

## Before you start

- **Ollama must be running** with `nomic-embed-text` (question embeddings) and `llama3.2:3b` (answers):
  `ollama list` should show both. Use `qwen2.5:7b` too if you plan with a local model.
- **Planner (default `claude:sonnet`):** this uses the Claude Code CLI on your subscription. For a fully
  local planner, pass `--planner-model qwen2.5:7b`.
- **Indexing:** the index must be built (`data/index`). The playground only reads it.

## Start

From the project root, in a terminal you keep open:

```
cd ~/Documents/projects/company-ai
.venv/bin/python -I scripts/playground/playground.py data
```

It loads the models first (warm-up), then prints `Playground on http://127.0.0.1:8790 (... vectors, plans
by ..., answers by ...; warm-up ... ms). Ctrl+C to stop.` Open that address once that line appears.

Useful options:

| Option | What it does |
|---|---|
| `--planner-model qwen2.5:7b` | plan with a local Ollama model instead of `claude:sonnet` (or set `$COMPANY_AI_PLANNER`) |
| `--model <ollama model>` | model that writes the answers (default `llama3.2:3b`, or `$COMPANY_AI_LLM`) |
| `--reranker BAAI/bge-reranker-v2-m3-int8` | re-score the top 10 hits with the cross-encoder (D49): better first result, about 5 to 14 s more per search (or `$COMPANY_AI_RERANKER`) |
| `--rerank-depth N` | how many hits the reranker re-scores (default 10) |
| `--port N` | listen on another port (default 8790) |
| `--console` | question prompt in the terminal instead of the web UI |

To keep it running after the terminal closes:

```
nohup .venv/bin/python -I scripts/playground/playground.py data > /tmp/playground.log 2>&1 &
```

## Stop

- **Started in a terminal:** press **Ctrl+C** in that terminal.
- **Started in the background, or you can't find the terminal:**

  ```
  pkill -f "scripts/playground/playground.py"
  ```

  Check that it stopped: `pgrep -af playground.py` prints nothing, and the port is free
  (`ss -ltn | grep 8790` prints nothing).

## Restart

Stop it, then start it again with the same command. **Restart after any change to the index**, for example
building or rebuilding the IVF-PQ index (E34) or a large re-index. A running playground keeps reading the
version of the vector store it opened at start-up, so it would not see the change.

## If it doesn't start

| Symptom | Fix |
|---|---|
| `OSError: [Errno 98] Address already in use` | another playground is still running: stop it (above), or use `--port 8791` |
| connection errors to `127.0.0.1:11434` | Ollama isn't running: `ollama serve` (or start its service) |
| planner errors with `claude:sonnet` | the Claude Code CLI isn't logged in; run `claude` once, or use `--planner-model qwen2.5:7b` |
| `ModuleNotFoundError` | run it from the project root with `.venv/bin/python`, not the system Python |
