# small-model-coding-harness: make small local LLMs reliable in any coding agent

An OpenAI-compatible proxy between the agent you already use (OpenCode/Crush, Codex CLI, Continue, Cline, Goose, ...) and llama.cpp, Ollama, LM Studio or vLLM. Change one base URL.

```
uvx small-model-coding-harness serve --upstream http://localhost:11434 --log-dir ./harness-log   # http://127.0.0.1:8089/v1
uvx small-model-coding-harness doctor --model qwen3:8b        # does the server emit native tool_calls?
uvx small-model-coding-harness bench --model qwen3:8b         # 30 tool-call prompts: valid-call rate raw vs repaired
uvx small-model-coding-harness profiles
```

- **Tool-call repair.** Text that was meant as a call (fenced block, `<tool_call>` tags, bare JSON, Python-style `name(arg=...)`) becomes a real `tool_calls` entry, only for a known tool with all required arguments.
- **One call per turn.** Parallel calls are cut to the first; tool results are capped (head + tail with a note); old tool bodies, then whole old turns, are dropped to fit the context window; an identical call repeated three times gets a nudge appended to the last tool result.
- **A thinking cap that cannot loop.** On a breach the stream is aborted and retried once with the profile's thinking-off patch; thinking is never switched back on inside the request, and unknown profile keys are errors, not ignored.
- **Streaming stays valid.** Requests without tools pass through untouched. With tools the answer is assembled, repaired and re-emitted as proper `chat.completion.chunk` events.
- **Transparent.** `--log-dir` writes JSONL of every change, and responses carry an `X-Harness-Changes` header.
- Zero dependencies (standard library), bound to `127.0.0.1` only. No agent, no model serving, no Anthropic or Responses API in v0.1.

`profiles.toml` has `match` (model-name substring), `temperature`, `context_window`, `tool_result_cap`, `fit_at`, `one_call_per_turn`, `thinking_budget` and `disable_thinking_patch`. Copy the built-in one and pass `--profiles`.

## Limits

- Not run against a real local model yet, so the repair results and the bench table are unmeasured; only fake-upstream paths have been written for.
- Context fitting estimates tokens as characters / 4 (no `/tokenize` call yet).
- A thinking breach is detected from `reasoning_content`, `reasoning` or `<think>` text; servers that hide reasoning cannot be capped.

MIT licensed.
