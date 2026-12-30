# OpenAI-passthrough RunPod Ollama worker

A RunPod Serverless worker that serves [Ollama](https://ollama.com) models and
supports **RunPod's OpenAI-compatible passthrough** (`/openai/v1/*`), so
OpenAI-format clients work directly against the endpoint.

Based on [lukepiette/worker-ollama](https://github.com/lukepiette/worker-ollama)
/ [runpod-workers/worker-ollama](https://github.com/runpod-workers/worker-ollama);
adds the `openai_route` passthrough branch (Ollama serves OpenAI-compatible
routes at `/v1/*` natively — the handler just forwards them).

## What it adds

RunPod's platform turns `POST https://api.runpod.ai/v2/<ENDPOINT>/openai/v1/chat/completions`
into a job shaped like:

```json
{ "input": { "openai_route": "/v1/chat/completions", "openai_input": { "...openai body...": true } } }
```

Upstream handlers ignore `openai_route` and answer with an error, so the
platform proxy returns `502`. This handler forwards `openai_route` (defaulting
the model to `OLLAMA_MODEL`) to Ollama's native OpenAI server and yields the
response back, streaming included.

## Env vars

| Var | Purpose |
|---|---|
| `OLLAMA_MODEL` | Default model (pulled at worker start, used when requests omit `model`) |
| `HF_TOKEN` | Optional: pull gated/private `hf.co/...` models |
| `OLLAMA_*` | Passed through to `ollama serve` (context length, flash attention, ...) |

## Job input shapes

1. OpenAI passthrough: `{"openai_route": "/v1/chat/completions", "openai_input": {...}}`
   (also `/v1/completions`, `/v1/models`, `/v1/embeddings`)
2. Chat: `{"messages": [...], "model": "...", "stream": false}`
3. Completion: `{"prompt": "...", "model": "...", "stream": false}`
