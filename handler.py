import hashlib
import json
import os
import time

import requests
import runpod

OLLAMA_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "")
HF_TOKEN = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN", "")
OLLAMA_MODELS_DIR = os.environ.get("OLLAMA_MODELS", "/root/.ollama/models")

# Ollama's OpenAI-compat layer (0.32.x) hard-codes a small context (2048) and
# ignores both OLLAMA_CONTEXT_LENGTH and model defaults, so OpenAI-shaped
# requests are translated to the native /api endpoints where options.num_ctx
# is honoured.
NUM_CTX = int(
    os.environ.get("OLLAMA_NUM_CTX")
    or os.environ.get("OLLAMA_CONTEXT_LENGTH")
    or 16384
)

session = requests.Session()


def get_local_models():
    response = session.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=10)
    response.raise_for_status()
    return [m["name"] for m in response.json().get("models", [])]


def pull_hf_model_with_token(model):
    """Pull an hf.co model using an HF access token (gated/private repos).

    Ollama's native pull authenticates with an SSH key, which serverless
    workers can't practically register. Instead, fetch the same manifest and
    blobs from Hugging Face's Ollama-compatible registry with bearer auth and
    write them straight into Ollama's model store.
    """
    ref = model.split("/", 1)[1]  # strip "hf.co/" or "huggingface.co/"
    repo, _, tag = ref.partition(":")
    tag = tag or "latest"

    headers = {"Authorization": f"Bearer {HF_TOKEN}"}
    manifest_response = session.get(
        f"https://huggingface.co/v2/{repo}/manifests/{tag}",
        headers={**headers, "Accept": "application/vnd.docker.distribution.manifest.v2+json"},
        timeout=60,
    )
    manifest_response.raise_for_status()
    manifest = manifest_response.json()

    blobs_dir = os.path.join(OLLAMA_MODELS_DIR, "blobs")
    manifest_dir = os.path.join(OLLAMA_MODELS_DIR, "manifests", "hf.co", repo)
    os.makedirs(blobs_dir, exist_ok=True)
    os.makedirs(manifest_dir, exist_ok=True)

    for layer in [manifest["config"], *manifest["layers"]]:
        digest = layer["digest"]
        blob_path = os.path.join(blobs_dir, digest.replace(":", "-"))
        if os.path.exists(blob_path) and os.path.getsize(blob_path) == layer["size"]:
            continue
        hasher = hashlib.sha256()
        with session.get(
            f"https://huggingface.co/v2/{repo}/blobs/{digest}",
            headers=headers,
            stream=True,
            timeout=3600,
        ) as blob_response:
            blob_response.raise_for_status()
            with open(blob_path + ".partial", "wb") as f:
                for chunk in blob_response.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
                    hasher.update(chunk)
        if f"sha256:{hasher.hexdigest()}" != digest:
            os.remove(blob_path + ".partial")
            raise ValueError(f"Digest mismatch downloading blob {digest} for {model}")
        os.replace(blob_path + ".partial", blob_path)

    with open(os.path.join(manifest_dir, tag), "w") as f:
        json.dump(manifest, f)


def ensure_model(model):
    local = get_local_models()
    if model in local or f"{model}:latest" in local:
        return
    if HF_TOKEN and model.startswith(("hf.co/", "huggingface.co/")):
        pull_hf_model_with_token(model)
        return
    response = session.post(
        f"{OLLAMA_BASE_URL}/api/pull",
        json={"model": model, "stream": False},
        timeout=3600,
    )
    response.raise_for_status()


# ---------------------------------------------------------------------------
# RunPod OpenAI passthrough (platform route .../openai/v1/*)
# ---------------------------------------------------------------------------

def _chat_chunk(completion_id, model, delta, finish_reason=None, usage=None):
    chunk = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }
        ],
    }
    if usage:
        chunk["usage"] = usage
    return chunk


def _ollama_message_to_openai(message):
    openai_message = {"role": message.get("role", "assistant")}
    if message.get("content"):
        openai_message["content"] = message["content"]
    if message.get("tool_calls"):
        openai_message["content"] = openai_message.get("content", "")
        openai_message["tool_calls"] = [
            {
                "id": f"call_{index}",
                "type": "function",
                "function": {
                    "name": call.get("function", {}).get("name", ""),
                    "arguments": call.get("function", {}).get("arguments", "{}"),
                },
            }
            for index, call in enumerate(message["tool_calls"])
        ]
    return openai_message


def _finish_reason(done_reason, message):
    if message.get("tool_calls"):
        return "tool_calls"
    if done_reason == "length":
        return "length"
    return "stop"


def _openai_chat_response(ollama_response):
    """Convert an ollama /api/chat response to an OpenAI chat.completion."""
    message = ollama_response.get("message", {})
    done_reason = ollama_response.get("done_reason", "stop")
    prompt_tokens = ollama_response.get("prompt_eval_count", 0) or 0
    completion_tokens = ollama_response.get("eval_count", 0) or 0
    return {
        "id": f"chatcmpl-{int(time.time() * 1000) % 10**12}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": ollama_response.get("model", DEFAULT_MODEL),
        "choices": [
            {
                "index": 0,
                "message": _ollama_message_to_openai(message),
                "finish_reason": _finish_reason(done_reason, message),
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def _openai_completion_response(ollama_response):
    """Convert an ollama /api/generate response to an OpenAI text completion."""
    prompt_tokens = ollama_response.get("prompt_eval_count", 0) or 0
    completion_tokens = ollama_response.get("eval_count", 0) or 0
    return {
        "id": f"cmpl-{int(time.time() * 1000) % 10**12}",
        "object": "text_completion",
        "created": int(time.time()),
        "model": ollama_response.get("model", DEFAULT_MODEL),
        "choices": [
            {
                "index": 0,
                "text": ollama_response.get("response", ""),
                "finish_reason": "length"
                if ollama_response.get("done_reason") == "length"
                else "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def _to_ollama_chat_payload(openai_input):
    payload = {
        "model": openai_input.get("model") or DEFAULT_MODEL,
        "messages": openai_input.get("messages", []),
    }
    options = {"num_ctx": NUM_CTX}
    for source, destination in (
        ("max_tokens", "num_predict"),
        ("max_completion_tokens", "num_predict"),
        ("temperature", "temperature"),
        ("top_p", "top_p"),
        ("frequency_penalty", "frequency_penalty"),
        ("presence_penalty", "presence_penalty"),
        ("seed", "seed"),
    ):
        if openai_input.get(source) is not None:
            options[destination] = openai_input[source]
    if openai_input.get("stop"):
        options["stop"] = openai_input["stop"]
    payload["options"] = options
    if openai_input.get("tools"):
        payload["tools"] = openai_input["tools"]
    if openai_input.get("tool_choice") is not None:
        payload["tool_choice"] = openai_input["tool_choice"]
    response_format = openai_input.get("response_format")
    if response_format and response_format.get("type") == "json_object":
        payload["format"] = "json"
    payload["stream"] = bool(openai_input.get("stream"))
    model_id = openai_input.get("model") or ""
    if "Qwen3" in model_id or "RootMonsteR" in model_id:
        # Qwen3 thinking burns the output budget before replying and returns
        # empty content in tool loops; disable it for the Hermes endpoint.
        payload["think"] = False
    return payload


def _passthrough_openai(job_input):
    """Serve a RunPod OpenAI-passthrough job.

    The platform proxy turns `POST .../openai/v1/chat/completions` into a job
    `{"input": {"openai_route": "/v1/chat/completions", "openai_input": {...}}}`
    and a bare `GET .../openai/v1/models` into
    `{"input": {"openai_route": "/v1/models"}}`.

    Chat and completion routes are translated to ollama's native /api/chat and
    /api/generate (options.num_ctx is honoured there, unlike the /v1 layer);
    everything else (models, embeddings) is forwarded unchanged.
    """
    route = job_input.get("openai_route")
    openai_input = job_input.get("openai_input")
    if openai_input is None:
        openai_input = {}

    method = (job_input.get("method") or ("POST" if openai_input else "GET")).upper()
    if isinstance(openai_input, dict) and not openai_input.get("model"):
        openai_input = dict(openai_input)
        openai_input["model"] = DEFAULT_MODEL

    if route in ("/v1/chat/completions", "/v1/completions"):
        chat = route == "/v1/chat/completions"
        model = openai_input.get("model") or DEFAULT_MODEL
        try:
            ensure_model(model)
        except (requests.RequestException, ValueError) as err:
            yield {"error": f"Failed to pull model '{model}': {err}"}
            return

        if chat:
            payload = _to_ollama_chat_payload(openai_input)
        else:
            options = {"num_ctx": NUM_CTX}
            if openai_input.get("max_tokens") is not None:
                options["num_predict"] = openai_input["max_tokens"]
            for key in ("temperature", "top_p", "seed"):
                if openai_input.get(key) is not None:
                    options[key] = openai_input[key]
            payload = {
                "model": model,
                "prompt": openai_input.get("prompt", ""),
                "options": options,
                "stream": bool(openai_input.get("stream")),
            }
        native_endpoint = (
            f"{OLLAMA_BASE_URL}/api/chat" if chat else f"{OLLAMA_BASE_URL}/api/generate"
        )

        completion_id = f"chatcmpl-{os.urandom(8).hex()}"
        try:
            if payload.get("stream"):
                response = session.post(
                    native_endpoint, json=payload, stream=True, timeout=3600
                )
                if response.status_code == 400 and payload.get("tools"):
                    # Same tool-strip as the non-stream path, but a retry has
                    # to happen before the first byte (mid-stream there's no
                    # way to recover), so on stream a 400 with tools = retry
                    # once without tools; models that support tools keep them.
                    response.close()
                    stripped = {
                        key: value
                        for key, value in payload.items()
                        if key not in ("tools", "tool_choice")
                    }
                    response = session.post(
                        native_endpoint, json=stripped, stream=True, timeout=3600
                    )
                try:
                    response.raise_for_status()
                    usage = None
                    done_reason = "stop"
                    for raw_line in response.iter_lines():
                        if not raw_line:
                            continue
                        try:
                            event = json.loads(raw_line)
                        except ValueError:
                            continue
                        if event.get("done"):
                            usage = {
                                "prompt_tokens": event.get("prompt_eval_count", 0) or 0,
                                "completion_tokens": event.get("eval_count", 0) or 0,
                                "total_tokens": (
                                    (event.get("prompt_eval_count", 0) or 0)
                                    + (event.get("eval_count", 0) or 0)
                                ),
                            }
                            done_reason = event.get("done_reason") or "stop"
                            break
                        delta = {}
                        if chat:
                            content = event.get("message", {}).get("content", "")
                            if content:
                                delta = {"content": content}
                        else:
                            content = event.get("response", "")
                            if content:
                                delta = {"content": content}
                        if not delta:
                            continue
                        yield (
                            "data: "
                            + json.dumps(_chat_chunk(completion_id, model, delta))
                            + "\n\n"
                        )
                    yield (
                        "data: "
                        + json.dumps(
                            _chat_chunk(
                                completion_id,
                                model,
                                {},
                                finish_reason=(
                                    "length" if done_reason == "length" else "stop"
                                ),
                                usage=usage,
                            )
                        )
                        + "\n\n"
                    )
                    yield "data: [DONE]\n\n"
                finally:
                    response.close()
            else:
                response = session.post(native_endpoint, json=payload, timeout=3600)
                if response.status_code == 400 and payload.get("tools"):
                    # Models without a tool-capable chat template (common for
                    # GGUF conversions) make ollama reject tool-carrying
                    # requests; retry once without tools so plain chat works.
                    stripped = {
                        key: value
                        for key, value in payload.items()
                        if key not in ("tools", "tool_choice")
                    }
                    response = session.post(native_endpoint, json=stripped, timeout=3600)
                if not response.ok:
                    yield {
                        "error": (
                            f"Ollama request failed ({route}): {response.status_code} "
                            f"detail: {response.text[:400]}"
                        )
                    }
                    return
                ollama_response = response.json()
                if chat:
                    yield _openai_chat_response(ollama_response)
                else:
                    yield _openai_completion_response(ollama_response)
        except requests.RequestException as err:
            yield {"error": f"Ollama request failed ({route}): {err}"}
        return

    # Everything else (models, embeddings, ...) forwards to ollama's own
    # OpenAI-compatible routes unchanged.
    url = f"{OLLAMA_BASE_URL}{route}"
    body = None if method == "GET" else openai_input
    try:
        response = session.request(method, url, json=body, timeout=3600)
        if not response.ok:
            yield {
                "error": (
                    f"Ollama request failed ({route}): {response.status_code} "
                    f"detail: {response.text[:400]}"
                )
            }
            return
        yield response.json()
    except requests.RequestException as err:
        yield {"error": f"Ollama request failed ({route}): {err}"}


def handler(job):
    job_input = job.get("input") or {}

    if job_input.get("openai_route"):
        yield from _passthrough_openai(job_input)
        return

    model = job_input.get("model") or DEFAULT_MODEL
    if not model:
        yield {
            "error": (
                "No model specified. Set the OLLAMA_MODEL environment variable "
                "on the endpoint or pass 'model' in the request input, e.g. "
                "'hf.co/prism-ml/Bonsai-27B-gguf:Q1_0' or 'llama3.2:3b'."
            )
        }
        return

    messages = job_input.get("messages")
    prompt = job_input.get("prompt")
    if not messages and not prompt:
        yield {"error": "Provide either 'messages' (chat) or 'prompt' (completion) in input."}
        return

    try:
        ensure_model(model)
    except (requests.RequestException, ValueError) as err:
        yield {"error": f"Failed to pull model '{model}': {err}"}
        return

    if messages:
        endpoint = f"{OLLAMA_BASE_URL}/api/chat"
        payload = {"model": model, "messages": messages}
    else:
        endpoint = f"{OLLAMA_BASE_URL}/api/generate"
        payload = {"model": model, "prompt": prompt}

    for key in ("options", "format", "keep_alive", "tools", "system", "template"):
        if key in job_input:
            payload[key] = job_input[key]

    stream = bool(job_input.get("stream", False))
    payload["stream"] = stream

    try:
        if stream:
            with session.post(endpoint, json=payload, stream=True, timeout=3600) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line:
                        continue
                    yield line.decode("utf-8")
        else:
            response = session.post(endpoint, json=payload, timeout=3600)
            response.raise_for_status()
            yield response.json()
    except requests.RequestException as err:
        yield {"error": f"Ollama request failed: {err}"}


if __name__ == "__main__":
    runpod.serverless.start(
        {
            "handler": handler,
            "return_aggregate_stream": True,
        }
    )
