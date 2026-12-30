#!/bin/bash
set -e

echo "Starting Runpod Ollama worker..."

# Cache models on the network volume when one is attached, so warm workers
# and restarts skip the pull entirely.
if [ -d "/runpod-volume" ]; then
    export OLLAMA_MODELS="/runpod-volume/ollama/models"
    mkdir -p "$OLLAMA_MODELS"
    echo "Network volume detected — caching models at $OLLAMA_MODELS"
fi

ollama serve &

echo "Waiting for Ollama server to be ready..."
until curl -sf http://127.0.0.1:11434/api/version > /dev/null; do
    sleep 0.5
done
echo "Ollama server is ready"

if [ -n "$OLLAMA_MODEL" ]; then
    echo "Pulling model: $OLLAMA_MODEL"
    # ensure_model uses HF_TOKEN for gated hf.co models, ollama pull otherwise
    if /opt/venv/bin/python -c 'import os, handler; handler.ensure_model(os.environ["OLLAMA_MODEL"])'; then
        echo "Model pulled: $OLLAMA_MODEL"
    else
        echo "WARN: startup pull of $OLLAMA_MODEL failed — handler will retry on first request"
    fi

    # Re-register the model under its own name with a real default context.
    # Ollama's OpenAI-compat endpoint (0.32.x) ignores OLLAMA_CONTEXT_LENGTH
    # and defaults to num_ctx 2048, which rejects any large prompt; the model
    # default is the one knob the /v1 routes do honour.
    NUM_CTX="${OLLAMA_NUM_CTX:-16384}"
    if printf 'FROM %s\nPARAMETER num_ctx %s\nPARAMETER stop "<|im_end|>"\n' \
        "$OLLAMA_MODEL" "$NUM_CTX" > /tmp/Modelfile \
        && ollama create "$OLLAMA_MODEL" -f /tmp/Modelfile; then
        echo "Model re-registered with default num_ctx $NUM_CTX"
    else
        echo "WARN: could not re-register $OLLAMA_MODEL with num_ctx $NUM_CTX — /v1 stays at 2048"
    fi
fi

cd /
exec /opt/venv/bin/python -u /handler.py
