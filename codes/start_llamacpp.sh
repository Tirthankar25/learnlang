#!/usr/bin/env bash
# Serves the tutor LLM with llama.cpp's llama-server on 127.0.0.1:8001 (OpenAI-compatible API),
# as an alternative to start_vllm.sh. run_all.sh uses it when LELA_LLM_BACKEND=llamacpp.
#
# Default model: Qwen 3.5 9B, GGUF Q4_K_M (unsloth/Qwen3.5-9B-GGUF, ~5.7 GB file).
# Why llama.cpp and not vLLM for this model on an RTX 2080 Ti (Turing, 11 GB, no bfloat16):
#   - the 4-bit GGUF is about the size of the current Llama AWQ weights, so ASR + TTS still fit;
#   - llama.cpp's CUDA kernels support Turing well; vLLM's Qwen 3.5 path targets newer GPUs.
#   - Only 8 of Qwen 3.5's 32 layers use normal attention, so the KV cache stays small.
# On a bigger GPU (A100 etc.) go back to vLLM with the full bf16 model instead (see start_vllm.sh).
#
# One-time setup on the GPU machine (see the steps printed below if something is missing):
#   1. Build llama.cpp with CUDA (Turing = compute 7.5):
#        git clone https://github.com/ggml-org/llama.cpp ~/llama.cpp
#        cmake -S ~/llama.cpp -B ~/llama.cpp/build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DBUILD_SHARED_LIBS=OFF
#        cmake --build ~/llama.cpp/build --config Release -j --target llama-server
#   2. Download the model into LeLa's models/ folder (text only; the vision mmproj file is not needed):
#        hf download unsloth/Qwen3.5-9B-GGUF Qwen3.5-9B-Q4_K_M.gguf --local-dir models/qwen3.5-9b-gguf
#
# Environment:
#   LELA_LLAMA_SERVER  path to llama-server (default: on PATH, else ~/llama.cpp/build/bin/llama-server)
#   LELA_GGUF          the .gguf file      (default models/qwen3.5-9b-gguf/Qwen3.5-9B-Q4_K_M.gguf)
#   LELA_LLM_MODEL     name the server answers to; app.py sends the same name (run_all.sh sets both)
#   LELA_LLM_CTX       context per learner (default 3072, same as vLLM's --max-model-len)
#   LELA_LLM_PARALLEL  learners served at once (default 4, same as vLLM's --max-num-seqs)
set -euo pipefail
cd "$(dirname "$0")"

SERVER="${LELA_LLAMA_SERVER:-$(command -v llama-server || echo "$HOME/llama.cpp/build/bin/llama-server")}"
GGUF="${LELA_GGUF:-models/qwen3.5-9b-gguf/Qwen3.5-9B-Q4_K_M.gguf}"
ALIAS="${LELA_LLM_MODEL:-qwen3.5-9b-q4_k_m}"
CTX="${LELA_LLM_CTX:-3072}"
PARALLEL="${LELA_LLM_PARALLEL:-4}"

if [ ! -x "$SERVER" ]; then
    echo "llama-server not found at $SERVER. Build it (see the top of start_llamacpp.sh) or set LELA_LLAMA_SERVER."; exit 1
fi
if [ ! -f "$GGUF" ]; then
    echo "Model file $GGUF not found. Download it with:"
    echo "  hf download unsloth/Qwen3.5-9B-GGUF Qwen3.5-9B-Q4_K_M.gguf --local-dir models/qwen3.5-9b-gguf"
    exit 1
fi

# -ngl 99: every layer on the GPU.  -c is the total context, split evenly over --parallel slots.
# --jinja + enable_thinking=false: Qwen 3.5 must not write <think> text before LeLa's JSON.
# response_format json_schema from app.py / conversation.py is turned into a grammar by llama-server.
# 127.0.0.1 only: app.py is the only client (same as start_vllm.sh).
exec "$SERVER" \
    -m "$GGUF" \
    --alias "$ALIAS" \
    --host 127.0.0.1 \
    --port 8001 \
    -ngl 99 \
    -c "$((CTX * PARALLEL))" \
    --parallel "$PARALLEL" \
    --jinja \
    --chat-template-kwargs '{"enable_thinking":false}'
