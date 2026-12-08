#!/usr/bin/env bash
# Start one vLLM server for an LLM judge.
#
# Usage: bash start_vllm.sh <32b|8b>
#   32b -> Qwen3-32B on port 8000
#   8b  -> Qwen3-8B  on port 8001
# Set GPU (default 0) to choose the device, and MODEL_DIR to use local weights.

set -e

case "${1:-}" in
  32b) PORT=8000; MODEL=Qwen/Qwen3-32B; NAME=qwen3-32b ;;
  8b)  PORT=8001; MODEL=Qwen/Qwen3-8B;  NAME=qwen3-8b ;;
  *)   echo "Usage: bash start_vllm.sh <32b|8b>" >&2; exit 1 ;;
esac

if [ -n "${MODEL_DIR:-}" ]; then MODEL="$MODEL_DIR"; fi

CUDA_VISIBLE_DEVICES=${GPU:-0} vllm serve "$MODEL" \
  --host 0.0.0.0 \
  --port "$PORT" \
  --served-model-name "$NAME" \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  --max-model-len 8192 \
  --dtype bfloat16 \
  --gpu-memory-utilization 0.90
