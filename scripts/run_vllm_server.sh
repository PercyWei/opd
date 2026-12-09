#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  printf 'Usage: %s {rollout|teacher} MODEL [SERVER_ARGS...]\n' "$0" >&2
  exit 2
fi
role=$1
model=$2
shift 2

case "$role" in
  rollout) exec trl vllm-serve --model "$model" --host 127.0.0.1 --port 8000 "$@" ;;
  teacher) exec vllm serve "$model" --host 127.0.0.1 --port 8001 --logprobs-mode raw_logprobs "$@" ;;
  *) printf 'Unknown vLLM server role: %s\n' "$role" >&2; exit 2 ;;
esac
