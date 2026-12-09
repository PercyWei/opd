#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec python -m opd_math.cli compare \
  --left "${1:-outputs/sft_grpo_lora/eval}" \
  --right "${2:-outputs/opd_lora/eval}" \
  --output-dir "${3:-outputs/compare}"
