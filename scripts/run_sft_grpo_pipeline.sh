#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
mode=${1:-lora}
case "$mode" in
  lora) suffix=/merged ;;
  full) suffix= ;;
  *) printf 'Usage: %s [lora|full]\n' "$0" >&2; exit 2 ;;
esac
run_dir=${OPD_RUN_DIR:-outputs/sft_grpo_$mode}
train=(python -m opd_math.cli)
if [[ -n ${OPD_ACCELERATE_CONFIG:-} ]]; then
  train=(accelerate launch --config_file "$OPD_ACCELERATE_CONFIG" --module opd_math.cli)
fi

"${train[@]}" sft --config "configs/sft_qwen3_4b_$mode.yaml" --output-dir "$run_dir/sft"
"${train[@]}" grpo --config "configs/grpo_qwen3_4b_$mode.yaml" \
  --model "$run_dir/sft$suffix" --output-dir "$run_dir/grpo"
python -m opd_math.cli eval --config configs/eval_math500.yaml \
  --model "$run_dir/grpo$suffix" --output-dir "$run_dir/eval"
