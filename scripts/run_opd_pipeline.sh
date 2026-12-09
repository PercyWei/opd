#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
mode=${1:-lora}
case "$mode" in
  lora) profile=lora; suffix=/merged ;;
  full) profile=full; suffix= ;;
  pg-rkl-lora) profile=pg_rkl_lora; suffix=/merged ;;
  *) printf 'Usage: %s [lora|full|pg-rkl-lora]\n' "$0" >&2; exit 2 ;;
esac
run_dir=${OPD_RUN_DIR:-outputs/opd_$profile}
train=(python -m opd_math.cli)
if [[ -n ${OPD_ACCELERATE_CONFIG:-} ]]; then
  train=(accelerate launch --config_file "$OPD_ACCELERATE_CONFIG" --module opd_math.cli)
fi

"${train[@]}" opd --config "configs/opd_qwen3_4b_$profile.yaml" --output-dir "$run_dir/train"
python -m opd_math.cli eval --config configs/eval_math500.yaml \
  --model "$run_dir/train$suffix" --output-dir "$run_dir/eval"
