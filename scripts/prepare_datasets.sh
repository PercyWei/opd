#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

datasets=(math-lighteval math-500 omni-math aime-2024 aime-2025 deepscaler-preview)
source_name=ms
force=0
selected=()

usage() {
  cat <<'EOF'
Usage: scripts/prepare_datasets.sh [--source ms|hf] [--force] [DATASET ...]
       scripts/prepare_datasets.sh --list | --help

Download to data/raw and rebuild relative links under data/benchmarks.
Defaults to ModelScope (ms) and all datasets. Use hf for Hugging Face.
--force  Download even if the raw files are present.
--list   List dataset names.
EOF
}

while (( $# )); do
  case "$1" in
    --help|-h) usage; exit 0 ;;
    --list) printf '%s\n' "${datasets[@]}"; exit 0 ;;
    --source)
      case "${2:-}" in
        ms|hf) source_name=$2; shift ;;
        *) printf 'Expected --source ms|hf\n' >&2; exit 2 ;;
      esac ;;
    --force) force=1 ;;
    *)
      if [[ "$1" == *" "* || " ${datasets[*]} " != *" $1 "* ]]; then
        printf 'Unknown dataset or option: %s\n' "$1" >&2
        exit 2
      fi
      selected+=("$1") ;;
  esac
  shift
done
if (( ! ${#selected[@]} )); then selected=("${datasets[@]}"); fi

download_args=(--repo-type dataset)
if [[ $source_name == ms ]]; then
  cli=(modelscope)
  if ! command -v modelscope >/dev/null; then cli=(uvx --from modelscope modelscope); fi
  if (( force )); then download_args+=(--force); fi
else
  cli=(hf)
  if ! command -v hf >/dev/null; then cli=(uv run hf); fi
  download_args+=(--quiet)
  if (( force )); then download_args+=(--force-download); fi
fi

raw_ready() {
  local file
  if [[ $name == aime-2024 && ! -f $raw/aime_2024_problems.parquet &&
        -f $raw/data/train-00000-of-00001.parquet ]]; then
    files=(data/train-00000-of-00001.parquet)
  fi
  for file in "${files[@]}"; do
    [[ -f "$raw/$file" ]] || return 1
  done
}

for name in "${selected[@]}"; do
  raw=data/raw/$name
  case "$name" in
    math-lighteval)
      ms=AI-ModelScope/MATH-lighteval
      hf=DigitalLearningGmbH/MATH-lighteval
      files=(data/train-00000-of-00001.parquet) ;;
    math-500)
      ms=AI-ModelScope/MATH-500
      hf=HuggingFaceH4/MATH-500
      files=(test.jsonl) ;;
    omni-math)
      ms=AI-ModelScope/Omni-MATH
      hf=KbsdJames/Omni-MATH
      files=(test.jsonl) ;;
    aime-2024)
      ms=AI-ModelScope/aime_2024
      hf=HuggingFaceH4/aime_2024
      files=(aime_2024_problems.parquet) ;;
    aime-2025)
      ms=opencompass/AIME2025
      hf=opencompass/AIME2025
      files=(aime2025-I.jsonl aime2025-II.jsonl) ;;
    deepscaler-preview)
      ms=AI-ModelScope/DeepScaleR-Preview-Dataset
      hf=agentica-org/DeepScaleR-Preview-Dataset
      files=(deepscaler.json) ;;
  esac

  if (( ! force )) && raw_ready; then
    printf 'skip %s\n' "$raw"
  else
    mkdir -p "$raw"
    printf 'download %s/%s -> %s\n' "$source_name" "${!source_name}" "$raw"
    "${cli[@]}" download "${!source_name}" "${download_args[@]}" --local-dir "$raw"
    if ! raw_ready; then
      printf 'Incomplete dataset: %s (expected %s)\n' "$raw" "${files[*]}" >&2
      exit 1
    fi
  fi

  case "$name" in math-lighteval|deepscaler-preview) continue ;; esac
  mkdir -p "data/benchmarks/$name"
  if [[ $name == aime-2024 ]]; then
    # A restored snapshot can use the other upstream parquet layout.
    for link in data/benchmarks/aime-2024/{aime_2024_problems,train-00000-of-00001}.parquet; do
      if [[ -L $link && ! -e $link ]]; then unlink "$link"; fi
    done
  fi
  for file in "${files[@]}"; do
    link=data/benchmarks/$name/${file##*/}
    if [[ -e $link && ! -L $link ]]; then
      printf 'Refusing to overwrite %s\n' "$link" >&2
      exit 1
    fi
    ln -sfn "../../raw/$name/$file" "$link"
    [[ -f $link ]] || { printf 'Broken link: %s\n' "$link" >&2; exit 1; }
    printf 'link %s\n' "$link"
  done
done
printf 'ready datasets=%d elapsed=%ds\n' "${#selected[@]}" "$SECONDS"
