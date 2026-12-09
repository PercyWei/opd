#!/usr/bin/env bash
set -euo pipefail

if [[ $# -gt 1 ]]; then
  printf '用法：bash prepare_cuda_wheels.sh [wheel目录]\n' >&2
  exit 2
fi

wheel_dir="${1:-$HOME/wheels}"
if [[ "$wheel_dir" != /* ]]; then
  wheel_dir="$PWD/$wheel_dir"
fi
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$project_root"
mkdir -p -- "$project_root/.wheels"

wheel_name='flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp311-cp311-linux_x86_64.whl'
wheel_url='https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3%2Bcu12torch2.8cxx11abiTRUE-cp311-cp311-linux_x86_64.whl'
target="$project_root/.wheels/$wheel_name"

if [[ -f "$target" ]]; then
  printf '已准备 wheel：%s\n' "$target"
else
  wheel="$wheel_dir/$wheel_name"
  if [[ ! -f "$wheel" ]]; then
    mkdir -p -- "$wheel_dir"
    partial_file="$wheel.part"
    trap 'rm -f -- "$partial_file"' EXIT
    printf '下载 wheel：%s\n' "$wheel_name"
    curl --fail --location --retry 3 --output "$partial_file" "$wheel_url"
    mv -- "$partial_file" "$wheel"
    trap - EXIT
  fi
  ln -sfn -- "$wheel" "$target"
  printf '准备本地 wheel：%s -> %s\n' "$target" "$wheel"
fi

printf 'wheel 已准备，可运行 uv sync。\n'
