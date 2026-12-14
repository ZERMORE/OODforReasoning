#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
phase="${1:-help}"
task="${2:-math}"
data="${DATA_ROOT:-/mnt/data/wxh/wdl}"
root="${FULL_FISHER_ROOT:-$data/results/OODmethod/full-math-fisher-v1}"
case "$task" in
  math|omni) ;;
  *) echo 'Dataset must be math or omni' >&2; exit 2 ;;
esac
sample="${FULL_FISHER_DATA:-$data/datasets/full-math-fisher-v1}/$task"
export HF_HOME="${HF_HOME:-$data/cache/huggingface}" PYTHONUNBUFFERED=1
common=(--task "$task" --dataset "$sample")
if [[ "$phase" == prepare ]]; then
  mkdir -p "$sample"
  exec 9>"$sample/.prepare.lock"
  flock -n 9 || { echo "Another preparation owns $sample" >&2; exit 1; }
  exec env -u HF_HUB_OFFLINE -u HF_DATASETS_OFFLINE \
    python -m geom_diagnostics.full_math_fisher prepare "${common[@]}" \
    --math-export "${MATH_DATA:-$data/datasets/hendrycks-math-v1}"
fi
model="${3:-qwen3}"
case "$task/$model" in
  math/qwen25) arch=qwen2; checkpoint="${QWEN25_MODEL_PATH:-}" ;;
  math/qwen3|omni/qwen3) arch=qwen3; checkpoint="${QWEN3_MODEL_PATH:-}" ;;
  math/llama31)
    arch=llama
    checkpoint="${LLAMA31_MODEL_PATH:-}"
    if [[ -z "$checkpoint" && -d "$data/models/Meta-Llama-3.1-8B-Instruct" ]]; then
      checkpoint="$data/models/Meta-Llama-3.1-8B-Instruct"
    fi
    ;;
  *) echo 'Supported runs: math qwen25, math qwen3, math llama31, omni qwen3' >&2; exit 2 ;;
esac
dest="$root/$model-$task"
limit=()
case "$phase" in
  smoke) dest="$dest-smoke"; limit=(--limit "${SMOKE_LIMIT:-4}") ;;
  generate|summarize) ;;
  *) echo 'Usage: bash scripts/run_full_math_fisher.sh {prepare|smoke|generate|summarize} {math|omni} [qwen3|qwen25|llama31]' >&2; exit 2 ;;
esac
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
mkdir -p "$root"
exec 9>"$dest.lock"
flock -n 9 || { echo "Output already in use: $dest" >&2; exit 1; }
if [[ "$phase" == summarize ]]; then
  exec python -m geom_diagnostics.full_math_fisher summarize "${common[@]}" --output "$dest"
fi
if [[ -z "$checkpoint" ]]; then
  echo "Set QWEN25_MODEL_PATH, QWEN3_MODEL_PATH, or LLAMA31_MODEL_PATH for $model" >&2
  exit 2
fi
exec python -m geom_diagnostics.full_math_fisher generate "${common[@]}" \
  --output "$dest" --model "$checkpoint" --model-type "$arch" \
  --max-tokens "${MAX_TOKENS:-8192}" --device "${DEVICE:-cuda}" "${limit[@]}"

