#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
phase="${1:-help}"
data="${DATA_ROOT:-/mnt/data/wxh/wdl}"
sample="${OMNI_DATA:-$data/datasets/omni-math-pilot-v1}"
dest="${OMNI_RESULT:-$data/results/OODmethod/qwen3-fisher-v1/omni-math-pilot-v2}"
export HF_HOME="${HF_HOME:-$data/cache/huggingface}" PYTHONUNBUFFERED=1
if [[ "$phase" == prepare ]]; then
  mkdir -p "$sample"
  exec 9>"$sample/.prepare.lock"
  flock -n 9 || { echo "Preparation already in progress" >&2; exit 1; }
  exec env -u HF_HUB_OFFLINE -u HF_DATASETS_OFFLINE python -m geom_diagnostics.omni_pilot prepare \
    --dataset "$sample" --size "${PILOT_SIZE:-100}"
fi
limit=()
case "$phase" in
  smoke) dest="$dest-smoke"; limit=(--limit "${SMOKE_LIMIT:-4}") ;;
  generate|analyze|all) ;;
  *) echo 'Usage: bash scripts/run_omni_fisher.sh {prepare|smoke|generate|analyze|all}' >&2; exit 2 ;;
esac
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
mkdir -p "$(dirname "$dest")"
exec 9>"$dest.lock"
flock -n 9 || { echo "Output already in use: $dest" >&2; exit 1; }
common=(--dataset "$sample" --output "$dest")
if [[ "$phase" != analyze ]]; then
  : "${QWEN3_MODEL_PATH:?Set QWEN3_MODEL_PATH to the local Qwen3-8B snapshot}"
  python -m geom_diagnostics.omni_pilot generate "${common[@]}" \
    --model "$QWEN3_MODEL_PATH" --max-tokens "${MAX_TOKENS:-4096}" --device "${DEVICE:-cuda}" "${limit[@]}"
fi
if [[ "$phase" == all || "$phase" == analyze ]]; then
  python -m geom_diagnostics.omni_pilot analyze "${common[@]}" --bootstrap "${BOOTSTRAP:-1000}"
fi

