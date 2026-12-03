#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
phase="${1:-help}"
task="${2:-gsm8k}"
data="${DATA_ROOT:-/mnt/data/wxh/wdl}"
results="$data/results/OODmethod"
g1="${QWEN3_G1_ROOT:-$results/geom-diagnostics-v1-fixed}"
root="${QWEN3_FISHER_ROOT:-$results/qwen3-fisher-v1}"
case "$task" in
  gsm8k) source="$results/qwen25-paper-v4-matched/main/qwen_gsm8k" ;;
  math) source="$results/evidence-math-half-v1/math/test-raw" ;;
  *) echo 'Dataset must be gsm8k or math' >&2; exit 2 ;;
esac
dest="$root/$task"
limit=()
lock="$task"
case "$phase" in
  smoke) dest="$root/smoke/$task"; limit=(--limit "${SMOKE_LIMIT:-4}"); lock="smoke-$task" ;;
  generate|analyze|all) ;;
  *) echo 'Usage: bash scripts/run_qwen3_fisher.sh {smoke|generate|analyze|all} {gsm8k|math}' >&2; exit 2 ;;
esac
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1
mkdir -p "$root/.locks"
exec 9>"$root/.locks/$lock.lock"
flock -n 9 || { echo "Output already in use: $dest" >&2; exit 1; }
common=(--task "$task" --source "${QWEN3_SOURCE:-$source}" --baseline "$g1/$task" --output "$dest")
generate() {
  : "${QWEN3_MODEL_PATH:?Point QWEN3_MODEL_PATH at the local Qwen/Qwen3-8B snapshot}"
  python -u -m geom_diagnostics.model_transfer generate "${common[@]}" \
    --model "$QWEN3_MODEL_PATH" --device "${DEVICE:-cuda}" "${limit[@]}"
}
analyze() {
  python -u -m geom_diagnostics.model_transfer analyze "${common[@]}" --bootstrap "${BOOTSTRAP:-1000}"
}
case "$phase" in
  smoke|generate) generate ;;
  analyze) analyze ;;
  all) generate; analyze ;;
esac

