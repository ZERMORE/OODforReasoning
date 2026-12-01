#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

phase="${1:-help}"
task="${2:-math}"
DATA_ROOT="${DATA_ROOT:-/mnt/data/wxh/wdl}"
results="$DATA_ROOT/results/OODmethod"
g1="${SPECTRUM_G1_ROOT:-$results/geom-diagnostics-v1-fixed}"
root="${SPECTRUM_ROOT:-$results/geom-spectrum-v1}"
kind=ood
case "$task" in
  math) source="$results/evidence-math-half-v1/math/test-raw" ;;
  gsm8k) source="$results/qwen25-paper-v4-matched/main/qwen_gsm8k" ;;
  step) source="$DATA_ROOT/results/StepCluster/qwen25-pilot-chat-v2"; kind=step ;;
  *) echo 'Dataset must be math, gsm8k, or step' >&2; exit 2 ;;
esac
dest="$root/$task"
args=()
case "$phase" in
  smoke) dest="$root/smoke/$task"; args+=(--limit "${SMOKE_LIMIT:-8}") ;;
  replay|analyze|all) ;;
  *) echo 'Usage: bash scripts/run_geom_spectrum.sh {smoke|replay|analyze|all} {math|gsm8k|step}' >&2; exit 2 ;;
esac
if [[ -n "${MODEL_PATH:-}" ]]; then args+=(--model "$MODEL_PATH"); fi
export HF_HOME="${HF_HOME:-$DATA_ROOT/cache/huggingface}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1
mkdir -p "$root/.locks"
lock_name="$task"
if [[ "$phase" == smoke ]]; then lock_name="smoke-$task"; fi
exec 9>"$root/.locks/$lock_name.lock"
flock -n 9 || { echo "Output already in use: $dest" >&2; exit 1; }

replay() {
  python -u -m geom_diagnostics.spectral_study replay --kind "$kind" \
    --source "${SPECTRUM_SOURCE:-$source}" --baseline "${SPECTRUM_BASELINE:-$g1/$task}" \
    --output "$dest" --device "${DEVICE:-cuda}" --batch-size "${SPECTRUM_BATCH:-32}" "${args[@]}"
}
analyze() {
  python -u -m geom_diagnostics.spectral_study analyze --output "$dest" --bootstrap "${BOOTSTRAP:-1000}"
}
case "$phase" in
  smoke|replay) replay ;;
  analyze) analyze ;;
  all) replay; analyze ;;
esac

