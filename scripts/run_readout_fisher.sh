#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

data="${DATA_ROOT:-/mnt/data/wxh/wdl}"
task="${READOUT_TASK:-omni}"
case "$task" in
  omni) default_root="$data/results/OODmethod/readout-fisher-v1" ;;
  math) default_root="$data/results/OODmethod/readout-fisher-math-v1" ;;
  *) echo 'READOUT_TASK must be omni or math' >&2; exit 2 ;;
esac
root="${READOUT_ROOT:-$default_root}"
phase="${1:-help}"
case "$phase" in
  smoke) out="$root/smoke"; limits=(--fit-limit 4 --test-limit 8) ;;
  pilot) out="$root/pilot"; limits=(--fit-limit "${READOUT_FIT_LIMIT:-120}" --test-limit "${READOUT_TEST_LIMIT:-240}") ;;
  full) out="$root/full"; limits=() ;;
  analyze)
    case "${2:-pilot}" in
      smoke|pilot|full) out="$root/${2:-pilot}" ;;
      *) echo 'Use analyze smoke, analyze pilot or analyze full' >&2; exit 2 ;;
    esac
    ;;
  *) echo 'Usage: bash scripts/run_readout_fisher.sh {smoke|pilot|full|analyze [smoke|pilot|full]}' >&2; exit 2 ;;
esac

mkdir -p "$root"
exec 9>"$out.lock"
flock -n 9 || { echo "Output already in use: $out" >&2; exit 1; }
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1
if [[ "$phase" != analyze ]]; then
  source="${READOUT_SOURCE:-$data/results/OODmethod/full-math-fisher-v1/qwen3-$task}"
  questions="${READOUT_QUESTIONS:-$data/datasets/full-math-fisher-v1/$task}"
  model=()
  if [[ -n "${QWEN3_MODEL_PATH:-}" ]]; then
    model=(--model "$QWEN3_MODEL_PATH")
  fi
  python -m geom_diagnostics.readout_fisher_study replay --source "$source" --questions "$questions" \
    --output "$out" --chunk "${READOUT_CHUNK:-32}" --min-difficulty "${MIN_DIFFICULTY:-7}" \
    --min-level "${MIN_LEVEL:-4}" "${limits[@]}" "${model[@]}"
fi
flags=()
if [[ "$out" == "$root/smoke" ]]; then flags=(--audit-only); fi
exec python -m geom_diagnostics.readout_fisher_study analyze --output "$out" \
  --bootstrap "${BOOTSTRAP:-1000}" "${flags[@]}"
