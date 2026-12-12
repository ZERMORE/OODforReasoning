#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

data="${DATA_ROOT:-/mnt/data/wxh/wdl}"
root="${FISHER_PROJECTION_PATH_ROOT:-$data/results/OODmethod/fisher-projection-path-v1}"
source="${FISHER_MATH_SOURCE:-$data/results/OODmethod/full-math-fisher-v1/qwen3-math}"
phase="${1:-help}"
limits=()
case "$phase" in
  smoke) name=smoke; limits=(--limit 12) ;;
  pilot) name=pilot; limits=(--limit "${FISHER_PILOT_LIMIT:-240}") ;;
  full) name=full ;;
  analyze)
    name="${2:-full}"
    case "$name" in
      smoke|pilot|full) ;;
      *) echo 'Use analyze smoke, analyze pilot or analyze full' >&2; exit 2 ;;
    esac ;;
  *) echo 'Usage: bash scripts/run_fisher_projection_path.sh {smoke|pilot|full|analyze [smoke|pilot|full]}' >&2; exit 2 ;;
esac
out="$root/$name"
mkdir -p "$root"
exec 9>"$out.lock"
flock -n 9 || { echo "Output already in use: $out" >&2; exit 1; }
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1
if [[ "$phase" != analyze ]]; then
  model=()
  if [[ -n "${QWEN3_MODEL_PATH:-}" ]]; then model=(--model "$QWEN3_MODEL_PATH"); fi
  python -m geom_diagnostics.fisher_projection_path replay --source "$source" \
    --output "$out" --chunk "${FISHER_REPLAY_CHUNK:-64}" "${limits[@]}" "${model[@]}"
fi
flags=()
if [[ "$name" == smoke ]]; then flags=(--audit-only); fi
exec python -m geom_diagnostics.fisher_projection_path analyze --output "$out" \
  --bootstrap "${BOOTSTRAP:-1000}" "${flags[@]}"
