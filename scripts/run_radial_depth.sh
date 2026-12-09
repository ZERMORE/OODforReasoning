#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

data="${DATA_ROOT:-/mnt/data/wxh/wdl}"
phase="${1:-help}"
root="${RADIAL_DEPTH_ROOT:-$data/results/OODmethod/radial-depth-v1}"
case "$phase" in
  smoke)
    output="$root/smoke"
    fit="${SMOKE_FIT:-4}"
    test="${SMOKE_TEST:-4}"
    ;;
  pilot|analyze)
    output="$root/pilot"
    fit="${FIT_LIMIT:-240}"
    test="${TEST_LIMIT:-360}"
    ;;
  *)
    echo "Usage: bash scripts/run_radial_depth.sh {smoke|pilot|analyze}" >&2
    exit 2
    ;;
esac

export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1
mkdir -p "$root"
exec 9>"$output.lock"
flock -n 9 || { echo "Output already in use: $output" >&2; exit 1; }
if [[ "$phase" != analyze ]]; then
  checkpoint="${QWEN25_MODEL_PATH:-$data/models/Qwen2.5-7B-Instruct/a09a35458c702b33eeacc393d103063234e8bc28}"
  source="${RADIAL_SOURCE:-$data/results/OODmethod/full-math-fisher-v1/qwen25-math}"
  questions="${RADIAL_QUESTIONS:-$data/datasets/full-math-fisher-v1/math}"
  python -m geom_diagnostics.radial_depth replay --source "$source" --questions "$questions" \
    --model "$checkpoint" --output "$output" --fit "$fit" --test "$test" \
    --chunk "${REPLAY_CHUNK:-64}" --seed "${RADIAL_SEED:-42}"
fi
if [[ "$phase" == smoke ]]; then
  exec python -m geom_diagnostics.radial_depth analyze --output "$output" --audit-only
fi
exec python -m geom_diagnostics.radial_depth analyze --output "$output" --draws "${BOOTSTRAP:-1000}"
