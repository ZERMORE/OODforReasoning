#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
base="${DATA_ROOT:-/mnt/data/wxh/wdl}/results/OODmethod"
export READOUT_ROOT="${P1_ROOT:-$base/readout-fisher-math-p1-v1}"
export MIN_LEVEL=1 READOUT_TASK=math PYTHONUNBUFFERED=1
export READOUT_SOURCE="$base/full-math-fisher-v1/qwen3-math"
export READOUT_QUESTIONS="${DATA_ROOT:-/mnt/data/wxh/wdl}/datasets/full-math-fisher-v1/math"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$READOUT_ROOT"
exec 8>"$READOUT_ROOT/p1.lock"
flock -n 8 || { echo 'P1 already running'; exit 1; }
case "${1:-}" in
  smoke|full)
    for f in "$READOUT_SOURCE/manifest.json" "$READOUT_QUESTIONS/questions.json"; do
      [[ -s "$f" ]] || { echo "Missing input: $f"; exit 1; }
    done
    bash scripts/run_readout_fisher.sh "$1"
    if [[ "$1" == smoke ]]; then
      exec python -m geom_diagnostics.readout_p1 "$READOUT_ROOT/smoke" --bootstrap 20
    fi ;;
  analyze) ;;
  *) echo 'Usage: bash scripts/run_readout_p1.sh smoke|full|analyze'; exit 2 ;;
esac
exec python -m geom_diagnostics.readout_p1 "$READOUT_ROOT/full" \
  --pilot "${P1_PILOT:-$base/readout-fisher-math-v1/pilot}" --bootstrap "${P1_BOOTSTRAP:-2000}"
