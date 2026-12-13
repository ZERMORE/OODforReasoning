#!/usr/bin/env bash
# Activate ood-qwen3 (Qwen3) or ood-repro (Qwen2.5) first.
set -euo pipefail
cd "$(dirname "$0")/.."
action="${1:-help}"
model="${2:-qwen3}"
task="${3:-math}"
data="${DATA_ROOT:-/mnt/data/wxh/wdl}"
results="$data/results/OODmethod"
source_dir="${FULL_FISHER_ROOT:-$results/full-math-fisher-v1}/$model-$task"
root="${SUBSPACE_ROOT:-$results/fisher-subspace-v1}/$model-$task"
case "$model/$task" in
    qwen3/math|qwen3/omni) arch=qwen3; checkpoint="${QWEN3_MODEL_PATH:-}" ;;
    qwen25/math) arch=qwen2; checkpoint="${QWEN25_MODEL_PATH:-}" ;;
    *) echo "Supported: qwen3 math | qwen25 math | qwen3 omni" >&2; exit 2 ;;
esac
case "$action" in
    plan) phase=pilot ;;
    cached|full|smoke|pilot|test) phase="$action" ;;
    analyze) phase="${4:-pilot}"; [[ "$phase" != cached ]] || exit 2 ;;
    *) echo "Usage: bash scripts/run_fisher_subspace.sh {plan|smoke|pilot|full|test|cached|analyze} [qwen3|qwen25] [math|omni] [phase-for-analyze]" >&2; exit 2 ;;
esac
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
args=()
case "$phase" in
    smoke) args+=(--count "${SMOKE_LIMIT:-12}") ;;
    pilot) args+=(--count "${PILOT_SIZE:-600}") ;;
    test|full|cached) ;;
    *) echo "Invalid phase: $phase" >&2; exit 2 ;;
esac
mkdir -p "$root"
out="$root/$phase"
exec 9>"$out.lock"
flock -n 9 || { echo "Already running: $out" >&2; exit 1; }
echo "FisherSubspace: $action $model $task -> $out"
if [[ "$action" == cached ]]; then
    exec python -u -m geom_diagnostics.subspace_cached --source "$source_dir" --output "$root/cached" \
        --pilot-size "${PILOT_SIZE:-600}" --seed "${SEED:-42}"
fi
if [[ "$phase" == full ]]; then
    if [[ "$action" != analyze ]]; then
        [[ -f "$source_dir/manifest.json" ]] || { echo "Missing: $source_dir/manifest.json" >&2; exit 1; }
        [[ -z "$checkpoint" ]] || args+=(--model "$checkpoint")
        [[ "${SAVE_HIDDEN:-0}" != 1 ]] || args+=(--save-hidden)
        # Acquire the shard locks too. Never schedule the same question twice.
        for part in pilot remaining test; do
            exec {fd}>"$root/$part.lock"
            flock -n "$fd" || { echo "Already running: $root/$part" >&2; exit 1; }
            part_args=()
            if [[ "$part" == pilot ]]; then part_args+=(--count "${PILOT_SIZE:-600}"); fi
            python -u -m geom_diagnostics.subspace_plan replay --source "$source_dir" \
                --output "$root/$part" --phase "$part" --arch "$arch" --task "$task" \
                --chunk "${CHUNK:-64}" --random-seeds "${RANDOM_SEEDS:-5}" --seed "${SEED:-42}" \
                "${args[@]}" "${part_args[@]}"
        done
    fi
    exec python -u -m geom_diagnostics.subspace_analysis --root "$root" --full --bootstrap "${BOOTSTRAP:-2000}"
fi
if [[ "$action" != analyze ]]; then
    [[ -f "$source_dir/manifest.json" ]] || { echo "Missing: $source_dir/manifest.json" >&2; exit 1; }
    [[ -z "$checkpoint" ]] || args+=(--model "$checkpoint")
    [[ "${SAVE_HIDDEN:-0}" != 1 ]] || args+=(--save-hidden)
    stage=replay
    if [[ "$action" == plan ]]; then stage=plan; fi
    python -u -m geom_diagnostics.subspace_plan "$stage" --source "$source_dir" \
        --output "$out" --phase "$phase" --arch "$arch" --task "$task" \
        --chunk "${CHUNK:-64}" --random-seeds "${RANDOM_SEEDS:-5}" --seed "${SEED:-42}" "${args[@]}"
    [[ "$action" != plan ]] || exit 0
fi
python -u -m geom_diagnostics.subspace_analysis --root "$out" --bootstrap "${BOOTSTRAP:-2000}"
echo "Analysis complete: $out/analysis/report.json"
