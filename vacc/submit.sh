#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

export PROFILE="${PROFILE:-full}" DATASET="${DATASET:-e001}" SPLIT=val
export FIT_CHUNK="${FIT_CHUNK:-4}" FIT_THREADS=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export DEVICE="${DEVICE:-cpu}" EVAL_PARTS="${EVAL_PARTS:-4}"
mkdir -p vacc/logs vacc/submissions

cpu_partition="${VACC_CPU_PARTITION:-short}"
fit_partition="$cpu_partition"
resources=()
if [[ "$DEVICE" == cuda ]]; then
  fit_partition=nvgpu
  resources=(--gres=gpu:1)
  EVAL_PARTS=1
fi
local_options=()
if [[ -n "${VACC_ACCOUNT:-}" ]]; then local_options=(--account="$VACC_ACCOUNT"); fi
submit() {
  sbatch --parsable --chdir="$PWD" --export=ALL \
    --output="$PWD/vacc/logs/%x-%A_%a.log" "${local_options[@]}" "$@"
}

prep=$(submit --wait --job-name=lstm-prep --partition="$cpu_partition" --cpus-per-task=1 \
              --mem=3G --time=00:20:00 vacc/task.sh prepare)
prep="${prep%%;*}"
suffix=""
if [[ "${GRID:-}" == factorial ]]; then suffix=-factorial; fi
manifest="e_design/output/$DATASET-$PROFILE$suffix.csv"
export FIT_COUNT
FIT_COUNT=$(( $(wc -l < "$manifest") - 1 ))
last_array=$(( (FIT_COUNT + FIT_CHUNK - 1) / FIT_CHUNK - 1 ))
submitted="vacc/submissions/$DATASET-$PROFILE$suffix-$prep"
mkdir "$submitted"
cp "$manifest" "$submitted/design.csv"
sha256sum config.json "$manifest" > "$submitted/sha256.txt"
fit=$(submit --job-name=lstm-fit --partition="$fit_partition" "${resources[@]}" --cpus-per-task=1 \
             --mem=4G --time="${FIT_WALLTIME:-01:00:00}" \
             --array="0-$last_array%${FIT_CONCURRENCY:-20}" vacc/task.sh fit)
fit="${fit%%;*}"
printf 'prepare %s\nfit %s\n' "$prep" "$fit" | tee "$submitted/jobs.txt"
eval_partition="${VACC_EVAL_PARTITION:-general}"
if [[ "$DEVICE" == cuda ]]; then eval_partition=nvgpu; fi
eval_job=$(submit --job-name=lstm-eval --partition="$eval_partition" \
                  "${resources[@]}" --cpus-per-task="$EVAL_PARTS" --mem=12G --time="${EVAL_WALLTIME:-10:00:00}" \
                  --dependency="afterok:$fit" vacc/task.sh evaluate)
eval_job="${eval_job%%;*}"
analyze=$(submit --job-name=lstm-analysis --partition="$cpu_partition" \
                 --cpus-per-task=1 --mem=12G --time=00:45:00 --dependency="afterok:$eval_job" \
                 vacc/task.sh analyze)
analyze="${analyze%%;*}"
printf 'evaluate %s\nanalyze %s\n' "$eval_job" "$analyze" | tee -a "$submitted/jobs.txt"
