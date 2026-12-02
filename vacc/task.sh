#!/usr/bin/env bash
set -euo pipefail

case "$1" in
  prepare)
    make prepare
    ;;
  fit)
    first=$(( SLURM_ARRAY_TASK_ID * FIT_CHUNK ))
    last=$(( first + FIT_CHUNK - 1 ))
    if (( last >= FIT_COUNT )); then last=$(( FIT_COUNT - 1 )); fi
    export JOB_INDICES
    JOB_INDICES=$(seq -s, "$first" "$last")
    python common.py f_train
    ;;
  evaluate)
    python common.py g_evaluate
    ;;
  synthetic)
    processes=(iid sticky polya finite_renewal infinite_renewal)
    export SYNTHETIC_PROCESS="${processes[SLURM_ARRAY_TASK_ID]}"
    python common.py h_synthetic
    ;;
  analyze)
    python common.py i_analyze
    ;;
  *) exit 2 ;;
esac
