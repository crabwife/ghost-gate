# Stochastic gates in multilayer LSTMs

A reproducible study of whether conditional gate noise changes annual probabilistic forecasts, and whether its distribution, location, depth or refresh schedule matters. The ecological panels are Cedar Creek E001 grassland biomass, Hubbard Brook stream sulfate and Harvard Forest woody carbon. A separate synthetic benchmark has exact generative references at horizons up to 128 steps.

Start with [the results](results/RESULTS.md), [experimental design](docs/design.md), [literature](docs/literature.md), [data provenance](docs/provenance.md), and [prior repository audit](docs/prior-work.md). [The architecture catalog](results/architecture_catalog.csv) contains all 291 planned primary and targeted stacks. [The factorial catalog](results/factorial_catalog.csv) enumerates the 2,197 three-layer assignments. Strings give layers bottom to top.

## Local pipeline

Use Python 3.11 or 3.12, GNU Make, curl and a Unix-like system. Install dependencies into a virtual environment. For CPU-only Linux, install the CPU build of PyTorch before the rest of the requirements.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
make g_evaluate PROFILE=smoke DATASET=e001 CORES=2
make all PROFILE=pilot DATASET=e001 CORES=4
make g_evaluate PROFILE=balanced_pilot DATASET=e001 CORES=6 EVAL_PARTS=6
PROFILE=balanced_pilot DATASET=e001 python common.py i_analyze
```

On macOS install the PyPI dependencies directly with `python -m pip install -r requirements.txt`. If a dataset host is unavailable, put the exact published CSV named in the importer or source settings in `a_import/input/`. The importer accepts a file only when its hash matches the pinned source. Every notebook is code-only and executed from the repository root via Make. Raw inputs, weights, scored rows and per-run outputs stay in their owning task's output directory. Condensed tables and figures in `results/` are included for browsing.

```bash
make g_evaluate PROFILE=pilot DATASET=hbr CORES=3
PROFILE=pilot DATASET=hbr python common.py i_analyze
make hbr-control PROFILE=pilot

make g_evaluate PROFILE=pilot DATASET=hf069 CORES=3
PROFILE=pilot DATASET=hf069 python common.py i_analyze
```

| Profile | Purpose | Ecological training replicates |
|---|---|---:|
| smoke | Five representative layouts and short budget | 1 |
| pilot | Fourteen recurrent layouts, plus statistical baselines and same-fit interventions | 2 |
| balanced_pilot | All 291 layouts with the same 12-epoch screen | 1 |
| full | All 291 layouts with the larger training budget | 5 |
| confirmatory | Fixed contrasts and refresh, dispersion, width, history and estimator sensitivities | 10 |

`make g_evaluate` fits and scores validation only. `make all` defaults to the one-replicate balanced screen and also runs the synthetic suite and analyses. For the five-replicate architecture experiment, use `PROFILE=full`. To opt into the full factorial instead, set both `PROFILE=full` and `GRID=factorial`. That run is 10,985 fits per dataset.

## VACC

Transfer the extracted repo to the cluster or put it in a Git remote you control. The submission script prepares the dataset on Slurm, writes the exact manifest and checksums, then submits batched fit arrays, validation evaluation and plotting with `afterok` dependencies. CPU jobs use the `short` and `general` partitions by default. Choose `DEVICE=cuda` and an installed CUDA-enabled PyTorch build to request `nvgpu`. [VACC partitions](https://www.uvm.edu/vacc/docs/beyond_basics/slurm_partitions/) · [VACC job submission](https://www.uvm.edu/vacc/docs/start_guide/running_jobs/)

```bash
source .venv/bin/activate
PROFILE=full DATASET=e001 FIT_CONCURRENCY=20 bash vacc/submit.sh
squeue -u "$USER"
# pass returned job numbers to sacct -j for elapsed time, state and MaxRSS
```

If an array fails, inspect `vacc/logs` and rerun the same command after the first array stops. Per-job atomic checkpoints, epoch-indexed random streams, locks, and input fingerprints let the identical manifest continue from saved epochs. Completed fits are reused. Move incompatible output folders aside before fitting a changed manifest. For a single known job, after preparation set `JOB_INDEX` to its zero-based manifest index and call `python common.py f_train`. The scripts have been checked locally and still require a VACC run.

The synthetic suite can run separately with `make h_synthetic PROFILE=pilot`. To parallelize by process, use `SYNTHETIC_PROCESS=... PROFILE=pilot python common.py h_synthetic` after `make c_validate`. Running the whole synthetic task writes a completion manifest used by figure generation.

## Cedar Creek retrospective holdout

The Cedar Creek validation advantage for middle-layer Bernoulli input gating reversed on the 2001–2004 holdout. The [holdout report](results/cedar-creek-holdout/) includes the scorecards, paired results, and diagnostics. The [Cedar Creek protocol](docs/cedar-creek-holdout.md) documents the frozen comparisons and how to reproduce the run.

## Freezing other retrospective holdouts

After validation, record the chosen contrasts, practical margins and sensitivity plan in the analysis notes. Freeze the exact run manifest to evaluate the held-out target years explicitly.

```bash
export PROFILE=confirmatory DATASET=e001
bash vacc/freeze_test.sh
SPLIT=test LOCK_FILE=vacc/submissions/e001-confirmatory-test-lock.json python common.py g_evaluate
SPLIT=test python common.py i_analyze
```

The Cedar Creek years were already scored in the prior project, making this a retrospective check.

| Task | Inputs and outputs |
|---|---|
| a_import | Pinned public records → raw file and provenance manifest |
| b_prepare | Raw files → audited annual panels, training scaler, split-safe windows |
| c_validate | Gate moment solver and scoring checks → validated numerical table and diagnostics |
| d_baselines | Prepared data and gates → statistical baselines and learning controls |
| e_design | Controls → architecture and seeded job manifests |
| f_train | Prepared data and design → resumable recurrent checkpoints |
| g_evaluate | Fits, data and baselines → forecast scores, interventions and dynamics |
| h_synthetic | Shared gate implementation → synthetic trajectory forecasts and references |
| i_analyze | Scored outputs and design → paired contrasts, score tables and figures |

See [the results report](results/RESULTS.md) for estimates, limitations, and conditions for a defensible preprint.
