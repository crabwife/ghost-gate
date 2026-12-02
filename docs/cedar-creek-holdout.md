# Cedar Creek retrospective holdout

The full validation sweep searched 291 layouts with five training seeds each. Middle-layer Bernoulli input gating was common among the top layouts. The single-gate `D-RI-D` model scored 42.789 g/m² on three-year mean biomass CRPS, compared with 43.491 for `D-D-D`. The holdout compares these two architectures using the fixed selection below.

| Role | Comparison |
|---|---|
| Primary, selected on validation | Middle-layer Bernoulli input (`D-RI-D`) vs. deterministic LSTM (`D-D-D`) |
| Secondary, original gate hypothesis | Bottom-layer Beta forget (`BF-D-D`) vs. `D-D-D` |
| Statistical benchmark | Each primary LSTM vs. shrinkage plot climatology |

- The endpoint is the finite-ensemble-corrected CRPS of the mean of each three-year simulated biomass path, in g dry mass/m². Lower is better. One-year CRPS and joint log score are secondary diagnostics.
- Use the existing full-profile manifest. Train on targets through 1996 and select checkpoints using the 1997–2000 validation targets. Use all five fixed seed pairs per architecture with 256 predictive draws. Evaluate 2001–2004 without further tuning. The three-year windows start in 2001 and 2002 and share two target years.
- Report `D-RI-D` minus `D-D-D` in g/m² and as a percentage of the deterministic score. Report paired differences by seed and origin. The conditional plot-bootstrap interval resamples plot units within field and treatment, averaging over the observed origins and seeds. It quantifies plot variation conditional on these years. The two overlapping origins limit claims about future calendar years.
- Earlier work on this dataset also scored the reserved years. This evaluation checks temporal transfer for the newly selected architectures retrospectively.

[Scoring plan](../e_design/src/plans/cedar-creek-holdout.json) · [Full fit manifest](../results/manifests/e001-full.csv)

## Reproduce

Use the same Python environment as the fitted run. Set the plan before scoring validation and freezing the holdout.

```bash
export PROFILE=full DATASET=e001 EVAL_PLAN=cedar-creek-holdout
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
```

If the full fits are already available, use those checkpoints. On a clean checkout, prepare the data and fit the fifteen selected jobs from the full manifest.

```bash
make prepare
JOB_INDICES=95,96,97,98,99,395,396,397,398,399,610,611,612,613,614 python common.py f_train
```

```bash
SPLIT=val python common.py g_evaluate
bash vacc/freeze_test.sh
export SPLIT=test LOCK_FILE=vacc/submissions/e001-full-cedar-creek-holdout-test-lock.json
python common.py g_evaluate
python common.py i_analyze
```

The lock binds the plan, the full manifest and the selected checkpoint files. To rerun the same locked evaluation, reuse the existing lock. Scored rows go to `g_evaluate/output/e001-full-cedar-creek-holdout-test/`. The scorecard, paired comparisons, and diagnostics go to `i_analyze/output/e001-full-cedar-creek-holdout-test/`.
