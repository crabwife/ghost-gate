# Cedar Creek retrospective holdout

**The middle-layer Bernoulli input gate improved validation CRPS by 1.6% and worsened holdout CRPS by 2.2%.** The holdout comparison uses mean biomass over three-year forecast windows and averages across five paired training seeds.

| Model | Validation CRPS | Holdout CRPS |
|---|---:|---:|
| `D-D-D`, deterministic LSTM | 43.491 | 57.811 |
| `D-RI-D`, middle-layer Bernoulli input | 42.783 | 59.107 |
| `BF-D-D`, bottom-layer Beta forget | 43.528 | 57.799 |
| Shrinkage plot climatology | 44.016 | 58.284 |

CRPS is in g dry mass/m² and lower is better. Validation targets span 1997–2000. Holdout targets span 2001–2004.

- **Primary comparison.** `D-RI-D` minus `D-D-D` was +1.296 g/m², with a conditional plot-bootstrap 95% interval of +0.669 to +1.901. The mean difference was +0.982 for the window starting in 2001 and +1.610 for the window starting in 2002. The score was higher for the Bernoulli model in nine of ten seed-by-origin comparisons and for all five seeds after averaging across origins.
- **Beta forget control.** `BF-D-D` had nearly identical three-year mean biomass CRPS to `D-D-D`. The difference was −0.012 g/m², with a conditional plot-bootstrap 95% interval of −0.055 to +0.032.
- **Secondary endpoints.** The Bernoulli model was +0.151 g/m² higher on one-year CRPS (conditional 95% interval −0.147 to +0.467) and had lower joint negative log predictive density per step than the deterministic model (1.322 vs. 1.340 on standardized log biomass). The ranking depends on whether the score evaluates the distribution of the three-year average or the density of the observed path.

The interval resamples the 162 plots within field and treatment. It conditions on the fitted seeds and the two overlapping three-year windows, so it does not measure uncertainty across future years or sites. The earlier Cedar Creek project also used these years. This is a retrospective test of the validation-selected architecture.

The checkpoints from the original full sweep were local to the first run. The fifteen fits here reproduce the selected jobs from the published manifest on Linux CPU with PyTorch 2.9.1+cpu. The rerun reproduced the validation effect to within 0.006 g/m² (−0.708 vs. −0.702 in the original sweep). The plan and the hashes of the evaluated checkpoints were recorded before the holdout was scored. [Protocol](../../docs/cedar-creek-holdout.md) · [Test lock](test-lock.json) · [Training metadata](training.csv)

## Tables and diagnostics

- [Holdout scorecard](scorecard.csv) and [validation scorecard from the refits](validation_scorecard.csv)
- [Paired contrasts with plot-bootstrap intervals](paired_contrasts.csv) and [differences by origin and seed](paired_by_origin_and_seed.csv)
- [Annual forecasts by seed and lead](forecast_by_seed.csv) and [trajectory scores by seed](path_by_seed.csv)
- [Gate diagnostics](gate_diagnostics.csv) and [one-step variance components](one_step_variance.csv)

![Cedar Creek holdout CRPS by lead and one-year predictive rank distributions](forecast_diagnostics.png)

The lead curves score the marginal forecast for each year of a three-year rollout. Each lead covers a different set of target years. The rank distributions use the one-year forecasts.
