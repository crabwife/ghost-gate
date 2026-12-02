# Forecast results and preprint readiness

**The validation gain from middle-layer Bernoulli input gating reversed on the Cedar Creek holdout.** The bottom-layer Beta forget comparison moved three-year mean CRPS very little. On Hubbard Brook, the observation-head choice mattered more than gate choice. In the synthetic benchmark, sharing a Beta forget draw improved the Pólya urn forecast at 128 steps, while a fitted Beta–Bernoulli trajectory model had much lower error.

## What ran

| Experiment | Completed |
|---|---|
| Numerical validation | Analytic or quadrature moment checks at 3,007 off-grid points per continuous family and 50,000 samples per sampling-and-gradient check point |
| Positive controls | Three-layer deterministic, Beta, logit-normal, exponential-of-Gamma and Bernoulli AR(1) forecasts, plus deliberate small-set overfit |
| Cedar Creek balanced screen | All 169 Latin-square stacks and 122 targeted/depth layouts, 12 epochs and one training replicate each |
| Ecological targeted pilots | Fourteen recurrent layouts and four statistical baselines on each of Cedar Creek, Hubbard Brook and Harvard Forest. Two training replicates per layout |
| Hubbard Brook head sensitivity | Eighteen fits across three layouts, two heads and three training replicates |
| Synthetic benchmarks | Five processes. Thirty-four recurrent fits, two training replicates per policy, exact conditional generators and a training-fitted latent-mixture reference for Pólya |
| Larger-budget feasibility | Seven representative Cedar Creek full-profile fits and four secondary-policy checks |
| Cedar Creek retrospective holdout | Three fixed layouts with five paired training seeds each, scored against 2001–2004 targets alongside plot climatology |

The continuous-gate maximum absolute errors were 0.000011 in conditional mean and 0.000080 in normalized variance. Synthetic AR(1) positive-control 90% coverage ranged from 87.0% to 87.8% with the exact innovation SD of 0.35 and ensemble median one-step SDs of 0.345–0.347. This provides evidence of implementation and optimization feasibility under a predictable, calibrated reference. Ecological results still require separate baseline checks.

## Ecological forecasts

The metric below is fair CRPS of the three-year mean on the original scale. Lower is better. Each dataset uses its own units and each row uses the indicated profile. Comparisons across units are within a dataset.

| Dataset and protocol | Statistical reference | Deterministic LSTM | Stochastic LSTM |
|---|---:|---:|---:|
| Cedar Creek, two-seed pilot (g/m²) | Shrinkage plot climatology 43.762 | D-D-D 43.386 | BF-D-D 43.428 |
| Hubbard Brook, three-seed change-head sensitivity (mg/L) | AR(1) 0.1624 | D-D-D 0.1640 | GF-D-D 0.1634 |
| Harvard Forest, two-seed pilot (Mg C/ha) | Calibrated persistence 67.118 | D 41.345, D-D-D 58.667 | RF-D-D 54.442 |

### Cedar Creek

Across the five-seed refits, the validation-selected Bernoulli input layout improved three-year mean CRPS by 0.71 g/m² on validation and worsened it by 1.30 g/m² on the holdout. The holdout difference averaged +0.98 and +1.61 g/m² in the two forecast origins. The Beta forget layout differed from the deterministic LSTM by −0.012 g/m² on the holdout. See the [Cedar Creek holdout report](cedar-creek-holdout/) for the scope of the uncertainty estimates, secondary endpoints, and fitting provenance.

#### Earlier screens and pilots

The one-seed screen spans 43.62–46.65 g/m², with median 44.28. The deterministic three-layer model scored 43.86 and 34 of 291 stacks scored lower. Several of the best-scoring stacks differ from D-D-D by less than 0.25 g/m². The one-seed ranking combines the effect of gate design with training variability and optimization under the short budget. The screen evaluates placement in two complementary ways. The Latin-square matrix is a joint design over all three treatment positions. The targeted contrasts compare changes to one layer against a fixed background.

In the two-seed pilot, changing D-D-D to BF-D-D moved three-year mean CRPS by **+0.042 g/m²**, with a conditional plot-bootstrap 95% interval of −0.149 to +0.253 and seed-level differences of +0.038 and +0.045. Moving the Beta forget gate from the top to the bottom gave −0.104 g/m² (−0.322 to +0.132). GF-D-D versus BF-D-D gave −0.098 g/m² (−0.253 to +0.049). These are small relative to the provisional 5 g/m² margin. The intervals condition on 1997–2000, with only two complete three-year forecast origins. Raw lead curves compare different target years and therefore mix horizon effects with calendar variation. They cannot establish equivalence across calendars or sites.

Continuous stochastic models contributed at most about 0.12% of one-step log-scale predictive variance through variability in conditional means, evaluated at the fitted weights. The biggest observed contribution came from Bernoulli input gating, at about 0.68%. Turning off all stochastic gates in each fitted pilot model changed one-step CRPS by at most 0.116 g/m², averaged over seeds. This small intervention is consistent with the common emission head doing most of the work in this setup. It does not identify how much observed ecological variability comes from any latent mechanism.

### External sites

At Hubbard Brook, the 22-epoch pilot processed the small training panel in one batch per epoch. Its three-layer models selected early checkpoints and scored about 0.7175 mg/L, substantially worse than AR(1). A follow-up used 16-example batches and ran up to 60 epochs. The direct D-D-D head then scored 0.2325 mg/L. Anchoring the same model architecture's mean to the most recent value and learning the change reduced this to 0.1640 mg/L. Under that head, Beta and exponential-of-Gamma forgetting scored 0.1638 and 0.1634 mg/L, respectively. The AR(1) still scored 0.1624. Separate comparisons isolate the batch/optimization sensitivity and the effect of the readout. These are validation-driven diagnostics at one forest and six watersheds.

At Harvard Forest, the one-layer deterministic forecast outperformed the three-layer alternatives and the statistical baselines on this validation block. Bernoulli forget at the lower layer scored better than the three-layer deterministic fit, while the shallower deterministic forecast had a larger advantage. These data are standing woody carbon stocks. Their error and dependencies cannot be pooled with the Cedar Creek harvest-biomass scores.

## Exact-process simulations

Pólya 128-step future-frequency CRPS was 0.166 for fresh Beta gates, 0.110 for Beta gates held through the forecast, 0.134 for the deterministic LSTM and 0.047 for the fitted Beta–Bernoulli model. The fitted mixture was close to the exact generator on this benchmark. The persistent gate reduced error relative to the fresh gate but generated 0.0293 forecast variance in the future frequency, versus 0.0074 for the exact conditional generator.

The episode-reset variant achieved 128-step frequency CRPS 0.144 in the finite-mean renewal case, versus 0.157 for fresh Beta and 0.142 for the oracle. In the infinite-mean case it scored 0.197, versus 0.189 for fresh Beta and 0.180 for the oracle. Its 128-step survival Brier score in the infinite-mean case was 0.183 versus 0.191 for fresh Beta and 0.151 for the oracle. That does not support a general persistent- or episodic-gate advantage. The age calibration and seed tables retain the individual comparisons.

The persistent-coefficient power laws follow from integration of the prescribed Beta and Gamma laws. Those identities concern exogenous coefficients or a renewal construction. They do not imply that trained LSTMs or the three LTER series follow the same process.

## Compute and remaining work

Balanced screening used 1,666 summed per-fit wall seconds with seven concurrent single-thread CPU workers. The median fit was 5.7 s and maximum process RSS was approximately 352 MiB. Seven representative larger-budget CPU jobs took 5.8–44.3 s each with peak process RSS up to approximately 429 MiB. The small benchmark mean of 22 s projects to about 9 summed fit-slot hours for 1,455 jobs, before validation scoring or cluster queue time. This is a planning estimate based on seven selected layouts, and CPU/GPU speed and time-to-stop will vary.

The next confirmatory bundle has fixed contrast definitions and higher training and particle replication. Matched richer heads, comparable optimizer updates, more forecast origins, and a prospectively held-out series would test whether the recurrent models remain competitive. Deterministic timescale controls and a fitted persistent latent state would allow a comparison under equal observation-head capacity. Increase Monte Carlo draws when differences are smaller than empirical sampling variability. A new holdout is needed for a confirmatory ecological generalization claim.

The exact commands and Slurm dependencies are in the repository README. The five-replicate architecture suite, the complete confirmatory suite, and the optional 2,197-stack factorial extension remain available to run. No publication or preprint has been submitted.
