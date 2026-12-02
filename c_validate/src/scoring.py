import numpy as np

def fair_crps(draws, observed):
    n = draws.shape[1]
    weights = 2 * np.arange(n) - n + 1
    shape = (1, n) + (1,) * (draws.ndim - 2)
    pair_term = (np.sort(draws, axis=1) * weights.reshape(shape)).sum(1) / (n * (n - 1))
    return np.abs(draws - np.expand_dims(observed, 1)).mean(1) - pair_term

def fair_brier(draws, truth):
    p = draws.mean(1)
    return (p - truth)**2 - p * (1 - p) / (draws.shape[1] - 1)

def joint_scores(samples, y):
    half = samples.shape[1] // 2
    p, q = samples[:, :half, :], samples[:, half:2*half, :]
    energy = np.linalg.norm(samples - y[:, None, :], axis=-1).mean(1) - .5 * np.linalg.norm(p - q, axis=-1).mean(1)
    i, j = np.triu_indices(y.shape[1], 1)
    terms = np.sqrt(np.abs(samples[:, :, i] - samples[:, :, j]))
    truth = np.sqrt(np.abs(y[:, i] - y[:, j]))
    mean = terms.mean(1)
    variogram = ((truth - mean)**2 - terms.var(1, ddof=1) / samples.shape[1]).mean(1)
    return energy, variogram

def score_bundle(samples, y, nll, scaler):
    xlog = scaler["center"] + scaler["scale"] * samples
    ylog = scaler["center"] + scaler["scale"] * y
    prod = np.exp(xlog, dtype=np.float64)
    outcome = np.exp(ylog, dtype=np.float64)
    pred_mean = prod.mean(1)
    pred_median = np.median(prod, axis=1)
    lo, hi = np.quantile(prod, [.05, .95], axis=1)
    point = {
        "crps": fair_crps(prod, outcome), "absolute_error": np.abs(pred_median - outcome),
        "squared_error": (pred_mean - outcome)**2,
        "coverage90": (lo <= outcome) & (outcome <= hi), "width90": hi - lo,
        "brier_low": fair_brier(xlog < scaler["lo"], ylog < scaler["lo"]),
        "brier_high": fair_brier(xlog > scaler["hi"], ylog > scaler["hi"]),
        "pit_rank": ((prod < outcome[:, None, :]).sum(1) + .5) / (prod.shape[1] + 1),
    }
    path = {"nll_z_per_step": nll / y.shape[1],
            "nll_raw_per_step": (nll + np.log(scaler["scale"]) * y.shape[1] + ylog.sum(1)) / y.shape[1]}
    if y.shape[1] > 1:
        path["energy_z"], path["variogram_z"] = joint_scores(samples, y)
        path["aggregate_crps"] = fair_crps(prod.mean(2), outcome.mean(1))
    return point, path
