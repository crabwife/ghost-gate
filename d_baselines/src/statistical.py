import numpy as np

def designs(kind, x, climatology):
    if kind == "persistence":
        return np.ones((len(x), 1)), x[:, -1]
    if kind == "climatology":
        return np.ones((len(x), 1)), climatology
    if kind == "ar1":
        return np.c_[np.ones(len(x)), x[:, -1]], np.zeros(len(x))
    return np.c_[np.ones(len(x)), x[:, -1], climatology], np.zeros(len(x))

def fit_baseline(kind, x, y, climatology):
    design, offset = designs(kind, x, climatology)
    coef = np.linalg.lstsq(design, y[:, 0] - offset, rcond=None)[0]
    residual = y[:, 0] - offset - design @ coef
    return coef, float(np.sqrt(np.mean(residual**2)))

def statistical_paths(kind, coef, sd, x, climatology, noise=None, observed=None):
    b = len(x)
    draws = noise.shape[1] if noise is not None else 1
    h = noise.shape[2] if noise is not None else observed.shape[1]
    history = np.repeat(x[:, None, :], draws, axis=1).reshape(b * draws, -1)
    climates = np.repeat(climatology, draws)
    means, futures = [], []
    for j in range(h):
        design, offset = designs(kind, history, climates)
        mean = (offset + design @ coef).reshape(b, draws)
        means.append(mean)
        update = mean + sd * noise[:, :, j] if noise is not None else observed[:, j, None]
        if noise is not None:
            futures.append(update)
        history = np.c_[history[:, 1:], update.ravel()]
    mean = np.stack(means, -1)
    return mean, np.full_like(mean, sd), np.stack(futures, -1) if futures else None

def fit_climatology(panel, train_end, scaler):
    train = panel[panel.year <= train_end].copy()
    train["z"] = (np.log(train.value) - scaler["center"]) / scaler["scale"]
    groups = train.groupby("unit").z.agg(["mean", "size"])
    return (groups["mean"] * groups["size"] / (groups["size"] + 4)).to_dict()
