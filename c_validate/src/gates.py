import math

import numpy as np
from scipy.special import expit, roots_hermitenorm
import torch
from torch import nn

from common import CONFIG

LOW, HIGH = CONFIG["dispersion_bounds"]
LIMIT = CONFIG["gate_logit_limit"]
N_LOGIT, N_DISPERSION = 301, 241

def moments_table():
    logit = np.linspace(-LIMIT, LIMIT, N_LOGIT)[:, None]
    # log spacing keeps the low dispersion edge resolved
    dispersion = np.geomspace(LOW, HIGH, N_DISPERSION)[None, :]
    m = expit(logit)
    target = m * m + dispersion * m * (1 - m)
    a = np.full(target.shape, 1e-8)
    b = np.full(target.shape, 32.0)
    for _ in range(45):
        x = (a + b) / 2
        ratio = 1 + np.log1p(-np.expm1(-x)) / x
        too_small = np.exp(np.log(m) * ratio) < target
        a = np.where(too_small, x, a)
        b = np.where(too_small, b, x)
    gamma_log_rate_time = np.log((a + b) / 2)

    nodes, weights = roots_hermitenorm(96)
    weights /= np.sqrt(2 * np.pi)
    means = m[:, 0]
    mu = logit[:, 0].copy()
    logs = np.log(np.sqrt(LOW / (means * (1 - means))))
    table_mu = np.empty_like(target)
    table_logs = np.empty_like(target)
    for j in range(N_DISPERSION):
        # continuation over v avoids a poorly conditioned initial Newton step
        for _ in range(24):
            sz = np.exp(logs)[:, None] * nodes
            gates = expit(mu[:, None] + sz)
            dg = gates * (1 - gates)
            first = gates @ weights - means
            second = (gates * gates) @ weights - target[:, j]
            error = max(np.abs(first).max(), np.abs(second).max())
            if error < 1e-12:
                break
            a = dg @ weights
            b = (dg * sz) @ weights
            c = (2 * gates * dg) @ weights
            d = (2 * gates * dg * sz) @ weights
            determinant = a * d - b * c
            mu -= np.clip((d * first - b * second) / determinant, -.8, .8)
            logs -= np.clip((a * second - c * first) / determinant, -.4, .4)
        if error >= 1e-10:
            raise ValueError(f"Logit-normal solve failed at dispersion step {j}: {error}")
        table_mu[:, j], table_logs[:, j] = mu, logs
    return np.stack([table_mu, table_logs, gamma_log_rate_time], axis=-1)

def interp(grid, logits, dispersion, index):
    a = (logits.clamp(-LIMIT, LIMIT) + LIMIT) * ((N_LOGIT - 1) / (2 * LIMIT))
    b = (dispersion.log() - math.log(LOW)) * ((N_DISPERSION - 1) / math.log(HIGH / LOW))
    i = a.to(torch.long).clamp(0, N_LOGIT - 2)
    j = b.to(torch.long).clamp(0, N_DISPERSION - 2)
    u, v = a - i, b - j
    plane = grid[..., index]
    left = torch.lerp(plane[i, j], plane[i + 1, j], u)
    right = torch.lerp(plane[i, j + 1], plane[i + 1, j + 1], u)
    return torch.lerp(left, right, v)

def parameters(kind, logits, dispersion, grid):
    m = logits.sigmoid()
    if kind == "B":
        precision = 1 / dispersion - 1
        return m * precision, (1 - m) * precision
    if kind == "G":
        time = interp(grid, logits, dispersion, 2).exp()
        return -torch.nn.functional.logsigmoid(logits) / time, 1 / time.expm1()
    return interp(grid, logits, dispersion, 0), interp(grid, logits, dispersion, 1).exp()

def sample(kind, logits, dispersion, grid, generator, estimator="ste", innovation=None):
    m = logits.sigmoid()
    if kind == "D":
        return m
    if kind == "R":
        u = torch.rand(m.shape, device=m.device, dtype=m.dtype, generator=generator)
        hard = (u < m).to(m.dtype)
        if not torch.is_grad_enabled():
            return hard
        soft = m
        if estimator == "concrete_ste":
            soft = ((logits - torch.logit(u.clamp(1e-6, 1 - 1e-6))) / .5).sigmoid()
        return hard + (soft - soft.detach())
    p, q = parameters(kind, logits, dispersion, grid)
    if kind == "L":
        if innovation is None:
            innovation = torch.randn(m.shape, device=m.device, dtype=m.dtype, generator=generator)
        return (p + q * innovation).sigmoid()
    x = torch._standard_gamma(p, generator=generator)
    if kind == "B":
        y = torch._standard_gamma(q, generator=generator)
        return x / (x + y)
    return (-x / q).exp()

class Dispersion(nn.Module):
    def __init__(self, width, initial):
        super().__init__()
        raw = math.log((initial - LOW) / (HIGH - initial))
        self.logit = nn.Parameter(torch.full((width,), raw))

    def forward(self):
        return LOW + (HIGH - LOW) * self.logit.sigmoid()
