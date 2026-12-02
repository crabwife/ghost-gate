import math

import torch
from torch import nn

from c_validate.src.gates import Dispersion, LIMIT, sample
from common import seed

def random_stream(device, *keys):
    return torch.Generator(device=device).manual_seed(seed(*keys))

class GateLSTM(nn.Module):
    def __init__(self, stack, width, grid, dispersion=.08, estimator="ste", binary=False):
        super().__init__()
        self.width = width
        self.stack = stack
        self.binary = binary
        self.estimator = estimator
        self.kinds = [(s[0] if "F" in s else "D", s[0] if "I" in s else "D") for s in stack]
        self.affine = nn.ModuleList([nn.Linear(width + (width if depth else 1), 4 * width)
                                     for depth in range(len(stack))])
        self.readout = nn.Linear(width, 1 if binary else 2)
        self.spreads = nn.ModuleDict({f"{layer}_{j}": Dispersion(width, dispersion)
                                     for layer, kinds in enumerate(self.kinds)
                                     for j, kind in enumerate(kinds) if kind in "BLG"})
        self.register_buffer("grid", grid.float(), persistent=False)
        with torch.no_grad():
            for affine in self.affine:
                affine.bias[:width].fill_(1)

    def gate(self, z, layer, role, streams, mode, state, refresh):
        label = f"{layer}_{role}"
        kind = self.kinds[layer][role]
        z = z.clamp(-LIMIT, LIMIT)
        m = z.sigmoid()
        off = mode == "mean" or (role == 0 and mode == "no_forget") or (role == 1 and mode == "no_input")
        if kind == "D":
            return m, m
        if refresh == "persistent" and label in state:
            return state[label]
        if off:
            drawn = m
        else:
            dispersion = self.spreads[label]() if kind in "BLG" else None
            noise = None
            if refresh == "correlated" and kind == "L":
                noise = torch.randn(z.shape, device=z.device, generator=streams[label])
                if label in state:
                    noise = .8 * state[label] + .6 * noise
                state[label] = noise
            drawn = sample(kind, z, dispersion, self.grid, streams[label], self.estimator, noise)
        if refresh == "persistent":
            state[label] = drawn, m
        return drawn, m

    def step(self, x, previous, streams, mode, refresh_state, refresh, diagnostics=None):
        out = []
        for layer, (h, c) in enumerate(previous):
            f, i, o, u = self.affine[layer](torch.cat([x, h], -1)).chunk(4, -1)
            fg, fm = self.gate(f, layer, 0, streams, mode, refresh_state, refresh)
            ig, im = self.gate(i, layer, 1, streams, mode, refresh_state, refresh)
            c = fg * c + ig * u.tanh()
            x = o.sigmoid() * c.tanh()
            out.append((x, c))
            if diagnostics is not None:
                diagnostics[layer].append(torch.stack([fg, ig, fm, im, x, c], -1))
        return out

    def head(self, states):
        value = self.readout(states[-1][0])
        if self.binary:
            return value[..., 0].sigmoid(), None
        return value[..., 0], .08 + 2.42 * value[..., 1].sigmoid()

    def paths(self, history, draws, steps, random_keys, targets=None, mode="sample", refresh="fresh",
              inspect=False):
        device = history.device
        batch, context = history.shape
        streams = {f"{layer}_{i}": random_stream(device, *random_keys, "gate", layer, i)
                   for layer, kinds in enumerate(self.kinds) for i, k in enumerate(kinds) if k != "D"}
        emission = random_stream(device, *random_keys, "emission")
        history = history[:, None, :].expand(-1, draws, -1)
        zero = history.new_zeros(batch, draws, self.width)
        states = [(zero, zero)] * len(self.stack)
        refresh_state = {}
        diag = [[] for _ in self.stack] if inspect else None
        for j in range(context - 1):
            states = self.step(history[..., j, None], states, streams, mode, {}, "fresh", diag)
        previous = history[..., -1]
        means, scales, futures = [], [], []
        for j in range(steps):
            states = self.step(previous.unsqueeze(-1), states, streams, mode, refresh_state, refresh, diag)
            mean, scale = self.head(states)
            means.append(mean)
            if not self.binary:
                scales.append(scale)
            if targets is not None:
                previous = targets[:, j, None].expand(-1, draws)
                continue
            if self.binary:
                u = torch.rand(mean.shape, device=device, generator=emission)
                previous = (u < mean).to(mean.dtype)
            else:
                u = torch.randn(mean.shape, device=device, generator=emission)
                previous = mean + scale * u
            futures.append(previous)
        return (torch.stack(means, -1), torch.stack(scales, -1) if scales else None,
                torch.stack(futures, -1) if futures else None, diag)

def mixture_nll(mean, scale, y, binary=False):
    if binary:
        logprob = torch.where(y[:, None, :] > .5, mean.clamp_min(1e-7).log(), (-mean.clamp_max(1-1e-7)).log1p())
    else:
        logprob = -.5 * ((y[:, None, :] - mean) / scale).square() - scale.log() - .5 * math.log(2 * math.pi)
    return math.log(mean.size(1)) - torch.logsumexp(logprob.sum(-1), dim=1)
