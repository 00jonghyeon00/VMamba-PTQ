import math

import torch
from torch import nn
from torch.nn import functional as F


class GELULUT(nn.Module):
    def __init__(self, alpha, beta, knots=1024):
        super().__init__()
        if knots < 2 or not (math.isfinite(alpha) and math.isfinite(beta) and alpha < beta):
            raise ValueError('GELU LUT requires finite alpha < beta and at least two knots')
        grid = torch.linspace(alpha, beta, knots, dtype=torch.float32)
        self.register_buffer('table', F.gelu(grid, approximate='none'))
        self.register_buffer('alpha', grid[0].clone())
        self.register_buffer('beta', grid[-1].clone())
        self.register_buffer('h', (self.beta - self.alpha) / (knots - 1))

    def forward(self, x):
        r = ((x.float().clamp(self.alpha, self.beta) - self.alpha) / self.h)
        r = r.clamp(0, self.table.numel() - 1)
        idx = r.floor().long().clamp(max=self.table.numel() - 2)
        fraction = r - idx
        y = (1 - fraction) * self.table[idx] + fraction * self.table[idx + 1]
        y = torch.where(x >= self.beta, self.table[-1], y)
        return y.to(x.dtype)
