
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ReferenceMamba(nn.Module):
    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2) -> None:
        super().__init__()
        self.d_state = d_state
        self.d_inner = expand * d_model
        self.dt_rank = math.ceil(d_model / 16)
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, d_conv, groups=self.d_inner, padding=d_conv - 1)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

        # Initialisation follows the official module: softplus(dt bias) lies in [1e-3, 1e-1].
        std = self.dt_rank**-0.5
        nn.init.uniform_(self.dt_proj.weight, -std, std)
        dt = torch.exp(torch.rand(self.d_inner) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)).clamp(min=1e-4)
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
        a = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(a))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.A_log._no_weight_decay = True
        self.D._no_weight_decay = True

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        length = hidden_states.shape[1]
        x, z = self.in_proj(hidden_states).chunk(2, dim=-1)
        x = F.silu(self.conv1d(x.transpose(1, 2))[..., :length]).transpose(1, 2)  # causal: right padding dropped
        dt, b, c = self.x_proj(x).split([self.dt_rank, self.d_state, self.d_state], dim=-1)

        with torch.autocast(device_type=x.device.type, enabled=False):  # the scan runs in fp32, as in the official code
            x, b, c = x.float(), b.float(), c.float()
            delta = F.softplus(F.linear(dt.float(), self.dt_proj.weight.float(), self.dt_proj.bias.float()))
            a = -torch.exp(self.A_log.float())
            delta_a = torch.exp(delta.unsqueeze(-1) * a)  # [B, L, D, S]
            delta_b_x = delta.unsqueeze(-1) * b.unsqueeze(2) * x.unsqueeze(-1)
            state = x.new_zeros(x.shape[0], self.d_inner, self.d_state)
            outputs = []
            for t in range(length):
                state = delta_a[:, t] * state + delta_b_x[:, t]
                outputs.append((state * c[:, t].unsqueeze(1)).sum(dim=-1))
            y = torch.stack(outputs, dim=1) + x * self.D.float()
        return self.out_proj((y * F.silu(z)).to(self.out_proj.weight.dtype))
