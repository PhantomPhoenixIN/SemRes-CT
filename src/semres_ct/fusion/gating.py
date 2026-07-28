from __future__ import annotations

import torch
from torch import nn


class CrossResolutionFusion(nn.Module):
    """Fuse optional semantic branches while preserving a token residual path."""

    BRANCHES = ("statement", "cfg", "dfg")

    def __init__(self, hidden_size: int, enabled: tuple[str, ...]) -> None:
        super().__init__()
        unknown = set(enabled) - set(self.BRANCHES)
        if unknown:
            raise ValueError(f"Unknown fusion branches: {sorted(unknown)}")
        self.enabled = tuple(branch for branch in self.BRANCHES if branch in enabled)
        self.projections = nn.ModuleDict(
            {branch: nn.Linear(hidden_size, hidden_size) for branch in self.enabled}
        )
        self.gate = (
            nn.Linear(hidden_size * (1 + len(self.enabled)), len(self.enabled))
            if self.enabled
            else None
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.last_gate_values: torch.Tensor | None = None

    def forward(
        self, token_states: torch.Tensor, branches: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        if not self.enabled:
            self.last_gate_values = None
            return token_states
        missing = set(self.enabled) - set(branches)
        if missing:
            raise ValueError(f"Missing branch states: {sorted(missing)}")
        projected = [self.projections[name](branches[name]) for name in self.enabled]
        gates = torch.softmax(self.gate(torch.cat([token_states, *projected], dim=-1)), dim=-1)
        update = sum(gates[..., index : index + 1] * state for index, state in enumerate(projected))
        self.last_gate_values = gates.detach()
        return self.norm(token_states + update)

