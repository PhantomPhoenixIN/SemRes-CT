from __future__ import annotations

import torch
from torch import nn


class StatementAdapter(nn.Module):
    def __init__(self, hidden_size: int, bottleneck: int = 128) -> None:
        super().__init__()
        self.attention = nn.Linear(hidden_size, 1)
        self.adapter = nn.Sequential(
            nn.Linear(hidden_size, bottleneck),
            nn.GELU(),
            nn.Linear(bottleneck, hidden_size),
        )
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, token_states: torch.Tensor, token_to_statement: torch.Tensor) -> torch.Tensor:
        """Return a statement representation aligned back to every token."""
        batch, length, hidden = token_states.shape
        output = torch.zeros_like(token_states)
        for batch_index in range(batch):
            mapping = token_to_statement[batch_index]
            for statement_id in torch.unique(mapping[mapping >= 0]):
                mask = mapping == statement_id
                values = token_states[batch_index, mask]
                weights = torch.softmax(self.attention(values).squeeze(-1), dim=0)
                pooled = torch.sum(weights.unsqueeze(-1) * values, dim=0)
                adapted = self.norm(pooled + self.adapter(pooled))
                output[batch_index, mask] = adapted.expand(mask.sum(), hidden)
        return output


class RelationalGraphEncoder(nn.Module):
    """Small relation-aware message-passing network without external GNN dependencies."""

    def __init__(self, hidden_size: int, relation_count: int, layers: int = 2) -> None:
        super().__init__()
        self.relation = nn.Embedding(relation_count, hidden_size)
        self.updates = nn.ModuleList(
            [nn.Linear(hidden_size * 2, hidden_size) for _ in range(layers)]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_size) for _ in range(layers)])

    def forward(
        self, node_states: torch.Tensor, edge_index: torch.Tensor, edge_type: torch.Tensor
    ) -> torch.Tensor:
        if edge_index.numel() == 0:
            return node_states
        source, target = edge_index
        states = node_states
        for update, norm in zip(self.updates, self.norms, strict=True):
            messages = states[source] + self.relation(edge_type)
            aggregated = torch.zeros_like(states)
            aggregated.index_add_(0, target, messages)
            degree = torch.zeros(states.size(0), device=states.device, dtype=states.dtype)
            degree.index_add_(0, target, torch.ones_like(target, dtype=states.dtype))
            aggregated = aggregated / degree.clamp_min(1).unsqueeze(-1)
            states = norm(states + update(torch.cat([states, aggregated], dim=-1)))
        return states

