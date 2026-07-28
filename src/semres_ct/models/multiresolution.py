from __future__ import annotations

from typing import Any

import torch
from torch import nn
from transformers.modeling_outputs import BaseModelOutput

from semres_ct.fusion import CrossResolutionFusion
from semres_ct.models.components import RelationalGraphEncoder, StatementAdapter


class MultiResolutionCodeTranslator(nn.Module):
    """Wrap a Hugging Face encoder-decoder with source-side semantic branches."""

    def __init__(
        self,
        backbone: nn.Module,
        hidden_size: int,
        enabled: tuple[str, ...] = ("statement", "cfg", "dfg"),
        relation_count: int = 16,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.enabled = enabled
        self.statement = StatementAdapter(hidden_size) if "statement" in enabled else None
        self.cfg = (
            RelationalGraphEncoder(hidden_size, relation_count) if "cfg" in enabled else None
        )
        self.dfg = (
            RelationalGraphEncoder(hidden_size, relation_count) if "dfg" in enabled else None
        )
        self.fusion = CrossResolutionFusion(hidden_size, enabled)

    @staticmethod
    def align_nodes_to_tokens(
        node_states: torch.Tensor, token_to_node: torch.Tensor
    ) -> torch.Tensor:
        if node_states.size(0) == 0:
            return node_states.new_zeros((*token_to_node.shape, node_states.size(-1)))
        safe_indices = token_to_node.clamp_min(0)
        aligned = node_states[safe_indices]
        return aligned * (token_to_node >= 0).unsqueeze(-1)

    @staticmethod
    def pool_tokens_to_nodes(
        token_states: torch.Tensor, token_to_node: torch.Tensor, node_count: int
    ) -> torch.Tensor:
        hidden_size = token_states.size(-1)
        pooled = token_states.new_zeros((node_count, hidden_size))
        if node_count == 0:
            return pooled
        flattened_states = token_states.reshape(-1, hidden_size)
        flattened_mapping = token_to_node.reshape(-1)
        valid = flattened_mapping >= 0
        pooled.index_add_(0, flattened_mapping[valid], flattened_states[valid])
        counts = token_states.new_zeros(node_count)
        counts.index_add_(
            0,
            flattened_mapping[valid],
            torch.ones_like(flattened_mapping[valid], dtype=token_states.dtype),
        )
        return pooled / counts.clamp_min(1).unsqueeze(-1)

    def encode_semantics(
        self,
        token_states: torch.Tensor,
        structures: dict[str, Any],
    ) -> torch.Tensor:
        branches: dict[str, torch.Tensor] = {}
        if self.statement is not None:
            branches["statement"] = self.statement(
                token_states, structures["token_to_statement"]
            )
        for name, encoder in (("cfg", self.cfg), ("dfg", self.dfg)):
            if encoder is None:
                continue
            graph = structures[name]
            node_states = self.pool_tokens_to_nodes(
                token_states, graph["token_to_node"], int(graph["node_count"])
            )
            node_states = encoder(node_states, graph["edge_index"], graph["edge_type"])
            branches[name] = self.align_nodes_to_tokens(node_states, graph["token_to_node"])
        return self.fusion(token_states, branches)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        structures: dict[str, Any],
        labels: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> Any:
        encoder = self.backbone.get_encoder()
        encoded = encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        fused = self.encode_semantics(encoded.last_hidden_state, structures)
        return self.backbone(
            encoder_outputs=BaseModelOutput(last_hidden_state=fused),
            attention_mask=attention_mask,
            labels=labels,
            **kwargs,
        )

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        structures: dict[str, Any],
        **kwargs: Any,
    ) -> torch.Tensor:
        encoded = self.backbone.get_encoder()(
            input_ids=input_ids, attention_mask=attention_mask, return_dict=True
        )
        fused = self.encode_semantics(encoded.last_hidden_state, structures)
        return self.backbone.generate(
            encoder_outputs=BaseModelOutput(last_hidden_state=fused),
            attention_mask=attention_mask,
            **kwargs,
        )
