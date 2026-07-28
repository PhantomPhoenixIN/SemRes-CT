import torch

from semres_ct.models.components import RelationalGraphEncoder
from semres_ct.models.multiresolution import MultiResolutionCodeTranslator


def test_graph_encoder_preserves_shape() -> None:
    encoder = RelationalGraphEncoder(hidden_size=16, relation_count=4)
    nodes = torch.randn(3, 16)
    edges = torch.tensor([[0, 1], [1, 2]])
    edge_types = torch.tensor([0, 1])
    assert encoder(nodes, edges, edge_types).shape == nodes.shape


def test_token_pooling_and_alignment_round_trip_shape() -> None:
    tokens = torch.tensor([[[1.0, 3.0], [3.0, 5.0], [9.0, 9.0]]])
    mapping = torch.tensor([[0, 0, -1]])
    nodes = MultiResolutionCodeTranslator.pool_tokens_to_nodes(tokens, mapping, 1)
    assert torch.equal(nodes, torch.tensor([[2.0, 4.0]]))
    aligned = MultiResolutionCodeTranslator.align_nodes_to_tokens(nodes, mapping)
    assert aligned.shape == tokens.shape
    assert torch.equal(aligned[0, 2], torch.zeros(2))

