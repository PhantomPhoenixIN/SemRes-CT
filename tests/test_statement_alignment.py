import torch

from semres_ct.models.components import StatementAdapter


def test_statement_adapter_maps_one_vector_to_each_statement() -> None:
    adapter = StatementAdapter(hidden_size=8, bottleneck=4)
    states = torch.randn(1, 5, 8)
    mapping = torch.tensor([[0, 0, 1, 1, -1]])
    output = adapter(states, mapping)
    assert output.shape == states.shape
    assert torch.equal(output[0, 0], output[0, 1])
    assert torch.equal(output[0, 2], output[0, 3])
    assert torch.equal(output[0, 4], torch.zeros(8))

