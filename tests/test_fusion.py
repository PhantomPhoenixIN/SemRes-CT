import torch

from semres_ct.fusion import CrossResolutionFusion


def test_fusion_shape_and_normalized_gates() -> None:
    fusion = CrossResolutionFusion(12, ("statement", "cfg", "dfg"))
    tokens = torch.randn(2, 5, 12)
    branches = {name: torch.randn(2, 5, 12) for name in fusion.enabled}
    output = fusion(tokens, branches)
    assert output.shape == tokens.shape
    assert torch.allclose(fusion.last_gate_values.sum(-1), torch.ones(2, 5))


def test_token_only_is_identity() -> None:
    fusion = CrossResolutionFusion(12, ())
    tokens = torch.randn(2, 5, 12)
    assert torch.equal(fusion(tokens, {}), tokens)

