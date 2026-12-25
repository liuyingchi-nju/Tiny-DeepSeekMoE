import torch
from torch import nn

from tinymoe.contracts import FFNOutput, FeedForwardSpec, ModelSpec, RoutingIntervention
from tinymoe.runtime.backbone import TransformerBackbone


SPEC = ModelSpec(23, 8, 2, 2, 4, 6, 0.0, FeedForwardSpec("dense", 12, 0, 0, 0, 0.0))


class Delta(nn.Module):
    def __init__(self, spec, width):
        super().__init__()
        self.loss = None
        self.intervention = None

    def forward(self, x, *, routing_intervention=None):
        self.intervention = routing_intervention
        return FFNOutput(torch.ones_like(x), self.loss, None)


def test_backbone_works_with_deterministic_factory_without_importing_core():
    model = TransformerBackbone(SPEC, Delta)
    out = model(torch.arange(6).unsqueeze(0))
    assert out.logits.shape == (1, 6, 23)
    assert out.auxiliary_losses == () and out.routing_traces == (None, None)
    assert model.embedding.weight is model.lm_head.weight
    assert model.blocks[0].ffn is not model.blocks[1].ffn
    x = torch.randn(2, 2, 6, 4)
    rotated = model.blocks[0].attention.rotate(x)
    torch.testing.assert_close(x.norm(dim=-1), rotated.norm(dim=-1))
    torch.testing.assert_close(x[:, :, 0], rotated[:, :, 0])
    assert not torch.equal(x[:, :, 1], rotated[:, :, 1])


def test_changing_future_tokens_does_not_change_earlier_logits():
    model = TransformerBackbone(SPEC, Delta).eval()
    x = torch.arange(6).repeat(2, 1)
    y = model(x).logits
    x[:, 3:] += 5
    z = model(x).logits
    torch.testing.assert_close(y[:, :3], z[:, :3])
    assert not torch.equal(y[:, 3:], z[:, 3:])


def test_block_adds_outer_residual_and_aggregates_layer_auxiliary_losses():
    model = TransformerBackbone(SPEC, Delta)
    for i, block in enumerate(model.blocks):
        nn.init.zeros_(block.attention.proj.weight)
        block.ffn.loss = torch.tensor(float(i + 1), requires_grad=True)
    x = torch.randn(2, 4, 8)
    torch.testing.assert_close(model.blocks[0](x)[0], x + 1)
    losses = model(torch.arange(4)[None]).auxiliary_losses
    assert [v.item() for v in losses] == [1, 2]
    torch.stack(losses).mean().backward()
    assert all(v.grad == 0.5 for v in losses)


def test_routing_intervention_reaches_every_moe_block_ffn():
    model = TransformerBackbone(SPEC, Delta).eval()
    probe = RoutingIntervention(disabled_top_r=2)
    model(torch.arange(4)[None], routing_intervention=probe)
    assert all(b.ffn.intervention is probe for b in model.blocks)
