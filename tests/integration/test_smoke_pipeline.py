"""Synthetic pipeline checks, with the concrete FFNs included when A is present."""

import json
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import TensorDataset

from tinymoe import core
from tinymoe.cli import benchmark
from tinymoe.cli.main import main
from tinymoe.contracts import FFNOutput, FeedForwardSpec, ModelSpec, RoutingTrace
from tinymoe.runtime.backbone import TransformerBackbone
from tinymoe.runtime.checkpoint import load_checkpoint
from tinymoe.runtime.config import ExperimentSpecs, TrainingSpec, load_experiment_specs
from tinymoe.runtime.manifest import load_experiment_matrix
from tinymoe.runtime.seeding import set_global_seeds
from tinymoe.runtime.trainer import Trainer

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


class ContractFFN(nn.Module):
    """Small test double for the independent runtime branch."""

    def __init__(self, spec, width):
        super().__init__()
        self.spec = spec
        self.proj = nn.Linear(width, width, bias=False)
        if spec.routed_experts:
            self.router = nn.Linear(width, spec.routed_experts, bias=False)

    def forward(self, x, *, routing_intervention=None):
        delta = self.proj(x)
        if not self.spec.routed_experts:
            return FFNOutput(delta, None, None)
        probs = self.router(x.flatten(0, 1)).softmax(-1)
        weights, ids = probs.topk(self.spec.routed_top_k)
        trace = RoutingTrace(probs.detach(), ids, weights.detach())
        return FFNOutput(delta, self.spec.balance_alpha * probs.square().mean(), trace)


factories = [pytest.param(ContractFFN, id="contract")]
if hasattr(core, "build_feed_forward"):
    factories.append(pytest.param(core.build_feed_forward, id="core"))


@pytest.mark.parametrize("factory", factories)
@pytest.mark.parametrize("group", ["dense", "deepseekmoe_full"])
def test_dense_and_full_complete_short_forward_backward_update_and_restore(tmp_path, factory, group):
    set_global_seeds(1337)
    dense = group == "dense"
    ff = (
        FeedForwardSpec("dense", 16, 0, 0, 0, 0.0)
        if dense
        else FeedForwardSpec("shared_and_routed_moe", 4, 1, 5, 3, 0.01)
    )
    spec = ModelSpec(23, 8, 2, 2, 4, 4, 0.0, ff)
    model = TransformerBackbone(spec, factory)
    training = TrainingSpec(
        (1337,),
        2,
        2,
        3,
        0.01,
        1,
        0.1,
        0.01,
        (0.9, 0.95),
        1.0,
        "fp32",
        2,
        monitor_tokens=16,
        monitor_interval_steps=2,
    )
    tokens = torch.arange(49) % 23
    data = TensorDataset(tokens[:-1].view(-1, 4), tokens[1:].view(-1, 4))
    trainer = Trainer(
        model=model,
        specs=ExperimentSpecs(spec, training, group, "synthetic"),
        dataset=data,
        validation_dataset=data,
        run_id="smoke",
        seed=1337,
        output_dir=tmp_path,
    )
    x, y = trainer.next_batch()
    assert torch.equal(x[:, 1:], y[:, :-1])
    initial = model.embedding.weight.detach().clone()
    result = trainer.run()
    assert result.completed_steps == 3 and result.consumed_tokens == 48
    assert not torch.equal(initial, model.embedding.weight)
    assert model.blocks[0].attention.qkv.weight.grad.norm() > 0
    out = model(x)
    assert len(out.auxiliary_losses) == (0 if dense else 2)
    for trace in out.routing_traces:
        if dense:
            assert trace is None
        else:
            assert trace.selected_indices.shape == (16, 3) and not trace.probabilities.requires_grad
            assert any(
                p.grad is not None and p.grad.norm() > 0
                for p in model.blocks[0].ffn.router.parameters()
            )
    restored = TransformerBackbone(spec, factory)
    meta, _ = load_checkpoint(result.final_checkpoint, model=restored)
    assert meta.run_id == "smoke" and meta.tokens_seen == 48
    torch.testing.assert_close(restored(x).logits, out.logits)


def test_smoke_artifacts_are_never_registered_as_formal_results(tmp_path, monkeypatch, capsys):
    matrix = CONFIGS / "experiment_matrix.csv"
    before = matrix.read_bytes()
    assert not {"smoke", "pilot"} & {r.run_id for r in load_experiment_matrix(matrix)}
    monkeypatch.chdir(tmp_path)
    data = torch.arange(8193) % 16
    windows = TensorDataset(data[:-1].view(-1, 256), data[1:].view(-1, 256))
    monkeypatch.setattr(benchmark, "PackedTokenDataset", lambda *a, **kw: windows)
    tiny = ModelSpec(16, 8, 1, 2, 4, 256, 0.0, FeedForwardSpec("dense", 16, 0, 0, 0, 0.0))
    monkeypatch.setattr(benchmark, "build_model", lambda spec: TransformerBackbone(tiny, ContractFFN))
    assert (
        main(
            [
                "benchmark",
                "--common",
                str(CONFIGS / "common.yaml"),
                "--group",
                str(CONFIGS / "groups/dense.yaml"),
                "--train-bin",
                "unused",
                "--steps",
                "1",
                "--warmup-steps",
                "0",
                "--learning-rate",
                "0.0003",
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert (
        not result["formal"] and result["tokens_per_step"] == 8192 and result["tokens_per_second"] > 0
    )
    assert not list(tmp_path.iterdir()) and matrix.read_bytes() == before


if hasattr(core, "build_feed_forward"):

    @pytest.mark.parametrize("path", sorted((CONFIGS / "groups").glob("*.yaml")), ids=lambda p: p.stem)
    def test_concrete_parameter_counts(path):
        spec = load_experiment_specs(CONFIGS / "common.yaml", path, pilot_learning_rate=0.0003).model
        with torch.device("meta"):
            model = TransformerBackbone(spec, core.build_feed_forward)
        f = spec.feed_forward
        total = sum(p.numel() for p in model.parameters())
        expected = 29_900_000 if f.kind == "dense" else 51_000_000
        assert abs(total - expected) < 200_000
        expert_params = sum(
            p.numel()
            for b in model.blocks
            for name, p in b.ffn.named_parameters()
            if "router" not in name
        )
        active = (
            expert_params
            * (f.shared_experts + f.routed_top_k or 1)
            // (f.shared_experts + f.routed_experts or 1)
        )
        assert active == 3 * 384 * 1024 * 6
