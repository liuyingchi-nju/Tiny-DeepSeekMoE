import csv
import math

import pytest
import torch
from torch import nn
from torch.utils.data import TensorDataset

from tinymoe.contracts import BackboneOutput, FeedForwardSpec, ModelSpec
from tinymoe.runtime.config import ExperimentSpecs, TrainingSpec
from tinymoe.runtime.seeding import set_global_seeds
from tinymoe.runtime.trainer import Trainer


class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(8, 8)

    def forward(self, x):
        return BackboneOutput(self.embedding(x), (), (None,))


def make_trainer(path, accumulation=2, steps=6):
    set_global_seeds(1337)
    model = ModelSpec(8, 8, 1, 2, 4, 4, 0.0, FeedForwardSpec("dense", 8, 0, 0, 0, 0.0))
    config = TrainingSpec(
        (1337,),
        4 // accumulation,
        accumulation,
        steps,
        0.2,
        1,
        0.1,
        0.0,
        (0.9, 0.95),
        1.0,
        "fp32",
        2,
        monitor_tokens=16,
        monitor_interval_steps=2,
    )
    stream = torch.randint(8, (steps * 16 + 1,))
    data = TensorDataset(stream[:-1].view(-1, 4), stream[1:].view(-1, 4))
    return Trainer(
        model=TinyLM(),
        dataset=data,
        specs=ExperimentSpecs(model, config, "dense", "hash"),
        validation_dataset=data,
        run_id="tiny",
        seed=1337,
        output_dir=path,
    )


def test_fixed_small_batch_can_be_overfit_without_nan(tmp_path):
    trainer = make_trainer(tmp_path, steps=40)
    x = torch.arange(4).repeat(4, 1)
    y = (x + 1) % 4
    assert torch.equal(x[:, 1:], y[:, :-1])
    facts = [trainer.train_step((x, y)) for _ in range(40)]
    assert all(math.isfinite(r["language_loss"]) for r in facts)
    assert facts[-1]["language_loss"] < facts[0]["language_loss"] * 0.05
    assert facts[-1]["learning_rate"] == pytest.approx(0.02)
    assert torch.equal(trainer.model(x).logits.argmax(-1), y)


def test_gradient_accumulation_matches_equivalent_larger_batch(tmp_path):
    small, large = make_trainer(tmp_path), make_trainer(tmp_path, accumulation=1)
    a, b = small.train_step(small.next_batch()), large.train_step(large.next_batch())
    assert a["language_loss"] == pytest.approx(b["language_loss"])
    for p, q in zip(small.model.parameters(), large.model.parameters()):
        torch.testing.assert_close(p.grad, q.grad)
        torch.testing.assert_close(p, q)


def test_resume_continues_step_optimizer_state_and_data_position(tmp_path):
    full = make_trainer(tmp_path / "full")
    full.run()
    split = make_trainer(tmp_path / "split")
    stopped = split.run(stop_after=3)
    assert stopped.status == "stopped" and stopped.consumed_tokens == 48
    resumed = make_trainer(tmp_path / "split")
    before = resumed.model.embedding.weight.detach().clone()
    resumed.seed = 2025
    with pytest.raises(ValueError, match="seed"):
        resumed.resume(stopped.final_checkpoint)
    torch.testing.assert_close(resumed.model.embedding.weight, before)
    assert resumed.step == 0 and not resumed.optimizer.state
    resumed.seed = 1337
    resumed.resume(stopped.final_checkpoint)
    assert resumed.step == 3
    torch.testing.assert_close(resumed.next_batch(), split.next_batch())
    result = resumed.run()
    assert result.status == "completed" and result.completed_steps == 6 and result.consumed_tokens == 96
    torch.testing.assert_close(full.model.state_dict(), resumed.model.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(
        full.optimizer.state_dict(), resumed.optimizer.state_dict(), rtol=0, atol=0
    )
    with result.metrics_path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert [int(r["step"]) for r in rows if r["split"] == "train"] == list(range(1, 7))
    assert [int(r["step"]) for r in rows if r["split"] == "validation_dev"] == [2, 4, 6]
    assert (resumed.output_dir / "best_dev.pt").is_file()


def test_overflow_updates_are_counted_as_skipped_not_completed(tmp_path):
    trainer = make_trainer(tmp_path, steps=2)
    if not hasattr(torch.amp, "GradScaler"):
        pytest.skip("CPU GradScaler requires PyTorch 2.3+")
    trainer.scaler = torch.amp.GradScaler("cpu")
    original = trainer.model.embedding.weight.detach().clone()
    trainer.model.embedding.weight.register_hook(lambda g: torch.full_like(g, float("inf")))
    result = trainer.run()
    assert result.status == "failed" and result.completed_steps == 0 and trainer.skipped == 2
    assert result.consumed_tokens == 32 and not trainer.optimizer.state
    torch.testing.assert_close(original, trainer.model.embedding.weight)


def test_balance_loss_is_mean_and_only_used_during_training(tmp_path):
    trainer = make_trainer(tmp_path)
    model = trainer.model
    model.register_parameter("weight", nn.Parameter(torch.tensor(1.0)))
    model.forward = lambda x: BackboneOutput(
        model.embedding(x), (model.weight, 3 * model.weight), (None, None)
    )
    expected = trainer.validation_loss()
    result = trainer.train_step(trainer.next_batch())
    assert result["balance_loss_mean"] == 2.0
    assert result["language_loss"] == pytest.approx(expected)
    assert model.weight.grad.item() * result["grad_norm"] == pytest.approx(2.0, abs=2e-6)
