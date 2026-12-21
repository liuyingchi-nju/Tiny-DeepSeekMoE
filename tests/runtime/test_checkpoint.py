import pytest
import torch
from torch import nn

from tinymoe.runtime.checkpoint import CheckpointMetadata, load_checkpoint, save_checkpoint


META = CheckpointMetadata("smoke", 1, 8, "cfg", "commit", "data")


def test_checkpoint_round_trip_restores_model_optimizer_scaler_and_metadata(tmp_path):
    model = nn.Linear(3, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    model(torch.ones(2, 3)).sum().backward()
    optimizer.step()
    scaler = nn.Linear(1, 1)
    path = tmp_path / "checkpoints/state.pt"
    save_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        scaler=scaler,
        metadata=META,
        extra_state={"position": 8},
    )
    restored, scale = nn.Linear(3, 1), nn.Linear(1, 1)
    opt = torch.optim.AdamW(restored.parameters())
    meta, extra = load_checkpoint(path, model=restored, optimizer=opt, scaler=scale)
    assert meta == META and extra == {"position": 8}
    torch.testing.assert_close(restored.state_dict(), model.state_dict())
    torch.testing.assert_close(scale.state_dict(), scaler.state_dict())
    torch.testing.assert_close(opt.state_dict(), optimizer.state_dict())


def test_checkpoint_rejects_incompatible_identity_or_corrupt_payload(tmp_path):
    path = tmp_path / "state.pt"
    original, target = nn.Linear(2, 1), nn.Linear(2, 1)
    before = target.weight.detach().clone()
    save_checkpoint(
        path,
        model=original,
        optimizer=torch.optim.AdamW(original.parameters()),
        scaler=None,
        metadata=META,
    )
    with pytest.raises(ValueError, match="run_id"):
        load_checkpoint(path, model=target, expected_identity={"run_id": "another"})
    with pytest.raises(ValueError, match="model"):
        load_checkpoint(path, model=nn.Linear(4, 1))
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="Invalid checkpoint"):
        load_checkpoint(path, model=target)
    torch.testing.assert_close(target.weight, before)
