"""Packed token-stream data interfaces."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from torch import Tensor
from torch.utils.data import Dataset


@dataclass(frozen=True, slots=True)
class PreparedTokenStreams:
    """Locations and counts produced by deterministic data preparation."""

    train_path: Path
    validation_dev_path: Path
    validation_test_path: Path
    train_tokens: int
    validation_dev_tokens: int
    validation_test_tokens: int
    train_sha256: str
    validation_dev_sha256: str
    validation_test_sha256: str


def prepare_token_streams(
    output_dir: Path,
    *,
    train_tokens: int,
    validation_dev_tokens: int,
    validation_test_tokens: int,
) -> PreparedTokenStreams:
    """Create the three uint16 packed streams from the pinned TinyStories data."""
    # TODO(C-DATA-PREP): encode documents, insert EOS, enforce split boundaries,
    # write uint16 files and return their hashes and counts.
    raise NotImplementedError("TODO(C-DATA-PREP): implement prepare_token_streams")


class PackedTokenDataset(Dataset[tuple[Tensor, Tensor]]):
    """Serve next-token windows from one packed token stream."""

    def __init__(
        self,
        bin_path: Path,
        *,
        context_length: int,
        max_windows: int | None = None,
    ) -> None:
        super().__init__()
        # TODO(C-DATASET): memory-map/read tokens and define valid window offsets.
        raise NotImplementedError("TODO(C-DATASET): implement PackedTokenDataset")

    def __len__(self) -> int:
        # TODO(C-DATASET): return the deterministic number of complete windows.
        raise NotImplementedError("TODO(C-DATASET): implement PackedTokenDataset.__len__")

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        """Return one input/target pair, each with shape ``[context_length]``."""
        # TODO(C-DATASET): return the input window and its one-token-shifted target.
        raise NotImplementedError("TODO(C-DATASET): implement PackedTokenDataset.__getitem__")
