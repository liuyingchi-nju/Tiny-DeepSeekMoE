"""Packed token-stream data interfaces."""

from __future__ import annotations

import hashlib
import itertools
import os
import operator
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

from tinymoe.data.tokenizer import Gpt2Tokenizer


DATASET_NAME = "roneneldan/TinyStories"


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
    requested = {
        "train": operator.index(train_tokens),
        "validation_dev": operator.index(validation_dev_tokens),
        "validation_test": operator.index(validation_test_tokens),
    }
    if any(count <= 0 for count in requested.values()):
        raise ValueError("all requested token counts must be positive")

    # Import lazily so tokenizer/dataset unit tests and CPU-only utilities do not
    # require the HuggingFace dataset stack unless data preparation is invoked.
    try:
        import datasets
    except ImportError as error:
        raise RuntimeError(
            "prepare_token_streams requires the 'datasets' package from requirements.txt"
        ) from error

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = Gpt2Tokenizer()

    train_documents = datasets.load_dataset(
        DATASET_NAME, split="train", streaming=True
    )
    validation_documents = datasets.load_dataset(
        DATASET_NAME, split="validation", streaming=True
    )

    train_values = _take_tokens(
        _token_stream(train_documents, tokenizer),
        requested["train"],
        split_name="train",
    )
    validation_values = _take_tokens(
        _token_stream(validation_documents, tokenizer),
        requested["validation_dev"] + requested["validation_test"],
        split_name="validation",
    )
    dev_count = requested["validation_dev"]
    dev_values = validation_values[:dev_count]
    test_values = validation_values[dev_count:]

    train_path, train_hash = _write_stream(output_dir / "train.bin", train_values)
    dev_path, dev_hash = _write_stream(
        output_dir / "validation_dev.bin", dev_values
    )
    test_path, test_hash = _write_stream(
        output_dir / "validation_test.bin", test_values
    )
    return PreparedTokenStreams(
        train_path=train_path,
        validation_dev_path=dev_path,
        validation_test_path=test_path,
        train_tokens=len(train_values),
        validation_dev_tokens=len(dev_values),
        validation_test_tokens=len(test_values),
        train_sha256=train_hash,
        validation_dev_sha256=dev_hash,
        validation_test_sha256=test_hash,
    )


def _document_text(document: Any) -> str:
    if isinstance(document, str):
        return document
    if isinstance(document, Mapping) and isinstance(document.get("text"), str):
        return document["text"]
    raise TypeError("dataset rows must be strings or mappings with a string 'text'")


def _token_stream(documents: Iterable[Any], tokenizer: Gpt2Tokenizer) -> Iterable[int]:
    texts = (_document_text(document) for document in documents)
    yield from tokenizer.encode_documents(texts)


def _take_tokens(stream: Iterable[int], count: int, *, split_name: str) -> np.ndarray:
    values = np.fromiter(
        itertools.islice(stream, count),
        dtype="<u2",
        count=count,
    )
    if len(values) != count:
        raise RuntimeError(
            f"{split_name} ended after {len(values)} tokens; {count} were requested"
        )
    if count and int(values.max()) >= 65536:
        raise RuntimeError("token id does not fit uint16")
    return values


def _write_stream(path: Path, values: np.ndarray) -> tuple[Path, str]:
    payload = np.asarray(values, dtype="<u2").tobytes()
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        with temporary.open("wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return path, hashlib.sha256(payload).hexdigest()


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
        context_length = operator.index(context_length)
        if context_length <= 0:
            raise ValueError("context_length must be positive")

        path = Path(bin_path)
        if not path.is_file():
            raise FileNotFoundError(path)
        size = path.stat().st_size
        if size % np.dtype("<u2").itemsize:
            raise ValueError("packed token file size must be a multiple of uint16")
        token_count = size // np.dtype("<u2").itemsize
        natural_windows = max(0, (token_count - 1) // context_length)
        if natural_windows == 0:
            raise ValueError(
                "packed token file needs at least context_length + 1 tokens"
            )

        if max_windows is not None:
            max_windows = operator.index(max_windows)
            if max_windows <= 0:
                raise ValueError("max_windows must be positive when provided")
            window_count = min(natural_windows, max_windows)
        else:
            window_count = natural_windows

        self._bin_path = path
        self._context_length = context_length
        self._window_count = window_count
        self._tokens = np.memmap(path, dtype="<u2", mode="r")

    def __len__(self) -> int:
        return self._window_count

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        """Return one input/target pair, each with shape ``[context_length]``."""
        index = operator.index(index)
        if index < 0:
            index += self._window_count
        if index < 0 or index >= self._window_count:
            raise IndexError("packed window index out of range")
        start = index * self._context_length
        stop = start + self._context_length
        inputs = np.array(self._tokens[start:stop], dtype=np.int64, copy=True)
        targets = np.array(self._tokens[start + 1 : stop + 1], dtype=np.int64, copy=True)
        return torch.from_numpy(inputs), torch.from_numpy(targets)
