"""Packed-stream data tests; owned by C."""

from __future__ import annotations

import hashlib
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from tinymoe.data import streams
from tinymoe.data.streams import PackedTokenDataset, prepare_token_streams
from tinymoe.data.tokenizer import Gpt2Tokenizer


EOS = 50256


def _write_tokens(path: Path, tokens: list[int]) -> None:
    np.asarray(tokens, dtype="<u2").tofile(path)


def _sha256_uint16(tokens: list[int]) -> str:
    return hashlib.sha256(np.asarray(tokens, dtype="<u2").tobytes()).hexdigest()


class _FakeDataset:
    def __init__(self, documents: list[str]) -> None:
        self._documents = documents

    def __iter__(self):
        return iter(self._documents)

    def take(self, count: int):
        return _FakeDataset(self._documents[:count])


def test_preparation_respects_exact_split_boundaries_counts_and_hashes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    encoded = {
        "train-a": [1, 2, 3],
        "train-b": [4, 5, 6],
        "val-a": [101, 102],
        "val-b": [103, 104],
        "val-c": [105, 106],
    }
    calls: list[tuple[str, str]] = []

    def fake_init(self) -> None:
        self._test_only = True

    def fake_encode_document(self, text: str) -> list[int]:
        assert getattr(self, "_test_only", False)
        return list(encoded[text])

    def fake_encode_documents(self, documents):
        for document in documents:
            yield from fake_encode_document(self, document)
            yield EOS

    def fake_load_dataset(name: str, *args, **kwargs):
        assert name == "roneneldan/TinyStories"
        split = kwargs.get("split")
        calls.append((name, split))
        if split == "train":
            return _FakeDataset(["train-a", "train-b"])
        if split == "validation":
            return _FakeDataset(["val-a", "val-b", "val-c"])
        raise AssertionError(f"Unexpected split: {split!r}")

    monkeypatch.setattr(Gpt2Tokenizer, "__init__", fake_init)
    monkeypatch.setattr(Gpt2Tokenizer, "encode_document", fake_encode_document)
    monkeypatch.setattr(Gpt2Tokenizer, "encode_documents", fake_encode_documents)

    fake_datasets = types.ModuleType("datasets")
    fake_datasets.load_dataset = fake_load_dataset
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)
    if hasattr(streams, "datasets"):
        monkeypatch.setattr(streams, "datasets", fake_datasets)
    if hasattr(streams, "load_dataset"):
        monkeypatch.setattr(streams, "load_dataset", fake_load_dataset)

    expected_train = [1, 2, 3, EOS, 4, 5, 6]
    expected_dev = [101, 102, EOS]
    expected_test = [103, 104, EOS, 105, 106]

    first = prepare_token_streams(
        tmp_path / "first",
        train_tokens=len(expected_train),
        validation_dev_tokens=len(expected_dev),
        validation_test_tokens=len(expected_test),
    )
    second = prepare_token_streams(
        tmp_path / "second",
        train_tokens=len(expected_train),
        validation_dev_tokens=len(expected_dev),
        validation_test_tokens=len(expected_test),
    )

    expected = (
        (first.train_path, expected_train, first.train_tokens, first.train_sha256),
        (
            first.validation_dev_path,
            expected_dev,
            first.validation_dev_tokens,
            first.validation_dev_sha256,
        ),
        (
            first.validation_test_path,
            expected_test,
            first.validation_test_tokens,
            first.validation_test_sha256,
        ),
    )
    for path, tokens, count, digest in expected:
        assert path.parent == tmp_path / "first"
        assert path.read_bytes() == np.asarray(tokens, dtype="<u2").tobytes()
        assert count == len(tokens)
        assert digest == _sha256_uint16(tokens)

    assert first.train_sha256 == second.train_sha256
    assert first.validation_dev_sha256 == second.validation_dev_sha256
    assert first.validation_test_sha256 == second.validation_test_sha256
    assert second.train_path.read_bytes() == np.asarray(
        expected_train, dtype="<u2"
    ).tobytes()
    assert sum(call[1] == "train" for call in calls) == 2


def test_windows_are_one_token_shifted_and_never_cross_split_boundaries(
    tmp_path: Path,
):
    train_tokens = list(range(10, 19))
    dev_tokens = list(range(110, 119))
    train_path = tmp_path / "train.bin"
    dev_path = tmp_path / "validation_dev.bin"
    _write_tokens(train_path, train_tokens)
    _write_tokens(dev_path, dev_tokens)

    for path, tokens, base in (
        (train_path, train_tokens, 10.0),
        (dev_path, dev_tokens, 110.0),
    ):
        dataset = PackedTokenDataset(path, context_length=4)
        assert len(dataset) == 2

        for index in range(len(dataset)):
            inputs, targets = dataset[index]
            expected_inputs = torch.tensor(
                tokens[index * 4 : index * 4 + 4], dtype=torch.long
            )
            expected_targets = torch.tensor(
                tokens[index * 4 + 1 : index * 4 + 5], dtype=torch.long
            )
            assert inputs.dtype == torch.long
            assert targets.dtype == torch.long
            assert torch.equal(inputs, expected_inputs)
            assert torch.equal(targets, expected_targets)
            assert torch.equal(targets[:-1], inputs[1:])
            assert float(inputs.min()) >= base
            assert float(inputs.max()) < base + len(tokens)

    limited = PackedTokenDataset(train_path, context_length=4, max_windows=1)
    assert len(limited) == 1
    assert torch.equal(limited[0][0], torch.tensor(train_tokens[:4]))


def test_dataset_rejects_out_of_range_offsets_and_insufficient_storage(
    tmp_path: Path,
):
    valid_path = tmp_path / "valid.bin"
    _write_tokens(valid_path, list(range(9)))
    dataset = PackedTokenDataset(valid_path, context_length=4)

    with pytest.raises(IndexError):
        _ = dataset[len(dataset)]
    with pytest.raises(IndexError):
        _ = dataset[len(dataset) + 7]

    too_short = tmp_path / "too_short.bin"
    _write_tokens(too_short, list(range(4)))
    with pytest.raises(ValueError):
        PackedTokenDataset(too_short, context_length=4)

    with pytest.raises(ValueError):
        PackedTokenDataset(valid_path, context_length=4, max_windows=0)
