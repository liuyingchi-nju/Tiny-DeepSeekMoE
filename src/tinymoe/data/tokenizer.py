"""GPT-2 tokenizer boundary used by packed-stream preparation."""

from __future__ import annotations

from collections.abc import Iterable


class Gpt2Tokenizer:
    """Thin project-owned interface around the pinned GPT-2 BPE tokenizer."""

    def __init__(self) -> None:
        # TODO(C-TOKENIZER): load/pin the tokenizer and record its version metadata.
        raise NotImplementedError("TODO(C-TOKENIZER): implement Gpt2Tokenizer")

    def encode_document(self, text: str) -> list[int]:
        """Encode ordinary story text without implicit special tokens."""
        # TODO(C-TOKENIZER): encode exactly one document.
        raise NotImplementedError("TODO(C-TOKENIZER): implement encode_document")

    def encode_documents(self, documents: Iterable[str]) -> Iterable[int]:
        """Yield document tokens separated by EOS 50256 up to the caller's budget."""
        # TODO(C-TOKENIZER): preserve document boundaries with the explicit EOS.
        raise NotImplementedError("TODO(C-TOKENIZER): implement encode_documents")

    def decode(self, token_ids: Iterable[int]) -> str:
        """Decode tokens for qualitative inspection only."""
        # TODO(C-TOKENIZER): decode ids without adding unrecorded special tokens.
        raise NotImplementedError("TODO(C-TOKENIZER): implement decode")
