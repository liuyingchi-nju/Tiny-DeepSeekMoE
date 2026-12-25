"""GPT-2 tokenizer boundary used by packed-stream preparation."""

from __future__ import annotations

from collections.abc import Iterable

import tiktoken


class Gpt2Tokenizer:
    """Thin project-owned interface around the pinned GPT-2 BPE tokenizer."""

    encoding_name = "gpt2"
    vocabulary_size = 50257
    eos_token_id = 50256

    def __init__(self) -> None:
        self._encoding = tiktoken.get_encoding(self.encoding_name)
        if self._encoding.n_vocab != self.vocabulary_size:
            raise RuntimeError(
                "Unexpected GPT-2 vocabulary size: "
                f"{self._encoding.n_vocab} != {self.vocabulary_size}"
            )

    def encode_document(self, text: str) -> list[int]:
        """Encode ordinary story text without implicit special tokens."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        return list(self._encoding.encode_ordinary(text))

    def encode_documents(self, documents: Iterable[str]) -> Iterable[int]:
        """Yield document tokens separated by EOS 50256 up to the caller's budget."""
        iterator = iter(documents)
        try:
            document = next(iterator)
        except StopIteration:
            return

        while True:
            yield from self.encode_document(document)
            try:
                document = next(iterator)
            except StopIteration:
                return
            # Look ahead before emitting EOS so streams contain separators, not
            # a trailing empty document.
            yield self.eos_token_id

    def decode(self, token_ids: Iterable[int]) -> str:
        """Decode tokens for qualitative inspection only."""
        return self._encoding.decode(list(token_ids))
