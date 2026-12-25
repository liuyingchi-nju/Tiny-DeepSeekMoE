"""Tokenizer boundary tests; owned by C."""

from itertools import islice

from tinymoe.data.tokenizer import Gpt2Tokenizer


def test_round_trip_uses_pinned_gpt2_bpe_and_explicit_eos_between_documents():
    tokenizer = Gpt2Tokenizer()

    assert tokenizer.encode_document("Hello world") == [15496, 995]
    assert tokenizer.decode([15496, 995]) == "Hello world"
    assert tokenizer.encode_document("Hello, world!") == [15496, 11, 995, 0]
    assert tokenizer.decode([15496, 11, 995, 0]) == "Hello, world!"

    first = tokenizer.encode_document("Hello world")
    second = tokenizer.encode_document("Hello, world!")
    stream = tokenizer.encode_documents(["Hello world", "Hello, world!"])

    assert list(stream) == first + [50256] + second


def test_document_encoding_does_not_add_implicit_special_tokens():
    tokenizer = Gpt2Tokenizer()
    plain = tokenizer.encode_document("Hello world")

    assert 50256 not in plain
    assert plain == [15496, 995]

    consumed = []

    def documents():
        for index in range(100):
            consumed.append(index)
            yield "Hello world"

    stream = iter(tokenizer.encode_documents(documents()))
    assert list(islice(stream, len(plain))) == plain

    # EOS is inserted by the document stream, not inside encode_document.
    assert len(consumed) == 1
    assert next(stream) == 50256
