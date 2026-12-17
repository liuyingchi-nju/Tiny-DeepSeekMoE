"""Tokenizer boundary tests; owned by C."""


def test_round_trip_uses_pinned_gpt2_bpe_and_explicit_eos_between_documents():
    # TODO(C-TEST-TOKENIZER): use tiny known strings and verify exact token facts.
    raise NotImplementedError


def test_document_encoding_does_not_add_implicit_special_tokens():
    # TODO(C-TEST-TOKENIZER): isolate caller-controlled separators from tokenizer defaults.
    raise NotImplementedError
