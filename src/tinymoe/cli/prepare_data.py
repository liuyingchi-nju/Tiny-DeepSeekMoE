"""Prepare pinned TinyStories token streams."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from tinymoe.data.streams import prepare_token_streams


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Encode TinyStories into deterministic uint16 token streams."
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-tokens", type=int, default=40_000_000)
    parser.add_argument("--validation-dev-tokens", type=int, default=1_000_000)
    parser.add_argument("--validation-test-tokens", type=int, default=1_000_000)
    args = parser.parse_args(argv)

    prepared = prepare_token_streams(
        args.output_dir,
        train_tokens=args.train_tokens,
        validation_dev_tokens=args.validation_dev_tokens,
        validation_test_tokens=args.validation_test_tokens,
    )
    print(f"train: {prepared.train_tokens} tokens, sha256={prepared.train_sha256}")
    print(
        "validation_dev: "
        f"{prepared.validation_dev_tokens} tokens, "
        f"sha256={prepared.validation_dev_sha256}"
    )
    print(
        "validation_test: "
        f"{prepared.validation_test_tokens} tokens, "
        f"sha256={prepared.validation_test_sha256}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
