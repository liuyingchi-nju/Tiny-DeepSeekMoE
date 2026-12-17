"""Allow ``python -m tinymoe`` after the CLI implementation exists."""

from tinymoe.cli.main import main


if __name__ == "__main__":
    raise SystemExit(main())
