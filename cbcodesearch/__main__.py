"""`python -m cbcodesearch`: same entry point as the `cbcodesearch` console script."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
