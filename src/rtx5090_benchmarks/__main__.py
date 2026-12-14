"""Module entry point for python -m rtx5090_benchmarks."""
from __future__ import annotations

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
