"""User-facing entry point for fixed-seed all-condition campaigns."""

from __future__ import annotations

import os
import sys

from run_missing_seed42_experiments import main


if __name__ == "__main__":
    exit_code = main()
    if exit_code:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(exit_code)
