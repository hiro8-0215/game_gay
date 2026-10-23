"""Validate both pre-registered Mancala variants in isolated processes."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def main():
    base_dir = Path(__file__).resolve().parent
    validator = base_dir / "validate_mancala_protocol.py"
    for pits in (4, 6):
        environment = os.environ.copy()
        environment.update({
            "AZ_GAME": "mancala",
            "AZ_SIZE": str(pits),
            "AZ_SEED": "42",
            "AZ_NUM_ITERS": "200",
            "AZ_ONLINE_EVAL": "off",
        })
        print(f"\n===== Validating Kalah({pits},4) =====", flush=True)
        subprocess.run(
            [sys.executable, "-B", str(validator)],
            cwd=base_dir,
            env=environment,
            check=True,
        )
    print("\nBoth Mancala protocol variants passed.", flush=True)


if __name__ == "__main__":
    main()
