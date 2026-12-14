#!/usr/bin/env python3
"""Top-level CLI entry point for V1-SpinAware ASE magnetic-moment energy prediction."""

import sys
from ase_spin_tool.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
