#!/usr/bin/env python3
"""Compatibility entry point for HLD-Detector.

Use ``hld --help`` after installing the package, or invoke this file directly
from a source checkout with ``python main.py --help``.
"""

from pathlib import Path
import sys

# Permit ``python main.py`` from a source checkout without an editable install.
sys.path.insert(0, str(Path(__file__).parent / "src"))

from hld_detector.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
