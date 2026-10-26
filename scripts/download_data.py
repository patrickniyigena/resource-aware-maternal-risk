"""Acquire pinned data with ``python scripts/download_data.py``."""

import logging

from maternal_risk.acquisition import acquire


def main() -> None:
    """Configure console logging and verify or download all source files."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    acquire()


if __name__ == "__main__":
    main()
