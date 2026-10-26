"""Run development CV baselines with python scripts/train_baselines.py."""

import logging

from maternal_risk.training import run_baselines


def main() -> None:
    """Run configured baselines and print aggregate development results."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    print(run_baselines().to_string(index=False))


if __name__ == "__main__":
    main()
