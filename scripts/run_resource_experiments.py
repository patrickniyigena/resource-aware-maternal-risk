"""Run Phase 4 development experiments with frozen availability scenarios."""

import logging

from maternal_risk.resource_training import run_resources


def main() -> None:
    """Execute experiments and print the aggregate artifact location."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    summary = run_resources()
    print(f"Completed {len(summary)} model/scenario comparisons.")
    print("Aggregate results: results/resources/")


if __name__ == "__main__":
    main()
