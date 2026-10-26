"""Execute nested calibration and grouped explanations for Phase 5."""

import argparse
import logging

from maternal_risk.review_explanations import run_review_explanations
from maternal_risk.review_training import run_review_calibration


def main() -> None:
    """Run the requested review stage, leaving all test partitions reserved."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=["all", "calibration", "explanations"],
        default="all",
    )
    stage = parser.parse_args().stage
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if stage in {"all", "calibration"}:
        run_review_calibration()
    if stage in {"all", "explanations"}:
        run_review_explanations()
    print("Completed development review stage:", stage)


if __name__ == "__main__":
    main()
