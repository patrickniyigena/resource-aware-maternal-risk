"""Build the dataset-specific glucose dashboard model once."""

import argparse

from maternal_risk import tanzania_glucose
from maternal_risk.glucose_extension import train_glucose


def main() -> None:
    """Train on verified development rows without evaluating test data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", choices=("bangladesh", "tanzania"), default="bangladesh"
    )
    args = parser.parse_args()
    if args.dataset == "tanzania":
        tanzania_glucose.train_glucose()
    else:
        train_glucose()
    print("Glucose extension saved; frozen final artifacts unchanged.")


if __name__ == "__main__":
    main()
