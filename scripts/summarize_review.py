"""Verify Phase 5, freeze test recipes, and regenerate its evidence note."""

from maternal_risk.review_reporting import write_review_report


def main() -> None:
    """Write the review handoff without evaluating held-out records."""
    print(write_review_report())


if __name__ == "__main__":
    main()
