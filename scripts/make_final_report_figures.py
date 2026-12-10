"""Generate the two final-report figures from existing project artifacts."""

from maternal_risk.final_report_figures import make_final_figures


def main() -> None:
    """Write report figures without rerunning model experiments."""
    make_final_figures()


if __name__ == "__main__":
    main()
