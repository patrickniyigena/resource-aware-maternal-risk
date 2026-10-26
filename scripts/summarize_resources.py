"""Regenerate the Phase 4 aggregate evidence note from saved results."""

from maternal_risk.resource_reporting import write_resource_report


def main() -> None:
    """Write and print the location of the Phase 4 evidence note."""
    print(write_resource_report())


if __name__ == "__main__":
    main()
