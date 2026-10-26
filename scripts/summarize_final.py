"""Generate final aggregate tables and publication figures."""

from maternal_risk.final_reporting import summarize_final


def main() -> None:
    """Verify final evidence and regenerate its presentation artifacts."""
    for path in summarize_final():
        print(path)


if __name__ == "__main__":
    main()
