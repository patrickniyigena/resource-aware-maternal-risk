"""Run or verify the frozen final held-out evaluation."""

from maternal_risk.final_evaluation import run_final_evaluation


def main() -> None:
    """Evaluate frozen recipes once, or verify the completed artifacts."""
    result = run_final_evaluation()
    print("Final evaluation:", result["status"])


if __name__ == "__main__":
    main()
