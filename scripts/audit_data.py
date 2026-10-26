"""Generate aggregate EDA with ``python scripts/audit_data.py``."""

import json

from maternal_risk.audit import run_audit


def main() -> None:
    """Write audit artifacts and display their machine-readable summary."""
    print(json.dumps(run_audit(), indent=2))


if __name__ == "__main__":
    main()
