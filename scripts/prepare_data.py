"""Prepare protocol v1 with ``python scripts/prepare_data.py``."""

import json

from maternal_risk.protocol import prepare_protocol


def main() -> None:
    """Write or verify frozen cohorts and report aggregate split counts."""
    print(json.dumps(prepare_protocol(), indent=2))


if __name__ == "__main__":
    main()
