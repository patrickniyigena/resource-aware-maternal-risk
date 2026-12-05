"""Launch the custom research dashboard on the local machine."""

import argparse

import uvicorn


def main() -> None:
    """Start the loopback API and static interface with an optional port."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run("maternal_risk.web_api:app", host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
