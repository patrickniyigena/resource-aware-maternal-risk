"""Execute the EDA notebook with the active Python interpreter."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import nbformat
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Execute the EDA notebook and save it only after all cells pass."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--notebook",
        type=Path,
        default=Path("notebooks/01_data_audit_eda.ipynb"),
        help="Repository-relative notebook to execute.",
    )
    path = ROOT / parser.parse_args().notebook
    notebook = nbformat.read(path, as_version=4)
    with tempfile.TemporaryDirectory(prefix="maternal-kernel-") as folder:
        kernel = Path(folder) / "maternal-eda"
        kernel.mkdir()
        (kernel / "kernel.json").write_text(
            json.dumps(
                {
                    "argv": [
                        sys.executable,
                        "-m",
                        "ipykernel_launcher",
                        "-f",
                        "{connection_file}",
                    ],
                    "display_name": "Maternal EDA",
                    "language": "python",
                }
            ),
            encoding="utf-8",
        )
        manager = KernelManager(
            kernel_name="maternal-eda",
            kernel_spec_manager=KernelSpecManager(kernel_dirs=[folder]),
        )
        NotebookClient(
            notebook,
            km=manager,
            timeout=180,
            resources={"metadata": {"path": str(ROOT)}},
        ).execute()
    nbformat.write(notebook, path)
    print("Executed and saved", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
