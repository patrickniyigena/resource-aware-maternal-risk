"""Execute the EDA notebook using this Python executable; save only on success."""
import json
import sys
import tempfile
from pathlib import Path
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    path = ROOT / "notebooks/01_data_audit_eda.ipynb"
    notebook = nbformat.read(path, as_version=4)
    with tempfile.TemporaryDirectory(prefix="maternal-kernel-") as folder:
        kernel = Path(folder) / "maternal-eda"
        kernel.mkdir()
        (kernel / "kernel.json").write_text(json.dumps({"argv":[sys.executable,"-m","ipykernel_launcher","-f","{connection_file}"],"display_name":"Maternal EDA","language":"python"}),encoding="utf-8")
        manager = KernelManager(kernel_name="maternal-eda", kernel_spec_manager=KernelSpecManager(kernel_dirs=[folder]))
        NotebookClient(notebook, km=manager, timeout=180, resources={"metadata":{"path":str(ROOT)}}).execute()
    nbformat.write(notebook, path)
    print("Executed and saved", path.relative_to(ROOT))
