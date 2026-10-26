# Python coding standards

Use [PEP 8](https://peps.python.org/pep-0008/) for naming/layout and [Google's Python guide](https://google.github.io/styleguide/pyguide.html) for function contracts and docstrings. Project conventions below resolve differences between guides; passing tools does not establish compliance with every recommendation in either guide.

## Required conventions

- Four-space indentation, descriptive snake_case names, ordered imports, and 79-character code lines. Let Ruff format code and notebook cells. Wrap prose docstrings manually when needed.
- Annotate parameters and return values for all functions, including CLI entry points and tests. Use TypedDict for stable dictionary schemas. Use `Any` only for genuinely heterogeneous boundaries; the nested JSON audit summaries are one documented case.
- Public functions need a summary and useful Args, Returns, and Raises sections. Explain units, index alignment, mutation, and limitations when they affect callers. Avoid repeating obvious implementation details.
- Keep modules focused. Scientific calculations belong in the package, display/narrative code in notebooks, and command orchestration in scripts. Install the package in editable mode instead of changing import paths.
- Use logging for library progress and print for intentional CLI output. Close resources with context managers, preserve actionable exceptions, and never silently overwrite an invalid source file.
- Tests should protect behavior and scientific assumptions, using synthetic records or temporary files. Do not needlessly download datasets in unit tests.
- Keep raw data immutable. Changes to labels, exclusions, measurement units, or missingness semantics require an explicit documented decision and suitable validation.

## Development setup

From the repository root in PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m pip install -e .
```

Select `.venv` as the VS Code notebook kernel. On Linux/macOS, activate with `source .venv/bin/activate`.

## Quality checks

```powershell
python -m ruff check .
python -m ruff format --check .
python -m mypy
python -m unittest discover -s tests -v
```

To apply formatting, use `python -m ruff format .`. Review automatic fixes before committing. Ruff checks Python files and notebook code cells, including imports, docstrings, and annotation presence. Mypy checks `src/`, `scripts/`, and `tests/`; it does not statically check notebook cells. Notebook correctness is checked by execution.

For changes affecting analysis:

```powershell
python scripts/download_data.py
python scripts/audit_data.py
python scripts/run_eda.py
```

Compare `results/audit/` with the previous commit. A style-only refactor must preserve aggregate results. Visually review plots if plotting code changes. GitHub Actions runs the lint, format, typing, and synthetic unit tests without downloading patient data; local notebook execution remains a separate check.

## Review of the initial implementation

The initial code lacked annotations on most functions, had sparse API documentation, compressed statements, manual import-path manipulation, and no enforceable style configuration. The review adds typed contracts, documents public APIs, formats code/notebooks, introduces editable package installation, separates script entry points, and configures Ruff/mypy plus CI. Reusable acquisition progress now uses logging and closes HTTP responses explicitly.

These are engineering improvements. Unresolved measurement units and label-provenance questions in `DATA_AUDIT.md` remain research limitations.
