# Repository coding conventions

Apply the conventions below to all Python and notebook changes. Course documents under `docs/` are local only and must not be committed.

- Use PEP 8 naming/layout, four spaces, and a 79-character code line limit.
- Annotate function parameters and return values; use Google-style docstrings for public APIs, with meaningful Args/Returns/Raises sections where applicable.
- Keep reusable logic in `src/maternal_risk/`; scripts have typed `main()` entry points and notebooks import the package. Do not modify `sys.path`.
- Preserve source data, audit semantics, and aggregate-only exports. Treat changes to scientific assumptions as explicit changes, not formatting fixes.
- Run Ruff lint/format checks, mypy, and relevant tests before completion. Re-execute the EDA notebook when its code or imported analysis changes, and compare aggregate outputs with the previous version.
- Use the project virtual environment. Keep raw data, caches, and credentials outside Git.
