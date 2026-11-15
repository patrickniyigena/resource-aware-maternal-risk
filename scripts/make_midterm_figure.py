"""Render the midterm EDA figure from frozen aggregate preparation results."""

from maternal_risk.data import ROOT
from maternal_risk.report_figures import plot_midterm_eda


def main() -> None:
    """Write vector and raster versions of the report figure."""
    folder = ROOT / "docs/AI4E_Midterm_Report_template/figures"
    for extension in ("pdf", "png"):
        plot_midterm_eda(
            ROOT / "results/protocol/v1_summary.json",
            folder / f"midterm_eda.{extension}",
        )


if __name__ == "__main__":
    main()
