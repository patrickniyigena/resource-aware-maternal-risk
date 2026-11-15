"""Create report figures from saved aggregate evidence without refitting."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_midterm_eda(summary_path: Path, output_path: Path) -> None:
    """Plot prepared class balance and missingness for the midterm report.

    Args:
        summary_path: Protocol summary with eligible counts, partition class
            counts, and pre-imputation feature missing counts.
        output_path: Destination PDF or PNG; parent directories are created.

    Raises:
        ValueError: Class totals or missing counts disagree with cohort size.
        KeyError: A required dataset or measurement is absent from the summary.
    """
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    datasets = ["tanzania", "bangladesh"]
    labels = ["Tanzania", "Bangladesh"]
    fields = [
        "age",
        "temperature_source",
        "pulse_bpm",
        "systolic_mmhg",
        "diastolic_mmhg",
        "glucose_source",
    ]
    names = [
        "Age",
        "Temperature",
        "Pulse",
        "Systolic BP",
        "Diastolic BP",
        "Glucose",
    ]
    counts = np.zeros((2, 3), dtype=float)
    missing = np.zeros((2, len(fields)), dtype=float)
    for i, dataset in enumerate(datasets):
        data = summary["datasets"][dataset]
        total = int(data["eligible_rows"])
        for row in data["partition_class_counts"]:
            target = int(row["target"])
            column = 2 if dataset == "tanzania" and target == 1 else target
            counts[i, column] += int(row["records"])
        if total <= 0 or counts[i].sum() != total:
            raise ValueError(f"Invalid class totals for {dataset}.")
        counts[i] *= 100 / total
        for j, field in enumerate(fields):
            if dataset == "bangladesh" and field == "temperature_source":
                field = "temperature_f"
            value = int(data["feature_missing"][field])
            if not 0 <= value <= total:
                raise ValueError(f"Invalid missing count: {dataset}/{field}.")
            missing[i, j] = 100 * value / total

    with plt.rc_context({"font.size": 10, "pdf.fonttype": 42}):
        fig, axes = plt.subplots(
            1,
            2,
            figsize=(9.4, 3.25),
            gridspec_kw={"width_ratios": [1, 1.3]},
            layout="constrained",
        )
        left = np.zeros(2)
        for j, (label, color) in enumerate(
            zip(
                ["Low", "Mid", "High"],
                ["#9bc6b4", "#f1ce80", "#4675a6"],
                strict=True,
            )
        ):
            axes[0].barh(
                labels,
                counts[:, j],
                left=left,
                color=color,
                label=label,
                height=0.48,
            )
            for i in range(2):
                if counts[i, j] > 0:
                    axes[0].text(
                        left[i] + counts[i, j] / 2,
                        i,
                        f"{counts[i, j]:.1f}%",
                        ha="center",
                        va="center",
                        color="white" if j == 2 else "#172b3a",
                        fontsize=9,
                    )
            left += counts[:, j]
        axes[0].set_title("(a) Risk-label balance", loc="left", weight="bold")
        axes[0].set_xlim(0, 100)
        axes[0].set_xlabel("Share of prepared records (%)")
        axes[0].invert_yaxis()
        axes[0].legend(
            loc="lower center",
            bbox_to_anchor=(0.5, -0.40),
            ncol=3,
            frameon=False,
            fontsize=8,
        )
        y = np.arange(len(fields))
        for i, color in enumerate(["#4675a6", "#c47936"]):
            positions = y + (i - 0.5) * 0.34
            axes[1].barh(
                positions, missing[i], height=0.3, label=labels[i], color=color
            )
            for pos, value in zip(positions, missing[i], strict=True):
                axes[1].text(
                    value + 1.2,
                    pos,
                    "<0.1%" if 0 < value < 0.1 else f"{value:.1f}%",
                    va="center",
                    fontsize=8,
                )
        axes[1].set_yticks(y, names)
        axes[1].invert_yaxis()
        axes[1].set_xlim(0, 108)
        axes[1].set_xticks([0, 25, 50, 75, 100])
        axes[1].set_title(
            "(b) Missing or invalid inputs", loc="left", weight="bold"
        )
        axes[1].set_xlabel("Unavailable before imputation (%)")
        axes[1].legend(
            loc="lower center",
            bbox_to_anchor=(0.5, -0.40),
            ncol=2,
            frameon=False,
            fontsize=8,
        )
        for ax in axes:
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis="x", alpha=0.15)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fig.savefig(output_path, dpi=300)
        finally:
            plt.close(fig)
