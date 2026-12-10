"""Create final-report figures from verified aggregate development evidence."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from maternal_risk.dashboard_data import load_evidence
from maternal_risk.data import ROOT


def make_final_figures(root: Path = ROOT) -> None:
    """Save pipeline and tier figures without refitting scientific models.

    Args:
        root: Repository containing verified resource results and report.

    Raises:
        ValueError: If evidence provenance is invalid.
        OSError: If report figure files cannot be written.
    """
    destination = root / "docs/AI4E_Final_Report_template/figures"
    destination.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(9, 1.35))
    ax.set(xlim=(0, 10), ylim=(0, 2))
    ax.axis("off")
    labels = [
        "Audit + select\nfirst-visit inputs",
        "Group split\n80% development",
        "Five-fold training\ntiers + calibration",
        "Freeze recipes\nrefit development",
        "20% held-out\nevaluate once",
    ]
    for index, label in enumerate(labels):
        # Center the 9.65-unit row within the 10-unit drawing area.
        x = index * 2 + (10 - 9.65) / 2
        ax.add_patch(
            FancyBboxPatch(
                (x, 0.7),
                1.65,
                0.95,
                boxstyle="round,pad=0.06",
                facecolor="#edf5f3",
                edgecolor="#087c68",
            )
        )
        ax.text(x + 0.825, 1.175, label, ha="center", va="center")
        if index < 4:
            ax.add_patch(
                FancyArrowPatch(
                    (x + 1.73, 1.175),
                    (x + 1.94, 1.175),
                    arrowstyle="->",
                    mutation_scale=12,
                    color="#23454c",
                )
            )
    ax.text(
        5,
        0.25,
        "Test records excluded from fitting and selection",
        ha="center",
        color="#23454c",
    )
    fig.tight_layout(pad=0.3)
    fig.savefig(destination / "final_pipeline.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.0))
    for ax, dataset, metric, scenarios, labels in (
        (
            axes[0],
            "tanzania",
            "macro_f1",
            ["T0", "T1", "T2", "T3"],
            ["T0\n1 input", "T1\n3 inputs", "T2\n5 inputs", "T3\n6 inputs"],
        ),
        (
            axes[1],
            "bangladesh",
            "high_risk_recall",
            ["T0", "T1", "T2", "T3", "add_glucose", "T4"],
            ["T0", "T1", "T2", "T3", "T3+G", "T4"],
        ),
    ):
        frame = load_evidence("tiers", dataset, root)
        selected = frame.loc[frame["model"].eq("random_forest")]
        selected = selected.set_index("scenario").loc[scenarios]
        positions = np.arange(len(scenarios))
        means = selected[f"{metric}_mean"].to_numpy()
        ax.bar(
            positions,
            means,
            yerr=selected[f"{metric}_std"].to_numpy(),
            color="#087c68",
            capsize=3,
            width=0.65,
        )
        for position, mean in zip(positions, means, strict=True):
            ax.text(
                position, mean + 0.045, f"{mean:.3f}", ha="center", fontsize=9
            )
        ax.set_xticks(positions, labels)
        ax.set_ylim(0, 1.13)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_title(dataset.title(), fontweight="bold")
        ax.set_ylabel(
            "Macro-F1" if dataset == "tanzania" else "High-risk recall"
        )
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.grid(True, alpha=0.2)
        ax.set_axisbelow(True)
    fig.tight_layout(pad=0.5, w_pad=2)
    fig.savefig(destination / "final_tiers.pdf", bbox_inches="tight")
    plt.close(fig)
