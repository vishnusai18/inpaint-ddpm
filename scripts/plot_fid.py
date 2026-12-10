"""Plot FID against missing-region severity.

Example:
    python scripts/plot_fid.py \
        --input results/full-500/fid_summary.csv \
        --out results/full-500/figures
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


MODEL_ORDER = ["unet", "ddpm", "ddpm_sev"]
MODEL_LABELS = {
    "unet": "U-Net",
    "ddpm": "DDPM",
    "ddpm_sev": "Severity-conditioned DDPM",
}
COLORS = {
    "unet": "#377eb8",
    "ddpm": "#e41a1c",
    "ddpm_sev": "#4daf4a",
}
MARKERS = {
    "unet": "o",
    "ddpm": "s",
    "ddpm_sev": "^",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot full-image FID against missing-region severity."
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to fid_summary.csv.",
    )
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Output directory for the PNG and PDF figures.",
    )
    return parser.parse_args()


def load_results(path: Path) -> dict:
    values = defaultdict(dict)

    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            model = row["model"]
            if model not in MODEL_ORDER:
                continue

            mask = row["mask"]
            level = float(row["level"])
            values[(mask, model)][level] = float(row["fid"])

    return values


def main() -> None:
    args = parse_args()
    results = load_results(args.input)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12, 5),
        sharey=True,
        constrained_layout=True,
    )

    for axis, mask, title in zip(
        axes,
        ("rect", "irregular"),
        ("Rectangular Masks", "Irregular Masks"),
    ):
        for model in MODEL_ORDER:
            model_values = results.get((mask, model), {})
            levels = sorted(model_values)

            if not levels:
                continue

            axis.plot(
                [level * 100 for level in levels],
                [model_values[level] for level in levels],
                label=MODEL_LABELS[model],
                color=COLORS[model],
                marker=MARKERS[model],
                linewidth=2.2,
                markersize=7,
            )

        axis.set_title(title)
        axis.set_xlabel("Missing Region (%)")
        axis.set_xticks([10, 20, 40])
        axis.grid(True, linestyle="--", alpha=0.35)

    axes[0].set_ylabel("FID (lower is better)")
    axes[1].legend(frameon=False)
    fig.suptitle("FID vs. Missing-Region Severity", fontsize=16, fontweight="bold")

    args.out.mkdir(parents=True, exist_ok=True)
    png_path = args.out / "fid_vs_level.png"
    pdf_path = args.out / "fid_vs_level.pdf"

    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    print(f"Wrote {png_path}")
    print(f"Wrote {pdf_path}")


if __name__ == "__main__":
    main()
