"""Render Figures A1-A4 from the released scoring archives and training loss.

Requires the visualization extra; neither the dataset nor a GPU is needed.
python -m scripts.plot_paper_figures --output-dir artifacts/paper_figures
"""

import argparse
import csv
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HORIZONS = (14, 30, 60, 365)
CAUSES = (
    ("Clear Cut", "Clear-cutting"),
    ("Thinning", "Thinning"),
    ("Salvage", "Salvage logging"),
    ("Wildfire", "Wildfire"),
    ("Wind", "Wind damage"),
    ("Biotic", "Biotic damage"),
)
COLORS = ("#BAD7CF", "#638F87", "#176555")
SEASONS = ("Winter", "Spring", "Summer", "Autumn")
# Figure A4: correct first cause, other first cause, missed with and without an eligible date.
SEASON_COLORS = ("#18745F", "#7894AD", "#D9DEE3", "#FFFFFF")


def season_data(rows: list[dict]) -> dict:
    """Figure A4 counts per cause and season, in the cause order of Table A6."""
    by_key = {(r["cause"], r["season"]): r for r in rows}
    assert len(by_key) == len(rows) == len(CAUSES) * len(SEASONS)
    fields = ("events", "detected", "correct_first_cause", "no_eligible_date")
    return {
        title: [{f: int(by_key[title, season][f]) for f in fields} for season in SEASONS]
        for _, title in CAUSES
    }


def figure_data(tables: dict, selection: dict) -> dict:
    """Read plotted percentages directly from the published count archives."""
    rows = {r["id"]: r["pooled"] for r in tables["rows"]}
    main = []
    for suffix, label in (("default", "Default filter"), ("tuned", "Tuned filter")):
        row = rows[f"transformer_s1s2_w3_ensemble_{suffix}"]
        main.append(
            {
                "label": label,
                "binary": [100 * row["horizons"][f"{h}d"]["binary"]["f1"] for h in HORIZONS],
                "macro": [100 * row["horizons"][f"{h}d"]["macro_f1"] for h in HORIZONS],
                "per_class": {
                    c: [100 * row["horizons"][f"{h}d"]["per_class"][c]["f1"] for h in HORIZONS]
                    for c, _ in CAUSES
                },
            }
        )
    procedures = []
    for name, label in (
        ("default_filter", "Default filter"),
        ("single_validation", "Next-fold selection"),
        ("nested_validation_same_predictions", "Full nested selection"),
    ):
        row = selection["pooled"][name]["metrics"]
        procedures.append(
            {
                "label": label,
                "binary": [100 * row[f"{h}d"]["binary"]["f1"] for h in HORIZONS],
                "macro": [100 * row[f"{h}d"]["macro"]["f1"] for h in HORIZONS],
            }
        )
    return {"horizons_days": HORIZONS, "figure_a2": main, "figure_a3": procedures}


def loss_curves(days: np.ndarray) -> list[np.ndarray]:
    """Figure A1 uses the actual forgetting rule, before training class weights."""
    import torch

    from forest_disturbance.models.loss import RecentDisturbanceLoss

    loss = RecentDisturbanceLoss(no_disturbance_id=6)
    ages = torch.as_tensor(days, dtype=torch.float64)
    forget = loss.forget_factor(ages).numpy()
    hard = loss.hard_forget_mask(ages).numpy()
    result = []
    for p_true, p_none in ((0.90, 0.05), (0.05, 0.90)):
        ce_true, ce_none = -np.log(p_true), -np.log(p_none)
        curve = (1 - forget) * ce_true + forget * min(ce_true, ce_none)
        result.append(np.where(hard, ce_none, curve))
    return result


def one_decimal(value: float) -> str:
    # Match the paper's labels: round the two-decimal table value to one decimal.
    two = Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return str(two.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def render(data: dict, output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.5,
            "text.color": "#202C30",
            "axes.labelcolor": "#202C30",
            "axes.edgecolor": "#344E5D",
            "axes.linewidth": 0.6,
            "axes.titlesize": 7.5,
            "legend.fontsize": 7.5,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "forest-paper",
        }
    )

    def save(fig, stem):
        for suffix in ("pdf", "svg"):
            metadata = (
                {"Creator": None, "CreationDate": None, "ModDate": None}
                if suffix == "pdf"
                else {"Date": None}
            )
            fig.savefig(
                output / f"{stem}.{suffix}", bbox_inches="tight", pad_inches=0.02, metadata=metadata
            )
        plt.close(fig)

    def bars(ax, values, series, labels=False):
        x = np.arange(len(HORIZONS))
        colors = (COLORS[0], COLORS[2]) if len(series) == 2 else COLORS
        width = 0.8 / len(series)
        for i, (row, ys, color) in enumerate(zip(series, values, colors, strict=True)):
            container = ax.bar(
                x + (i - (len(series) - 1) / 2) * width,
                ys,
                width * 0.88,
                color=color,
                label=row["label"],
            )
            if labels:
                ax.bar_label(
                    container,
                    labels=[one_decimal(v) for v in ys],
                    padding=1.2,
                    fontsize=5.0 if len(series) == 3 else 5.5,
                )
        ax.set_xticks(x, [str(h) for h in HORIZONS])
        ax.set_ylim(0, 100)
        ax.set_yticks(range(0, 101, 20))
        ax.yaxis.grid(True, color="#E1E6E8", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)

    def legend(fig, ax, count):
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=count,
            frameon=False,
            bbox_to_anchor=(0.5, 1),
            handlelength=1,
            columnspacing=1.1,
            handletextpad=0.4,
            fontsize=6.5 if count == 3 else 7.5,
        )

    for key, stem in (("figure_a3", "fig_selection_procedures"),):
        series = data[key]
        fig, axes = plt.subplots(2, 1, figsize=(3.25, 3.1), sharex=True)
        for ax, metric, title in zip(
            axes,
            ("binary", "macro"),
            ("(a) Binary $F_1$ (detection)", "(b) Macro $F_1$ (attribution)"),
            strict=True,
        ):
            bars(ax, [row[metric] for row in series], series, labels=True)
            ax.set_title(title, loc="left", pad=3)
            ax.set_ylabel("$F_1$ (%)")
        axes[-1].set_xlabel("Detection horizon (days)")
        legend(fig, axes[0], len(series))
        fig.tight_layout(rect=(0, 0, 1, 0.92), h_pad=0.8)
        save(fig, stem)

    series = data["figure_a2"]
    fig, axes = plt.subplots(2, 3, figsize=(6.875, 3.3), sharex=True, sharey=True)
    for i, (ax, (key, title)) in enumerate(zip(axes.flat, CAUSES, strict=True)):
        bars(ax, [row["per_class"][key] for row in series], series)
        ax.set_title(f"({'abcdef'[i]}) {title}", loc="left", pad=3)
        ax.tick_params(axis="x", labelbottom=True)
    for ax in axes[:, 0]:
        ax.set_ylabel("$F_1$ (%)")
    for ax in axes[-1]:
        ax.set_xlabel("Detection horizon (days)")
    legend(fig, axes[0, 0], 2)
    fig.tight_layout(rect=(0, 0, 1, 0.93), h_pad=0.9, w_pad=0.9)
    save(fig, "fig_filter_selection_per_class")

    days = np.linspace(0, 400, 801)
    curves = loss_curves(days)
    fig, ax = plt.subplots(figsize=(3.25, 1.8))
    for curve, color in zip(curves, ("#2D6B9A", "#C06F2D"), strict=True):
        ax.plot(days, curve, color=color, linewidth=1.2)
    ax.set(
        xlim=(0, 400),
        ylim=(0, 3.12),
        xticks=[0, 100, 215, 335, 400],
        yticks=[0, 1, 2, 3],
        xlabel="Days since the last annotated evidence",
        ylabel="Loss",
    )
    ax.axvline(335, color="#AAAAAA", linewidth=0.6, linestyle="--")
    ax.text(100, 2.55, "Favors wildfire", fontsize=7, ha="center")
    ax.text(305, 2.55, "Favors no disturbance", fontsize=7, ha="center")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, "fig_training_loss")

    seasons = data["figure_a4"]
    plt.rcParams.update({"hatch.color": "#8C96A0", "hatch.linewidth": 0.5})
    fig, axes = plt.subplots(2, 3, figsize=(6.875, 1.9))
    for i, (ax, (cause, rows)) in enumerate(zip(axes.flat, seasons.items(), strict=True)):
        for y, row in enumerate(rows):
            n, detected = row["events"], row["detected"]
            parts = (
                row["correct_first_cause"],
                detected - row["correct_first_cause"],
                n - detected - row["no_eligible_date"],
                row["no_eligible_date"],
            )
            left = 0.0
            for j, (count, color) in enumerate(zip(parts, SEASON_COLORS, strict=True)):
                hatch = "//////" if j == 3 else None
                ax.barh(
                    y,
                    100 * count / n,
                    left=left,
                    height=0.7,
                    color=color,
                    hatch=hatch,
                    edgecolor="#8C96A0" if hatch else "none",
                    linewidth=0,
                )
                left += 100 * count / n
            ax.text(102.5, y, f"{detected}/{n}", va="center", fontsize=6.1)
        ax.set_title(
            f"({'abcdef'[i]}) {cause}",
            loc="left",
            fontweight="bold",
            pad=3,
            x=-0.27 if i % 3 == 0 else 0,
        )
        ax.set_yticks(range(len(SEASONS)), SEASONS if i % 3 == 0 else [])
        ax.tick_params(axis="y", length=0, pad=2)
        ax.set(xlim=(0, 100), xticks=[])
        ax.invert_yaxis()
        ax.spines[:].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in SEASON_COLORS[:3]]
    handles.append(
        plt.Rectangle(
            (0, 0), 1, 1, facecolor="white", hatch="//////", edgecolor="#8C96A0", linewidth=0.4
        )
    )
    labels = (
        "Detected, correct first cause",
        "Detected, other first cause",
        "Missed with an eligible date",
        "Missed, no eligible date",
    )
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 1.0),
        handlelength=1.6,
        fontsize=6.8,
    )
    fig.subplots_adjust(left=0.08, right=0.95, wspace=0.28, hspace=0.42, top=0.97, bottom=0.01)
    save(fig, "fig_season_detection")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tables", type=Path, default=ROOT / "docs/results/paper_tables_20261217/results.json"
    )
    parser.add_argument(
        "--selection",
        type=Path,
        default=ROOT / "docs/results/next_fold_validation_20261211/results.json",
    )
    parser.add_argument(
        "--seasons",
        type=Path,
        default=ROOT / "docs/results/season_detection_20261218/counts.csv",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/paper_figures"))
    args = parser.parse_args()
    data = figure_data(json.loads(args.tables.read_text()), json.loads(args.selection.read_text()))
    with args.seasons.open(newline="") as f:
        data["figure_a4"] = season_data(list(csv.DictReader(f)))
    render(data, args.output_dir)
    (args.output_dir / "figure_data.json").write_text(json.dumps(data, indent=2) + "\n")
    print(args.output_dir.resolve())


if __name__ == "__main__":
    main()
