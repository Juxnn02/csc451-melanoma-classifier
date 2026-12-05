"""Draw the README figures from the saved training histories and the one test evaluation.

python docs/make_figures.py --runs docs/results/runs --evaluation docs/results/test-seed451.json --out docs/figures
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

TRAIN, VAL = "#257de0", "#f47230"          # validated categorical slots 1 and 2
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#84b9f3", "#257de0", "#1757ac", "#0e3d7e"])
SHORT = {"Melanoma": "Melanoma", "Basal cell carcinoma": "BCC", "Squamous cell carcinoma": "SCC",
         "Benign melanocytic nevus": "Nevus", "Benign keratosis": "Seb. keratosis"}


def style(axis):
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color("#c2c2c2")
    axis.tick_params(colors=MUTED, labelsize=8)


def learning_curves(histories: dict[str, dict], out: Path):
    columns = min(4, len(histories))
    rows = -(-len(histories) // columns)
    figure, axes = plt.subplots(rows, columns, figsize=(3.2 * columns, 2.5 * rows), sharey=True, squeeze=False)
    for axis, (name, history) in zip(axes.flat, histories.items()):
        epochs = [row["epoch"] for row in history["epochs"]]
        axis.plot(epochs, [row["train_loss"] for row in history["epochs"]], color=TRAIN, linewidth=2, label="train")
        axis.plot(epochs, [row["val_loss"] for row in history["epochs"]], color=VAL, linewidth=2, label="validation")
        best = history["best_epoch"]
        axis.axvline(best, color=MUTED, linewidth=0.8, linestyle=":")
        f1 = history["best_validation"]["macro_f1"]
        axis.set_title(f"{name}  (best epoch {best}, val macro-F1 {f1:.2f})", fontsize=9, color=INK, loc="left")
        axis.set_xlabel("epoch", fontsize=8, color=MUTED)
        style(axis)
    for axis in axes.flat[len(histories):]:
        axis.set_visible(False)
    for axis in axes[:, 0]:
        axis.set_ylabel("cross-entropy loss", fontsize=8, color=MUTED)
    axes.flat[0].legend(frameon=False, fontsize=8, labelcolor=INK)
    figure.tight_layout()
    figure.savefig(out, dpi=150)
    plt.close(figure)


def confusion(evaluation: dict, out: Path, title: str):
    matrix = evaluation["holdout"]["confusion_matrix_actual_rows"]
    names = [SHORT.get(name, name) for name in evaluation["class_names"]]
    shares = [[count / max(1, sum(row)) for count in row] for row in matrix]
    figure, axis = plt.subplots(figsize=(5.2, 4.4))
    axis.imshow(shares, cmap=BLUES, vmin=0, vmax=1)
    for i, row in enumerate(matrix):
        for j, count in enumerate(row):
            axis.text(j, i, f"{count}\n{shares[i][j]:.0%}", ha="center", va="center", fontsize=8,
                      color="#ffffff" if shares[i][j] > 0.55 else INK)
    axis.set_xticks(range(len(names)), names, rotation=30, ha="right", fontsize=8, color=INK)
    axis.set_yticks(range(len(names)), names, fontsize=8, color=INK)
    axis.set_xlabel("predicted class", fontsize=9, color=MUTED)
    axis.set_ylabel("actual class (row %)", fontsize=9, color=MUTED)
    axis.set_title(title, fontsize=10, color=INK, loc="left")
    for spine in axis.spines.values():
        spine.set_visible(False)
    figure.tight_layout()
    figure.savefig(out, dpi=150)
    plt.close(figure)


def error_grid(predictions: Path, images_root: Path, out: Path, count: int = 16):
    """The most confident mistakes, so the README can show what the model gets wrong."""
    import csv

    from PIL import Image

    with predictions.open(encoding="utf-8") as stream:
        wrong = [row for row in csv.DictReader(stream) if row["actual"] != row["predicted"]]
    wrong.sort(key=lambda row: float(row["confidence"]), reverse=True)
    columns = 4
    rows = -(-min(count, len(wrong)) // columns)
    figure, axes = plt.subplots(rows, columns, figsize=(2.6 * columns, 2.9 * rows), squeeze=False)
    for axis, row in zip(axes.flat, wrong[:count]):
        with Image.open(images_root / row["relative_path"]) as image:
            axis.imshow(image.convert("RGB"))
        name = Path(row["relative_path"]).stem
        axis.set_title(f"{name}\n{SHORT[row['actual']]} -> {SHORT[row['predicted']]} "
                       f"({float(row['confidence']):.0%})", fontsize=7.5, color=INK)
        axis.axis("off")
    for axis in axes.flat[min(count, len(wrong)):]:
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(out, dpi=120)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, required=True, help="Folder of training history JSON files")
    parser.add_argument("--only", nargs="*", help="Run IDs to plot (default: all)")
    parser.add_argument("--evaluation", type=Path, action="append", default=[], help="Evaluation JSON (repeatable)")
    parser.add_argument("--predictions", type=Path, help="Per-image test predictions CSV for the error grid")
    parser.add_argument("--images-root", type=Path, help="Folder the predictions' relative paths start from")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    histories = {path.stem: json.loads(path.read_text()) for path in sorted(args.runs.glob("*.json"))
                 if not args.only or path.stem in args.only}
    if histories:
        learning_curves(histories, args.out / "learning-curves.png")
    if args.predictions:
        error_grid(args.predictions, args.images_root, args.out / "errors.png")
    for path in args.evaluation:
        report = json.loads(path.read_text())
        confusion(report, args.out / f"confusion-{path.stem}.png",
                  f"{path.stem}: accuracy {report['holdout']['accuracy']:.0%}, "
                  f"macro-F1 {report['holdout']['macro_f1']:.2f}")


if __name__ == "__main__":
    main()
