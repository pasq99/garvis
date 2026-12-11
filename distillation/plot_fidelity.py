"""Plot Top-1, Top-2 e pairwise dai JSON di distillazione Mamdani/TSK2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _metrics(path: Path, split: str) -> dict[str, float]:
    raw = json.loads(path.read_text(encoding="utf-8"))["metrics"][split]
    values = raw.get("aggregate", raw)
    return {
        "top1": float(values["top1_fidelity"]),
        "top2": float(values["top2_fidelity"]),
        "pairwise": float(values.get("pairwise_accuracy", values.get("pairwise_agreement"))),
    }


def generate(run_dir: Path, output: Path) -> list[Path]:
    splits = ("train", "validation", "test")
    data = {
        (family, cycle, split): _metrics(run_dir / family / f"{cycle}.json", split)
        for family in ("mamdani", "tsk2")
        for cycle in ("ppo0", "ppo10")
        for split in splits
    }
    output.mkdir(parents=True, exist_ok=True)
    generated = []
    for metric, title in (
        ("top1", "Fedeltà Top-1"),
        ("top2", "Fedeltà Top-2"),
        ("pairwise", "Fedeltà pairwise"),
    ):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
        x, width = np.arange(len(splits)), 0.36
        for axis, cycle in zip(axes, ("ppo0", "ppo10")):
            for offset, family, label, color in (
                (-0.5, "mamdani", "Mamdani", "#4c78a8"),
                (0.5, "tsk2", "TSK2", "#f58518"),
            ):
                values = [100.0 * data[family, cycle, split][metric] for split in splits]
                bars = axis.bar(x + offset * width, values, width, label=label, color=color)
                axis.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
            axis.set(title=cycle.upper(), xticks=x, xticklabels=splits, ylim=(0, 105))
            axis.grid(axis="y", alpha=0.25)
        axes[0].set_ylabel("Fedeltà [%]")
        axes[-1].legend(loc="lower right")
        fig.suptitle(title)
        fig.tight_layout()
        path = output / f"{metric}_fidelity.png"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
        plt.close(fig)
        generated.append(path)
    return generated


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or args.run_dir / "plots" / "fidelity"
    for path in generate(args.run_dir, output):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
