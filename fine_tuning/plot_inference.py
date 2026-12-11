
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_report(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        report = json.load(handle)
    models = report.get("models")
    if not isinstance(models, list) or not models:
        raise ValueError("Il report inference non contiene modelli")
    models.sort(key=lambda model: int(model["cycle"]))
    if int(models[0]["cycle"]) != 0:
        raise ValueError("Il report deve iniziare dal PPO0")
    return report


def _style(axis: Any, title: str, ylabel: str, cycles: list[int]) -> None:
    axis.set_title(title)
    axis.set_xlabel("Fine-tuning cycle")
    axis.set_ylabel(ylabel)
    axis.set_xticks(cycles)
    axis.grid(True, linestyle=":", alpha=0.5)


def plot_fuzzy_degradation(models: Sequence[dict[str, Any]], output: Path) -> None:
    cycles = [int(model["cycle"]) for model in models]
    accuracy = [float(model["teacher_fuzzy"]["accuracy_strict"]) for model in models]
    regret = [float(model["teacher_fuzzy"]["mean_regret"]) for model in models]
    agreement = [float(model["agreement_with_ppo0"]) for model in models]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    series = (
        (accuracy, "Agreement with original fuzzy", "Top-1 accuracy [%]", "tab:blue"),
        (regret, "Distance from original fuzzy", "Mean fuzzy regret", "tab:red"),
        (agreement, "Decision drift from PPO0", "Top-1 agreement with PPO0 [%]", "tab:orange"),
    )
    for axis, (values, title, ylabel, color) in zip(axes, series):
        axis.plot(cycles, values, marker="o", linewidth=2.2, color=color)
        for cycle, value in zip(cycles, values):
            suffix = "%" if "[%]" in ylabel else ""
            axis.annotate(f"{value:.2f}{suffix}", (cycle, value), xytext=(0, 8),
                          textcoords="offset points", ha="center", fontsize=8)
        _style(axis, title, ylabel, cycles)
    fig.suptitle("PPO performance relative to the fuzzy teacher", fontsize=14)
    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fitness_drift(
    models: Sequence[dict[str, Any]], definitions: Sequence[dict[str, str]], output: Path
) -> None:
    cycles = [int(model["cycle"]) for model in models]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    english_labels = {
        "f1_path_length": "f1 — Path length",
        "f2_horizontal_error_nm": "f2 — Horizontal target error",
        "f3_bearing_error_deg": "f3 — Final bearing error",
    }
    for axis, definition in zip(axes, definitions):
        key = definition["key"]
        versus_ppo0 = [float(model["fitness"][key]["mean_delta_vs_ppo0"]) for model in models]
        versus_fuzzy = [float(model["fitness"][key]["mean_delta_vs_fuzzy_teacher"]) for model in models]
        axis.axhline(0.0, color="black", linewidth=1, alpha=0.65)
        axis.plot(cycles, versus_ppo0, marker="o", linewidth=2.2, color="tab:purple", label="vs PPO0")
        axis.plot(cycles, versus_fuzzy, marker="s", linewidth=2.0, linestyle="--", color="tab:green", label="vs fuzzy")
        _style(axis, english_labels.get(key, definition["label"]),
               f"Mean fitness change [{definition['unit']}]", cycles)
        axis.legend(fontsize=8)
    fig.suptitle("Fitness changes of selected routes", fontsize=14)
    fig.text(0.5, 0.01, "All objectives are minimized: positive values indicate a worse choice on average.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run(args: argparse.Namespace) -> tuple[Path, Path]:
    report = load_report(args.report)
    output_dir = args.output_dir or args.report.parent / "plots"
    output_dir.mkdir(parents=True, exist_ok=True)
    fuzzy_output = output_dir / "fuzzy_degradation.png"
    fitness_output = output_dir / "fitness_drift.png"
    plot_fuzzy_degradation(report["models"], fuzzy_output)
    plot_fitness_drift(report["models"], report["fitness_definitions"], fitness_output)
    print(f"Fuzzy/degradazione: {fuzzy_output}")
    print(f"Fitness:             {fitness_output}")
    return fuzzy_output, fitness_output


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    try:
        run(args)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
