
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_results(models_dir: Path) -> tuple[list[int], list[float], list[float]]:
    reports: list[tuple[int, dict[str, Any]]] = []
    for path in models_dir.glob("ppo_*/test_results.json"):
        match = re.fullmatch(r"ppo_(\d+)", path.parent.name)
        if match:
            with path.open(encoding="utf-8") as handle:
                reports.append((int(match.group(1)), json.load(handle)))
    if not reports:
        raise ValueError(f"Nessun ppo_N/test_results.json trovato in {models_dir}")
    reports.sort(key=lambda item: item[0])

    baseline_model = reports[0][1].get("baseline_model")
    data = reports[0][1].get("data")
    baseline_accuracy = float(reports[0][1]["baseline"]["accuracy_strict"])
    cycles, accuracies, agreements = [0], [baseline_accuracy], [100.0]
    for cycle, report in reports:
        if report.get("baseline_model") != baseline_model or report.get("data") != data:
            raise ValueError("I report non condividono la stessa baseline e lo stesso test")
        current_baseline = float(report["baseline"]["accuracy_strict"])
        accuracy = float(report["fine_tuned"]["accuracy_strict"])
        agreement = float(report["top1_agreement_with_baseline"])
        if (
            not math.isclose(current_baseline, baseline_accuracy, abs_tol=1e-9)
            or not all(math.isfinite(value) for value in (accuracy, agreement))
        ):
            raise ValueError(f"Metriche non coerenti nel ciclo {cycle}")
        cycles.append(cycle)
        accuracies.append(accuracy)
        agreements.append(agreement)
    return cycles, accuracies, agreements


def _save_plot(
    cycles: list[int],
    values: list[float],
    title: str,
    ylabel: str,
    output: Path,
    color: str,
    baseline: float | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(cycles, values, marker="o", linewidth=2.2, color=color)
    if baseline is not None:
        ax.axhline(baseline, color="black", linestyle="--", alpha=0.65, label="PPO originale")
        ax.legend()
    for cycle, value in zip(cycles, values):
        ax.annotate(f"{value:.2f}%", (cycle, value), xytext=(0, 8),
                    textcoords="offset points", ha="center", fontsize=9)
    ax.set_title(title)
    ax.set_xlabel("Ciclo di fine-tuning")
    ax.set_ylabel(ylabel)
    ax.set_xticks(cycles)
    ax.set_ylim(max(0.0, min(values) - 3.0), min(100.5, max(values) + 3.0))
    ax.grid(True, linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=Path("fine_tuning/models"))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    try:
        cycles, accuracies, agreements = load_results(args.models_dir)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    output_dir = args.output_dir or args.models_dir / "plots"
    output_dir.mkdir(parents=True, exist_ok=True)

    accuracy_output = output_dir / "test_accuracy_decay.png"
    agreement_output = output_dir / "ppo_agreement_decay.png"
    _save_plot(
        cycles, accuracies, "Decadimento dell'accuracy sul test",
        "Accuracy strict [%]", accuracy_output, "tab:blue", accuracies[0],
    )
    _save_plot(
        cycles, agreements, "Accordo decisionale con il PPO originale",
        "Accordo top-1 [%]", agreement_output, "tab:orange", 100.0,
    )
    print(f"Accuracy: {accuracy_output}")
    print(f"Accordo:  {agreement_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
