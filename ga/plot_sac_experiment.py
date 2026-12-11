from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ga.map_sac.pipeline import pareto_hypervolume

GENERATIONS = (0, 50, 100, 150, 200, 250)
LABELS = {"random": "Random", "sac": "MAP-SAC 60/40"}
COLORS = {"random": "#4c78a8", "sac": "#f58518"}


def _mean(values: list[float]) -> float:
    valid = [value for value in values if math.isfinite(value)]
    return statistics.fmean(valid) if valid else math.nan


def _read_metrics(args: tuple[str, tuple[int, ...]]) -> tuple[int, dict[int, dict[str, float]]]:
    filename, generations = args
    path = Path(filename)
    experiment = int(path.name.split("exp", 1)[1].split("_", 1)[0])
    rows: dict[int, dict[str, float]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            generation = int(row["generation"])
            if generation not in generations:
                continue
            objectives = json.loads(row["archive_objectives_json"])
            rows[generation] = {
                "hypervolume": pareto_hypervolume(objectives),
                "f1": _mean([float(item[0]) for item in objectives]),
                "f2": _mean([float(item[1]) for item in objectives]),
                "f3": _mean([float(item[2]) for item in objectives]),
                "feasible_count": float(row["population_feasible"]),
                "median_violation": float(row["median_constraint_violation"]),
            }
    return experiment, rows


def load_run(directory: Path, generations: tuple[int, ...], workers: int) -> dict[int, dict[int, dict[str, float]]]:
    files = sorted(directory.glob("generation_metrics_exp*_pop*.csv"))
    if not files:
        raise FileNotFoundError(f"nessun generation_metrics in {directory}")
    tasks = [(str(path), generations) for path in files]
    if workers == 1:
        return dict(map(_read_metrics, tasks))
    with ProcessPoolExecutor(max_workers=workers) as executor:
        return dict(executor.map(_read_metrics, tasks, chunksize=8))


def aggregate(run: dict[int, dict[int, dict[str, float]]], generations: tuple[int, ...]) -> dict[str, list[float]]:
    return {
        metric: [_mean([row[generation][metric] for row in run.values() if generation in row])
                 for generation in generations]
        for metric in ("hypervolume", "f1", "f2", "f3", "feasible_count", "median_violation")
    }


def aggregate_json(directory: Path, generations: tuple[int, ...]) -> dict[str, list[float]]:
    rows = {generation: {metric: [] for metric in ("f1", "f2", "f3", "feasible_count")} for generation in generations}
    for generation in generations:
        files = list(directory.glob(f"*_pareto_front_{generation}.json"))
        if not files:
            raise FileNotFoundError(f"No generation {generation} JSON files in {directory}")
        for path in files:
            document = json.loads(path.read_text(encoding="utf-8"))
            front = document["population"]
            if front:
                for index, metric in enumerate(("f1", "f2", "f3")):
                    rows[generation][metric].append(_mean([float(item["fitness"][index]) for item in front]))
            rows[generation]["feasible_count"].append(
                sum(bool(item["feasible"]) for item in document["generation_population"])
            )
    return {metric: [_mean(rows[generation][metric]) for generation in generations]
            for metric in ("f1", "f2", "f3", "feasible_count")}


def _save(figure: Any, output: Path) -> None:
    figure.tight_layout()
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=output.suffix, delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        figure.savefig(temporary_path, dpi=160)
        temporary_path.replace(output)
    finally:
        temporary_path.unlink(missing_ok=True)
        plt.close(figure)


def plot_evolution(summary: dict[str, dict[str, list[float]]], generations: tuple[int, ...], output: Path,
                   source: str = "feasible archive") -> None:
    metrics = (
        ("f1", f"Mean F1 ({source})", "Mean F1"),
        ("f2", f"Mean F2 ({source})", "Mean F2"),
        ("f3", f"Mean F3 ({source})", "Mean F3"),
        ("feasible_count", "Feasible individuals in population", "Feasible individuals"),
    )
    for metric, title, ylabel in metrics:
        figure, axis = plt.subplots(figsize=(7, 4.5))
        for method in ("random", "sac"):
            axis.plot(generations, summary[method][metric], marker="o", label=LABELS[method], color=COLORS[method])
        axis.set_title(title)
        axis.set_xlabel("Generation")
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.25)
        axis.legend(loc="best")
        _save(figure, output / f"evolution_{metric}_random_vs_sac.png")
    (output / "evolution_random_vs_sac.png").unlink(missing_ok=True)


def plot_snapshot_comparison(summary: dict[str, dict[str, list[float]]], generations: tuple[int, ...], output: Path,
                             sac_generation: int, random_generation: int) -> None:
    left = generations.index(sac_generation)
    right = generations.index(random_generation)
    metrics = (
        ("hypervolume", "Hypervolume feasible"),
        ("f1", "f1 medio"),
        ("f2", "f2 medio"),
        ("f3", "f3 medio"),
        ("feasible_count", "Feasible nella popolazione"),
    )
    figure, axes = plt.subplots(1, len(metrics), figsize=(20, 4))
    for axis, (metric, title) in zip(axes, metrics):
        values = [summary["sac"][metric][left], summary["random"][metric][right]]
        axis.bar((0, 1), values, color=(COLORS["sac"], COLORS["random"]))
        axis.set_xticks((0, 1), (f"MAP Gen{sac_generation}", f"Random Gen{random_generation}"), rotation=18)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
    _save(figure, output / f"map_gen{sac_generation}_vs_random_gen{random_generation}.png")


def plot_gen0_scenario(random_run: dict[int, dict[int, dict[str, float]]],
                       sac_run: dict[int, dict[int, dict[str, float]]], scenario: int, output: Path) -> None:
    if scenario not in random_run or scenario not in sac_run:
        raise ValueError(f"scenario {scenario} non presente in entrambi i run")
    values = [random_run[scenario][0]["median_violation"], sac_run[scenario][0]["median_violation"]]
    figure, axis = plt.subplots(figsize=(5, 4))
    axis.bar((0, 1), values, color=(COLORS["random"], COLORS["sac"]))
    axis.set_xticks((0, 1), ("Random", "MAP-SAC 60/40"), rotation=12)
    axis.set_ylabel("Constraint violation mediana")
    axis.set_title(f"Gen0 — scenario {scenario}")
    axis.grid(axis="y", alpha=0.25)
    _save(figure, output / f"gen0_scenario_{scenario}_random_vs_sac.png")


def plot_gen0_populations(random_path: Path, sac_path: Path, output: Path) -> None:
    documents = [json.loads(path.read_text(encoding="utf-8")) for path in (random_path, sac_path)]
    scenario = documents[0]["scenario"]
    ac0, ac1 = scenario["ac0"], scenario["ac1"]
    figure, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=True, sharey=True)
    for axis, document, title in zip(axes, documents, ("Random Gen0", "MAP-SAC 60/40 Gen0")):
        feasible_label, infeasible_label = True, True
        for candidate in document["generation_population"]:
            path = candidate.get("path", [])
            if len(path) < 2:
                continue
            feasible = bool(candidate.get("feasible"))
            axis.plot([point[0] for point in path], [point[1] for point in path],
                      color="#54a24b" if feasible else "#e45756", alpha=0.35,
                      linestyle="-" if feasible else "--",
                      label="Feasible" if feasible and feasible_label else "Infeasible" if not feasible and infeasible_label else None)
            feasible_label = feasible_label and not feasible
            infeasible_label = infeasible_label and feasible
        axis.plot((ac1["p0"][0], ac1["p_target"][0]), (ac1["p0"][1], ac1["p_target"][1]),
                  "--", color="darkorange", linewidth=2, label="Intruder")
        axis.scatter(*ac0["p0"], color="navy", s=70, label="AC0 start", zorder=3)
        axis.scatter(*ac0["p_target"], color="black", marker="X", s=80, label="AC0 target", zorder=3)
        axis.set(title=title, xlabel="X [NM]", ylabel="Y [NM]", xlim=(0, 100), ylim=(0, 100))
        axis.set_aspect("equal", adjustable="box")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    _save(figure, output / "gen0_population_random_vs_sac.png")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("sperimentazione_sac1"))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--scenario", type=int, default=None)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--requested-only", action="store_true", help="Plot mean fitness and Gen0 from saved JSON files")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers deve essere positivo")
    output = args.output or args.root / "plots"
    output.mkdir(parents=True, exist_ok=True)
    if args.requested_only:
        generations = GENERATIONS[1:]
        summary = {method: aggregate_json(args.root / f"genetico_{method}", generations)
                   for method in ("random", "sac")}
        plot_evolution(summary, generations, output, "Pareto front")
        plot_gen0_populations(
            args.root / "gen0_plot_random/0_pareto_front_0.json",
            args.root / "gen0_plot_sac/0_pareto_front_0.json", output,
        )
        print(f"Grafici salvati in {output}")
        return 0
    random_run = load_run(args.root / "genetico_random", GENERATIONS, args.workers)
    sac_run = load_run(args.root / "genetico_sac", GENERATIONS, args.workers)
    scenario_id = min(random_run) if args.scenario is None else args.scenario
    summary = {"random": aggregate(random_run, GENERATIONS), "sac": aggregate(sac_run, GENERATIONS)}
    plot_evolution(summary, GENERATIONS, output)
    for generation in (50, 100, 150, 200, 250):
        plot_snapshot_comparison(summary, GENERATIONS, output, generation, generation)
    plot_snapshot_comparison(summary, GENERATIONS, output, 150, 250)
    plot_snapshot_comparison(summary, GENERATIONS, output, 200, 250)
    plot_gen0_scenario(random_run, sac_run, scenario_id, output)
    print(f"Grafici salvati in {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
