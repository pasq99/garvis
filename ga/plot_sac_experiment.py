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


def _save(figure: Any, output: Path) -> None:
    figure.tight_layout()
    figure.savefig(output, dpi=160)
    plt.close(figure)


def plot_evolution(summary: dict[str, dict[str, list[float]]], generations: tuple[int, ...], output: Path) -> None:
    metrics = (
        ("hypervolume", "Hypervolume feasible"),
        ("f1", "f1 medio (archive feasible)"),
        ("f2", "f2 medio (archive feasible)"),
        ("f3", "f3 medio (archive feasible)"),
        ("feasible_count", "Individui feasible nella popolazione"),
    )
    figure, axes = plt.subplots(1, len(metrics), figsize=(20, 4))
    for axis, (metric, title) in zip(axes, metrics):
        for method in ("random", "sac"):
            axis.plot(generations, summary[method][metric], marker="o", label=LABELS[method], color=COLORS[method])
        axis.set_title(title)
        axis.set_xlabel("Generazione")
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("Media aggregata")
    axes[-1].legend(loc="best")
    _save(figure, output / "evolution_random_vs_sac.png")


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
                  "--", color="darkorange", linewidth=2, label="Intruso")
        axis.scatter(*ac0["p0"], color="navy", s=70, label="Ingresso AC0", zorder=3)
        axis.scatter(*ac0["p_target"], color="black", marker="X", s=80, label="Target AC0", zorder=3)
        axis.set(title=title, xlabel="X [NM]", ylabel="Y [NM]", xlim=(0, 100), ylim=(0, 100))
        axis.set_aspect("equal", adjustable="box")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    _save(figure, output / "gen0_population_random_vs_sac.png")


def _gen0_seeder_info(run_directory: Path, scenario: int) -> tuple[int, str]:
    path = run_directory / f"generation_metrics_exp{scenario}_pop100.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    return int(row["initialization_seed"]), str(row["seeder_model_path"])


def recreate_gen0_plot(root: Path, scenario_id: int, output: Path) -> None:
    """Ricrea solo Gen0 con la configurazione del run, senza file intermedi persistenti."""
    from ga.run_nsga2 import load_scenarios, run_experiment

    inputs = sorted(root.glob("scenari*.csv"))
    if not inputs:
        return
    scenarios = load_scenarios(str(inputs[0]))
    scenario = scenarios[scenario_id]
    seed, checkpoint = _gen0_seeder_info(root / "genetico_sac", scenario_id)
    with tempfile.TemporaryDirectory(prefix="map_sac_gen0_") as temporary:
        temporary_root = Path(temporary)
        random_path = run_experiment(
            scenario_id, scenario, str(temporary_root / "random"), 100, 0, seed, (0,),
            {"mode": "random"}, seed, seed,
        )
        sac_path = run_experiment(
            scenario_id, scenario, str(temporary_root / "sac"), 100, 0, seed, (0,),
            {"mode": "map-sac", "map_model_path": checkpoint, "map_fraction": 0.6, "map_oversample_factor": 1.0},
            seed, seed,
        )
        plot_gen0_populations(Path(random_path), Path(sac_path), output)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("sperimentazione_sac1"))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--scenario", type=int, default=None)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers deve essere positivo")
    output = args.output or args.root / "plots"
    output.mkdir(parents=True, exist_ok=True)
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
    recreate_gen0_plot(args.root, scenario_id, output)
    print(f"Grafici salvati in {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
