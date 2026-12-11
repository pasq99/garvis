"""Visualizza i fronti Pareto 2D + tempo prodotti dal GA."""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import matplotlib

if not os.environ.get("DISPLAY") and sys.platform not in {"win32", "darwin"}:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt


def _number(value: Any) -> float | None:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _point(value: Any, size: int) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != size:
        return None
    point = [_number(item) for item in value]
    return point if all(item is not None for item in point) else None


def _path(solution: Mapping[str, Any]) -> list[list[float]]:
    raw = solution.get("path")
    if isinstance(raw, list):
        points = [_point(point, 3) for point in raw]
        if len(points) >= 2 and all(point is not None for point in points):
            return points  # type: ignore[return-value]
    segments = solution.get("segments")
    if not isinstance(segments, list) or not segments:
        return []
    first = segments[0]
    if not isinstance(first, Mapping):
        return []
    start, time_start = _point(first.get("p0"), 2), _number(first.get("t0"))
    if start is None or time_start is None:
        return []
    path = [[*start, time_start]]
    for segment in segments:
        if not isinstance(segment, Mapping):
            return []
        end, time_end = _point(segment.get("p1"), 2), _number(segment.get("t1"))
        if end is None or time_end is None:
            return []
        path.append([*end, time_end])
    return path


def _metric(solution: Mapping[str, Any], name: str, index: int) -> float | None:
    value = solution.get(name)
    if value is None:
        fitness = solution.get("fitness")
        value = fitness[index] if isinstance(fitness, list) and len(fitness) > index else None
    return _number(value)


def _is_feasible(solution: Mapping[str, Any]) -> bool:
    return bool(solution.get("feasible", False)) and not bool(solution.get("conflict", False))


def _output_path(input_file: str, suffix: str, output_dir: str | None) -> str:
    folder = Path(output_dir) if output_dir else Path(input_file).parent
    folder.mkdir(parents=True, exist_ok=True)
    return str(folder / f"{Path(input_file).stem}{suffix}")


def _plot_evolution(input_file: str, output_dir: str | None, show: bool) -> str | None:
    experiment = Path(input_file).name.split("_pareto_front_", 1)[0]
    matches = sorted(Path(input_file).parent.glob(f"generation_metrics_exp{experiment}_pop*.csv"))
    if not matches:
        print(f"WARNING {input_file}: generation_metrics dello scenario {experiment} non trovato.")
        return None

    rows = []
    with matches[0].open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            objectives = json.loads(row["archive_objectives_json"])
            means = [sum(float(item[index]) for item in objectives) / len(objectives) if objectives else math.nan
                     for index in range(3)]
            rows.append((int(row["generation"]), *means, float(row["population_feasible"])))
    if not rows:
        return None

    metrics = (
        (1, "Mean f1 (feasible archive)"),
        (2, "Mean f2 (feasible archive)"),
        (3, "Mean f3 (feasible archive)"),
        (4, "Feasible solutions in population"),
    )
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, (column, title) in zip(axes, metrics):
        ax.plot([row[0] for row in rows], [row[column] for row in rows], color="tab:blue", linewidth=2)
        ax.set(title=title, xlabel="Generation")
        ax.grid(True, linestyle=":", alpha=0.45)
    axes[0].set_ylabel("Value")
    fig.tight_layout()
    folder = Path(output_dir) if output_dir else Path(input_file).parent
    folder.mkdir(parents=True, exist_ok=True)
    output = str(folder / f"{experiment}_evolution_fitness_feasible.png")
    fig.savefig(output, dpi=220, bbox_inches="tight")
    if show:
        plt.show(block=False)
    plt.close(fig)
    return output


def genera_grafici_esperimento(
    filename: str,
    annotate: bool = True,
    solution_indices: set[int] | None = None,
    max_candidates: int | None = None,
    output_dir: str | None = None,
    show: bool = False,
    include_objective_2d: bool = False,
) -> list[str]:
    try:
        document = json.loads(Path(filename).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Impossibile leggere {filename}: {exc}") from exc
    scenario = document.get("scenario") or {}
    population = document.get("population") or []
    if not isinstance(scenario, Mapping) or not isinstance(population, list):
        raise ValueError(f"{filename}: formato fronte non valido")
    ac0, ac1 = scenario.get("ac0") or {}, scenario.get("ac1") or {}
    start, target = _point(ac0.get("p0"), 2), _point(ac0.get("p_target"), 2)
    intruder_start, intruder_target = _point(ac1.get("p0"), 2), _point(ac1.get("p_target"), 2)
    if None in (start, target, intruder_start, intruder_target):
        raise ValueError(f"{filename}: scenario senza coordinate 2D valide")
    archive_candidates = [item for item in population if isinstance(item, Mapping)]
    archive_candidates.sort(key=lambda item: int(item.get("solution_index", 0)))
    missing_rank = [item for item in archive_candidates if "pareto_rank" not in item]
    if missing_rank:
        print(
            f"WARNING {filename}: {len(missing_rank)} soluzioni senza pareto_rank; "
            "il fronte rank-0 non verrà ricostruito per queste soluzioni."
        )
    exact_pareto = []
    for item in archive_candidates:
        try:
            if int(item.get("pareto_rank", -1)) == 0:
                exact_pareto.append(item)
        except (TypeError, ValueError):
            print(f"WARNING {filename}: pareto_rank non valido; soluzione ignorata dal fronte rank-0.")

    selection = document.get("selection")
    expected_exact_size = selection.get("exact_pareto_size") if isinstance(selection, Mapping) else None
    print(
        f"{filename}: archivio={len(archive_candidates)}, rank-0={len(exact_pareto)}, "
        f"exact_pareto_size={expected_exact_size if expected_exact_size is not None else 'n/d'}"
    )
    if expected_exact_size is not None:
        try:
            if len(exact_pareto) != int(expected_exact_size):
                print(
                    f"WARNING {filename}: rank-0={len(exact_pareto)} != "
                    f"exact_pareto_size={expected_exact_size}."
                )
        except (TypeError, ValueError):
            print(f"WARNING {filename}: selection.exact_pareto_size non valido.")

    candidates = archive_candidates
    if solution_indices is not None:
        candidates = [item for item in candidates if int(item.get("solution_index", 0)) in solution_indices]
    if max_candidates is not None:
        candidates = candidates[:max_candidates]
    if not candidates:
        raise ValueError(f"{filename}: nessuna soluzione candidata trovata")
    area_size = _number(scenario.get("area_size")) or 100.0
    final_times = [path[-1][2] for solution in candidates if len(path := _path(solution)) >= 2]
    if not final_times:
        raise ValueError(f"{filename}: nessun percorso 2D+tempo visualizzabile")
    time_min, time_max = min(final_times), max(final_times)
    time_norm = matplotlib.colors.Normalize(time_min, time_max if time_max > time_min else time_min + 1.0)

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.plot(
        [intruder_start[0], intruder_target[0]], [intruder_start[1], intruder_target[1]],
        color="darkorange", linestyle="--", linewidth=2, label="AC1 intruder",
    )
    ax.scatter(*start, color="navy", s=80, label="AC0 entry", zorder=4)
    ax.scatter(*target, color="green", marker="X", s=100, label="AC0 nominal exit", zorder=4)
    annotate_candidates = annotate and len(candidates) <= 20
    feasible_label_used = False
    infeasible_label_used = False
    plotted = 0
    for position, solution in enumerate(candidates):
        path = _path(solution)
        if len(path) < 2:
            continue
        feasible = _is_feasible(solution)
        label = None
        if feasible and not feasible_label_used:
            label, feasible_label_used = "Feasible AC0 paths", True
        elif not feasible and not infeasible_label_used:
            label, infeasible_label_used = "Infeasible AC0 paths", True
        color = plt.get_cmap("viridis")(time_norm(path[-1][2])) if feasible else "red"
        ax.plot([point[0] for point in path], [point[1] for point in path], color=color,
                linestyle="-" if feasible else "--", alpha=0.7, label=label)
        ax.scatter(path[-1][0], path[-1][1], color=color, marker="D", s=25)
        if annotate_candidates:
            index = int(solution.get("solution_index", position))
            ax.annotate(f"S{index} t={path[-1][2]:.0f}s", (path[-1][0], path[-1][1]),
                        xytext=(4, -14), textcoords="offset points", fontsize=6)
        plotted += 1
    if not plotted:
        plt.close(fig)
        raise ValueError(f"{filename}: nessun percorso 2D+tempo visualizzabile")
    ax.set(xlim=(0, area_size), ylim=(0, area_size), xlabel="X [NM]", ylabel="Y [NM]")
    ax.set_aspect("equal", adjustable="box")
    ax.set_title("2D paths and final time")
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="upper left", fontsize=7)
    colorbar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=time_norm, cmap="viridis"), ax=ax, pad=0.02)
    colorbar.set_label("Final time [s]")
    fig.tight_layout()
    map_path = _output_path(filename, "_candidates_xy.png", output_dir)
    fig.savefig(map_path, dpi=220, bbox_inches="tight")
    if show:
        plt.show(block=False)
    plt.close(fig)

    outputs = [map_path]
    def objective_values(solution: Mapping[str, Any]) -> tuple[float, float, float] | None:
        values = (
            _metric(solution, "path_length", 0),
            _metric(solution, "horizontal_target_error_nm", 1),
            _metric(solution, "final_bearing_error_deg", 2),
        )
        return values if all(value is not None for value in values) else None  # type: ignore[return-value]

    candidate_points = [values for solution in candidates if (values := objective_values(solution))]
    if len(candidate_points) < len(candidates):
        print(f"WARNING {filename}: alcune soluzioni candidate non hanno tutti gli obiettivi validi.")

    if candidate_points and include_objective_2d:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.scatter(
            [point[0] for point in candidate_points],
            [point[1] for point in candidate_points],
            color="tab:blue",
            s=55,
            alpha=0.9,
            edgecolors="black",
            linewidths=0.35,
        )
        ax.set(
            xlabel="f1: Path length [NM]",
            ylabel="f2: Exit error [NM]",
            title="Objective space – f1-f2 projection",
        )
        ax.grid(True, linestyle=":", alpha=0.45)
        fig.tight_layout()
        objective_2d_path = _output_path(filename, "_candidate_objectives_2d.png", output_dir)
        fig.savefig(objective_2d_path, dpi=220, bbox_inches="tight")
        if show:
            plt.show(block=False)
        plt.close(fig)
        outputs.append(objective_2d_path)

    pareto_candidates = []
    for solution in candidates:
        try:
            if int(solution.get("pareto_rank", -1)) == 0:
                pareto_candidates.append(solution)
        except (TypeError, ValueError):
            pass
    pareto_points = [values for solution in pareto_candidates if (values := objective_values(solution))]
    if pareto_points:
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection="3d")
        ax.scatter(
            [point[0] for point in pareto_points],
            [point[1] for point in pareto_points],
            [point[2] for point in pareto_points],
            color="tab:blue",
            s=60,
            alpha=0.9,
            edgecolors="black",
            linewidths=0.4,
        )
        ax.set(
            xlabel="f1: Path length [NM]",
            ylabel="f2: Exit error [NM]",
        )
        ax.set_zlabel("f3: Final bearing error [°]", labelpad=10)
        ax.set_title("Pareto front in objective space")
        ax.view_init(elev=25, azim=-60)
        ax.grid(True, linestyle=":", alpha=0.45)
        fig.subplots_adjust(left=0.02, right=0.84, bottom=0.06, top=0.90)
        pareto_3d_path = _output_path(filename, "_pareto_3d.png", output_dir)
        fig.savefig(pareto_3d_path, dpi=220, bbox_inches="tight", bbox_extra_artists=[ax.zaxis.label])
        if show:
            plt.show(block=False)
        plt.close(fig)
        outputs.append(pareto_3d_path)
    evolution_path = _plot_evolution(filename, output_dir, show)
    if evolution_path:
        outputs.append(evolution_path)
    return outputs


def _discover_files(patterns: Iterable[str]) -> list[str]:
    found = {
        os.path.normpath(path)
        for pattern in patterns
        for path in ([os.path.expanduser(pattern)] if os.path.isfile(os.path.expanduser(pattern)) else glob.glob(os.path.expanduser(pattern), recursive=True))
        if os.path.isfile(path) and path.endswith(".json") and "_infeasible" not in os.path.basename(path)
    }
    return sorted(found)


def _parse_indices(value: str | None) -> set[int] | None:
    if not value:
        return None
    try:
        return {int(item) for item in value.split(",")}
    except ValueError as exc:
        raise argparse.ArgumentTypeError("--indices accetta interi separati da virgole") from exc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", help="File o glob JSON; default: data/**/*_pareto_front_*.json")
    parser.add_argument("--no-annotations", action="store_true")
    parser.add_argument("--indices", help="Indici solution_index separati da virgole")
    parser.add_argument("--max-candidates", type=int)
    parser.add_argument("--output-dir")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    if args.max_candidates is not None and args.max_candidates <= 0:
        parser.error("--max-candidates deve essere maggiore di zero")
    try:
        indices = _parse_indices(args.indices)
    except argparse.ArgumentTypeError as exc:
        parser.error(str(exc))
    files = _discover_files(args.paths or ["data/**/*_pareto_front_*.json"])
    if not files:
        print("Nessun fronte Pareto trovato.", file=sys.stderr)
        return 1
    outputs, failed = [], 0
    for path in files:
        try:
            generated = genera_grafici_esperimento(
                path, not args.no_annotations, indices, args.max_candidates, args.output_dir, args.show,
            )
        except Exception as exc:
            failed += 1
            print(f"ERRORE {path}: {exc}", file=sys.stderr)
        else:
            outputs.extend(generated)
            print(f"OK {path}: {', '.join(generated)}")
    return 0 if outputs and not failed else 2


if __name__ == "__main__":
    raise SystemExit(main())
