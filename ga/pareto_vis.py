"""Visualizza i fronti Pareto 2D + tempo prodotti dal GA."""

from __future__ import annotations

import argparse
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


def genera_grafici_esperimento(
    filename: str,
    annotate: bool = True,
    solution_indices: set[int] | None = None,
    max_candidates: int | None = None,
    output_dir: str | None = None,
    show: bool = False,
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
    candidates = [item for item in population if isinstance(item, Mapping)]
    candidates.sort(key=lambda item: int(item.get("solution_index", 0)))
    if solution_indices is not None:
        candidates = [item for item in candidates if int(item.get("solution_index", 0)) in solution_indices]
    if max_candidates is not None:
        candidates = candidates[:max_candidates]
    if not candidates:
        raise ValueError(f"{filename}: nessuna soluzione candidata trovata")
    area_size = _number(scenario.get("area_size")) or 100.0

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.plot(
        [intruder_start[0], intruder_target[0]], [intruder_start[1], intruder_target[1]],
        color="darkorange", linestyle="--", linewidth=2, label="AC1 intruso",
    )
    ax.scatter(*start, color="navy", s=80, label="AC0 ingresso", zorder=4)
    ax.scatter(*target, color="green", marker="X", s=100, label="AC0 uscita nominale", zorder=4)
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
            label, feasible_label_used = "Soluzioni feasible AC0", True
        elif not feasible and not infeasible_label_used:
            label, infeasible_label_used = "Soluzioni non feasible AC0", True
        color = plt.get_cmap("viridis")(position / max(len(candidates) - 1, 1)) if feasible else "red"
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
    ax.set_title("Candidati AC0 nel piano XY")
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=7)
    fig.tight_layout()
    map_path = _output_path(filename, "_candidates_xy.png", output_dir)
    fig.savefig(map_path, dpi=220, bbox_inches="tight")
    if show:
        plt.show(block=False)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    plotted = 0
    for solution in candidates:
        length = _metric(solution, "path_length", 0)
        target_error = _metric(solution, "horizontal_target_error_nm", 1)
        if length is None or target_error is None:
            continue
        ax.scatter(length, target_error, c="tab:blue" if _is_feasible(solution) else "red")
        plotted += 1
    outputs = [map_path]
    if plotted:
        ax.set(xlabel="Lunghezza percorso [NM]", ylabel="Errore uscita [NM]")
        ax.set_title("Obiettivi Pareto")
        ax.grid(True, linestyle=":", alpha=0.45)
        fig.tight_layout()
        objective_path = _output_path(filename, "_candidate_objectives.png", output_dir)
        fig.savefig(objective_path, dpi=220, bbox_inches="tight")
        if show:
            plt.show(block=False)
        outputs.append(objective_path)
    plt.close(fig)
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
