

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from pathlib import Path
from typing import Any, Sequence


# Le tre fitness GA sono tutte da minimizzare.
FITNESSES = (
    ("f1_path_length", "path_length", "f1 — lunghezza percorso", "NM"),
    ("f2_horizontal_error_nm", "horizontal_target_error_nm", "f2 — errore orizzontale", "NM"),
    ("f3_bearing_error_deg", "final_bearing_error_deg", "f3 — errore bearing", "°"),
)


def _models_in(directory: Path) -> list[tuple[int, str, Path]]:
    found: list[tuple[int, str, Path]] = []
    for path in directory.glob("ppo_*/model.zip"):
        match = re.fullmatch(r"ppo_(\d+)", path.parent.name)
        if match:
            cycle = int(match.group(1))
            found.append((cycle, f"PPO{cycle}", path.resolve()))
    if not found:
        raise ValueError(f"Nessun ppo_N/model.zip trovato in {directory}")
    found.sort(key=lambda item: item[0])
    if len({cycle for cycle, _, _ in found}) != len(found):
        raise ValueError("Sono presenti checkpoint fine-tuned con lo stesso indice")
    return found


def _route_maps(scenarios: Sequence[dict[str, Any]]) -> tuple[dict[str, dict[int, dict[str, Any]]], dict[str, dict[str, tuple[float, float]]]]:
    routes: dict[str, dict[int, dict[str, Any]]] = {}
    bounds: dict[str, dict[str, tuple[float, float]]] = {}
    for scenario in scenarios:
        by_source = {
            int(route["source_idx"]): route for route in scenario["pareto_front"]
        }
        filename = str(scenario["filename"])
        routes[filename] = by_source
        bounds[filename] = {
            report_key: (
                min(float(route[route_key]) for route in by_source.values()),
                max(float(route[route_key]) for route in by_source.values()),
            )
            for report_key, route_key, _, _ in FITNESSES
        }
    return routes, bounds


def _choice(route: dict[str, Any], bounds: dict[str, tuple[float, float]]) -> dict[str, Any]:
    fitness = {
        report_key: float(route[route_key])
        for report_key, route_key, _, _ in FITNESSES
    }
    relative_regret = {}
    for report_key, value in fitness.items():
        lower, upper = bounds[report_key]
        relative_regret[report_key] = 0.0 if math.isclose(lower, upper) else (value - lower) / (upper - lower)
    return {
        "source_idx": int(route["source_idx"]),
        "fitness": fitness,
        "fitness_regret_in_front": relative_regret,
        "conflicting": bool(route.get("collisione", False)),
    }


def _prediction_records(
    detailed: Sequence[dict[str, Any]],
    routes: dict[str, dict[int, dict[str, Any]]],
    bounds: dict[str, dict[str, tuple[float, float]]],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for item in detailed:
        filename = str(item["filename"])
        try:
            selected = routes[filename][int(item["suggested_source_idx"])]
            teacher = routes[filename][int(item["chosen_source_idx"])]
        except KeyError as exc:
            raise ValueError(f"Rotta non trovata nel fronte {filename}: {exc}") from exc
        records.append({
            "filename": filename,
            "group_id": str(item["group_id"]),
            "shuffle": int(item["shuffle"]),
            "n_routes": int(item["n_routes"]),
            "selected": _choice(selected, bounds[filename]),
            "fuzzy_teacher_choice": _choice(teacher, bounds[filename]),
            "fuzzy_regret": float(item["fuzzy_deviation"]),
            "fuzzy_equivalent": bool(item["match"]),
            "fuzzy_preference": float(item["suggested_preference"]),
        })
    return records


def _by_key(records: Sequence[dict[str, Any]]) -> dict[tuple[str, int], dict[str, Any]]:
    result = {
        (str(record["filename"]), int(record["shuffle"])): record
        for record in records
    }
    if len(result) != len(records):
        raise ValueError("Predizioni duplicate per lo stesso fronte/shuffle")
    return result


def _mean(values: Sequence[float | bool]) -> float:
    return sum(float(value) for value in values) / len(values) if values else float("nan")


def summarize_fitness(
    ppo0_records: Sequence[dict[str, Any]], current_records: Sequence[dict[str, Any]]
) -> dict[str, dict[str, float]]:
    """Riassume le fitness selezionate rispetto a PPO0 e al fuzzy teacher."""
    ppo0, current = _by_key(ppo0_records), _by_key(current_records)
    if ppo0.keys() != current.keys():
        raise ValueError("Le inferenze PPO0 e fine-tuned non sono allineate")
    result: dict[str, dict[str, float]] = {}
    for report_key, _, _, _ in FITNESSES:
        selected = [record["selected"]["fitness"][report_key] for record in current.values()]
        selected_regret = [
            record["selected"]["fitness_regret_in_front"][report_key] for record in current.values()
        ]
        versus_ppo0 = [
            selected[index] - ppo0[key]["selected"]["fitness"][report_key]
            for index, key in enumerate(current)
        ]
        versus_teacher = [
            value - record["fuzzy_teacher_choice"]["fitness"][report_key]
            for value, record in zip(selected, current.values())
        ]
        regret_ppo0 = [
            selected_regret[index] - ppo0[key]["selected"]["fitness_regret_in_front"][report_key]
            for index, key in enumerate(current)
        ]
        regret_teacher = [
            value - record["fuzzy_teacher_choice"]["fitness_regret_in_front"][report_key]
            for value, record in zip(selected_regret, current.values())
        ]
        result[report_key] = {
            "mean": _mean(selected),
            "median": float(statistics.median(selected)),
            "mean_delta_vs_ppo0": _mean(versus_ppo0),
            "mean_delta_vs_fuzzy_teacher": _mean(versus_teacher),
            "mean_relative_regret_in_front": _mean(selected_regret),
            "mean_relative_regret_delta_vs_ppo0": _mean(regret_ppo0),
            "mean_relative_regret_delta_vs_fuzzy_teacher": _mean(regret_teacher),
            "worse_than_ppo0_pct": 100.0 * _mean([value > 1e-9 for value in versus_ppo0]),
            "better_than_ppo0_pct": 100.0 * _mean([value < -1e-9 for value in versus_ppo0]),
        }
    return result


def _compact(summary: dict[str, Any]) -> dict[str, float | int]:
    return {
        key: summary[key]
        for key in (
            "num_files", "num_evaluations", "accuracy_strict", "accuracy_operational",
            "mean_regret", "median_regret", "p95_regret", "max_regret",
        )
    }


def _agreement(ppo0_records: Sequence[dict[str, Any]], current_records: Sequence[dict[str, Any]]) -> float:
    ppo0, current = _by_key(ppo0_records), _by_key(current_records)
    if ppo0.keys() != current.keys():
        raise ValueError("Le inferenze PPO0 e fine-tuned non sono allineate")
    return 100.0 * _mean([
        ppo0[key]["selected"]["source_idx"] == current[key]["selected"]["source_idx"]
        for key in current
    ])


def _print_predictions(model: dict[str, Any]) -> None:
    print(f"\n{model['label']} — predizioni canoniche (shuffle 0)")
    print("fronte | rotta | f1 percorso [NM] | f2 orizzontale [NM] | f3 bearing [°] | regret fuzzy")
    for record in model["predictions"]:
        if record["shuffle"] != 0:
            continue
        fitness = record["selected"]["fitness"]
        print(
            f"{record['filename']} | {record['selected']['source_idx']:>3d} | "
            f"{fitness['f1_path_length']:>14.4f} | "
            f"{fitness['f2_horizontal_error_nm']:>18.4f} | "
            f"{fitness['f3_bearing_error_deg']:>14.4f} | {record['fuzzy_regret']:.4f}"
        )


def run(args: argparse.Namespace) -> Path:
    # Imports here keep the small report/test helpers usable without the RL stack.
    from sb3_contrib import MaskablePPO
    from recommender.rlfuzzy import (
        FuzzyDecisionMaker,
        MultiScenarioEnv,
        _evaluate_environment,
        _summarize_results,
    )

    baseline_path = Path(args.baseline).resolve()
    if not baseline_path.is_file():
        raise ValueError(f"PPO iniziale non trovato: {baseline_path}")
    fine_tuned = _models_in(Path(args.models_dir))
    baseline_model = MaskablePPO.load(str(baseline_path), device="cpu")
    try:
        capacity = int(baseline_model.action_space.n)
    except AttributeError as exc:
        raise ValueError("Il PPO iniziale non usa azioni discrete") from exc

    env = MultiScenarioEnv(
        str(Path(args.data)), FuzzyDecisionMaker(), max_pareto_size=capacity,
        scenario_sampling="cycle",
    )
    routes, bounds = _route_maps(env.scenarios)
    checkpoints: list[tuple[int, str, Path, Any]] = [(0, "PPO0", baseline_path, baseline_model)]
    for cycle, label, path in fine_tuned:
        model = MaskablePPO.load(str(path), device="cpu")
        if int(getattr(model.action_space, "n", -1)) != capacity:
            raise ValueError(f"{label} ha una capacità azioni incompatibile con PPO0")
        checkpoints.append((cycle, label, path, model))

    reports: list[dict[str, Any]] = []
    ppo0_records: list[dict[str, Any]] | None = None
    for cycle, label, path, model in checkpoints:
        detailed = _evaluate_environment(
            model, env, split_name="test", seed=args.seed, n_shuffles=args.shuffles, verbose=False,
        )
        summary = _summarize_results(
            detailed, n_files=len(env.scenarios), n_shuffles=args.shuffles,
        )
        records = _prediction_records(detailed, routes, bounds)
        if ppo0_records is None:
            ppo0_records = records
        reports.append({
            "cycle": cycle,
            "label": label,
            "model": str(path),
            "teacher_fuzzy": _compact(summary),
            "agreement_with_ppo0": _agreement(ppo0_records, records),
            "fitness": summarize_fitness(ppo0_records, records),
            "predictions": records,
        })

    report = {
        "report_version": 1,
        "data": str(Path(args.data).resolve()),
        "baseline_model": str(baseline_path),
        "models_dir": str(Path(args.models_dir).resolve()),
        "evaluation_seed": args.seed,
        "shuffles": args.shuffles,
        "fitness_note": "f1, f2 e f3 sono obiettivi da minimizzare; il regret normalizzato e 0=ottimo nel fronte.",
        "fitness_definitions": [
            {"key": key, "label": label, "unit": unit}
            for key, _, label, unit in FITNESSES
        ],
        "models": reports,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)

    print("\nINFERENZA COMPARATIVA — RISPETTO AL FUZZY ORIGINALE")
    print("modello  accordo fuzzy  regret fuzzy medio  accordo PPO0")
    for model in reports:
        teacher = model["teacher_fuzzy"]
        print(
            f"{model['label']:<7s} {teacher['accuracy_strict']:>12.2f}% "
            f"{teacher['mean_regret']:>19.4f} {model['agreement_with_ppo0']:>13.2f}%"
        )
        if not args.quiet:
            _print_predictions(model)
    print(f"\nReport: {output.resolve()}")
    return output


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", default="results_best_model/best_model/best_model.zip")
    parser.add_argument("--models-dir", default="fine_tuning/models_1")
    parser.add_argument("--data", default="data/addestramento/test")
    parser.add_argument("--seed", type=int, default=900)
    parser.add_argument("--shuffles", type=int, default=5)
    parser.add_argument("--output", default="results_inference/inference.json")
    parser.add_argument("--quiet", action="store_true", help="Non stampa le predizioni fronte per fronte.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.shuffles <= 0:
        parser.error("--shuffles deve essere positivo")
    try:
        run(args)
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
