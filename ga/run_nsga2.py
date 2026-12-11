from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import random
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from typing import Any, Sequence

from deap import base, creator, tools

from ga import deap_ga_module_v2 as ga
from scenario.conf import scn

logger = logging.getLogger(__name__)


def _path_descriptor(individual: Any, samples: int) -> list[tuple[float, float]]:
    path = individual.sim["path"]
    cumulative = [0.0]
    for first, second in zip(path, path[1:]):
        cumulative.append(cumulative[-1] + ((second[0] - first[0]) ** 2 +
                                             (second[1] - first[1]) ** 2) ** 0.5)
    total = cumulative[-1]
    result = []
    leg = 0
    for sample in range(samples):
        target = total * sample / max(samples - 1, 1)
        while leg + 1 < len(cumulative) and cumulative[leg + 1] < target:
            leg += 1
        end = min(leg + 1, len(path) - 1)
        length = cumulative[end] - cumulative[leg]
        ratio = (target - cumulative[leg]) / length if length > ga.EPS else 0.0
        result.append((path[leg][0] + ratio * (path[end][0] - path[leg][0]),
                       path[leg][1] + ratio * (path[end][1] - path[leg][1])))
    return result


def _diverse_select(
    candidates: list[Any], size: int, *, priority_candidates: Sequence[Any] = (),
) -> list[Any]:
    """Applica NSGA-II, poi elimina copie nello spazio geometrico dei percorsi."""
    ordered = tools.selNSGA2(candidates, len(candidates))
    threshold = float(scn.get("diversity_geometry_nm", 0.0))
    samples = int(scn.get("diversity_samples", 13))
    kept, descriptors = [], []
    candidate_ids = {id(item) for item in candidates}
    priority = [item for item in priority_candidates if id(item) in candidate_ids]
    priority_ids = {id(item) for item in priority}
    priority.extend(item for item in ordered if id(item) not in priority_ids)
    if threshold <= 0.0:
        return tools.selNSGA2(priority[:size], min(size, len(priority)))
    for individual in priority:
        descriptor = _path_descriptor(individual, samples)
        if all((sum((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2
                    for a, b in zip(descriptor, other)) / samples) ** 0.5 >= threshold
               for other in descriptors):
            kept.append(individual)
            descriptors.append(descriptor)
            if len(kept) == size:
                break
    # Se le nicchie disponibili sono meno di size, NSGA-II completa senza bloccare il run.
    if len(kept) < size:
        selected_ids = {id(item) for item in kept}
        kept.extend(item for item in ordered if id(item) not in selected_ids)
    return tools.selNSGA2(kept[:size], min(size, len(kept)))


def _geometry_metrics(individuals: Sequence[Any]) -> tuple[int, float]:
    """Numero di nicchie e mediana nearest-neighbour usando il descrittore GA."""
    if not individuals:
        return 0, 0.0
    samples = int(scn.get("diversity_samples", 13))
    threshold = float(scn.get("diversity_geometry_nm", 0.0))
    descriptors = [_path_descriptor(item, samples) for item in individuals]

    def distance(first: Sequence[tuple[float, float]], second: Sequence[tuple[float, float]]) -> float:
        return math.sqrt(sum(
            (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2
            for a, b in zip(first, second)
        ) / samples)

    kept: list[Sequence[tuple[float, float]]] = []
    for descriptor in descriptors:
        if not kept or all(distance(descriptor, other) >= threshold for other in kept):
            kept.append(descriptor)
    if len(descriptors) < 2:
        return len(kept), 0.0
    nearest = [
        min(distance(descriptor, other) for other_index, other in enumerate(descriptors) if index != other_index)
        for index, descriptor in enumerate(descriptors)
    ]
    return len(kept), float(statistics.median(nearest))


def _scenario_contract(aircraft: dict[str, Any]) -> dict[str, Any]:
    return {
        "id_aereo": aircraft["id_aereo"], "p0": list(aircraft["p0"]),
        "p_target": list(aircraft["p_target"]), "prua0": aircraft["prua0"],
        "prua_f": aircraft["prua_f"], "v0": aircraft["v0"],
        "exit_time_sec": aircraft["exit_time_sec"], "tipo": aircraft["tipo"],
    }


def load_scenarios(path: str) -> dict[int, dict[str, Any]]:
    from scenario.scenario2d import leggi_scenari_csv

    loaded = leggi_scenari_csv(path)
    result: dict[int, dict[str, Any]] = {}
    for experiment, aircraft in loaded.items():
        by_id = {item["id_aereo"]: item for item in aircraft}
        if 0 in by_id and 1 in by_id:
            result[experiment] = {"ac0": _scenario_contract(by_id[0]), "ac1": _scenario_contract(by_id[1])}
    return result


def _ensure_deap_types() -> None:
    if not hasattr(creator, "FitnessGarvis3Objectives"):
        creator.create("FitnessGarvis3Objectives", base.Fitness, weights=(-1.0, -1.0, -1.0))
    if not hasattr(creator, "IndividualGarvis3Objectives"):
        creator.create("IndividualGarvis3Objectives", list, fitness=creator.FitnessGarvis3Objectives, sim=dict)


def _genome_key(individual: Any) -> tuple[float, ...]:
    return tuple(round(float(value), 9) for gene in individual for value in gene)


def _update_archive(candidates: list[Any], capacity: int) -> tuple[list[Any], int]:
    """Conserva candidati feasible ordinati da Pareto e crowding."""
    feasible = [
        item for item in candidates
        if item.sim["feasible"] and item.sim["target_reached"]
        and item.sim["target_constraint_violation_nm"] <= ga.EPS
    ]
    unique = { _genome_key(item): item for item in feasible }
    pool = list(unique.values())
    if not pool:
        return [], 0
    fronts = tools.sortNondominated(pool, len(pool), first_front_only=False)
    for rank, front in enumerate(fronts):
        for item in front:
            item.sim["pareto_rank"] = rank
    selected = tools.selNSGA2(pool, min(capacity, len(pool)))
    ordered = tools.selNSGA2(selected, len(selected))
    return ordered, sum(int(item.sim.get("pareto_rank", 0) == 0) for item in ordered)


def _save_generation_snapshot(
    experiment: int,
    generation: int,
    scenario: dict[str, Any],
    archive: list[Any],
    generation_population: list[Any],
    output_dir: str,
    exact_pareto_size: int,
) -> tuple[str, int]:
    """Salva il fronte rank-0 e la popolazione corrente completa."""
    target_tolerance = float(scn["target_error_tolerance_nm"])
    feasible = [
        item for item in archive
        if item.sim["feasible"]
        and item.sim["target_reached"]
        and item.sim["target_constraint_violation_nm"] <= ga.EPS
        and item.fitness.values[1] <= target_tolerance + ga.EPS
    ]
    output = os.path.join(output_dir, f"{experiment}_pareto_front_{generation}.json")
    selected = [item for item in feasible if int(item.sim.get("pareto_rank", -1)) == 0]
    if len(selected) != int(exact_pareto_size):
        raise RuntimeError(
            f"Fronte rank-0 incoerente: salvate {len(selected)} soluzioni, "
            f"attese {exact_pareto_size}"
        )
    generation_ranks: dict[int, int] = {}
    for rank, front in enumerate(tools.sortNondominated(
        generation_population, len(generation_population), first_front_only=False,
    )):
        for item in front:
            generation_ranks[id(item)] = rank
    ga.save_pareto_front(
        scenario, selected, output,
        selection={
            "mode": "pareto_rank_and_crowding",
            "capacity": int(scn.get("pareto_archive_size", 100)),
            "exact_pareto_size": int(exact_pareto_size),
            "objectives": [
                "min_path_length", "min_horizontal_target_error",
                "min_final_bearing_error",
            ],
        },
        generation_population=generation_population,
        generation_ranks=generation_ranks,
    )
    logger.info(
        "Scenario %s, generazione %s: fronte rank-0=%s, popolazione completa=%s",
        experiment, generation, len(selected), len(generation_population),
    )
    return output, len(selected)


def run_experiment(experiment: int, scenario: dict[str, Any], output_dir: str,
                   pop_size: int, generations: int, seed: int | None = None,
                   snapshot_generations: Sequence[int] | None = None,
                   seeder_options: dict[str, Any] | None = None,
                   initialization_seed: int | None = None,
                   evolution_seed: int | None = None,
                   compact_logs: bool = True) -> str:
    if pop_size <= 0:
        raise ValueError("pop_size deve essere positivo")
    initial_seed = initialization_seed if initialization_seed is not None else seed
    if initial_seed is not None:
        random.seed(initial_seed + experiment)
    _ensure_deap_types()
    os.makedirs(output_dir, exist_ok=True)
    run_start = time.perf_counter()
    max_time = min(float(scenario["ac0"]["exit_time_sec"]), float(scn["t_max_sim"]))
    scn["MAX_TIME"] = max_time
    scenario["intruder_sim"] = ga.nominal_simulation(scenario["ac1"])

    toolbox = base.Toolbox()
    toolbox.register("individual", lambda: creator.IndividualGarvis3Objectives(
        ga.init_individuo_random(scn["n_segments"], (scn["speed_min"], scn["speed_max"]),
                                 scn["max_turn_angle_deg"], (0.0, max_time))))
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("evaluate", ga.valuta_individuo, exp_scenario=scenario)
    toolbox.register("mate", ga.crossover_un_punto)
    toolbox.register("mutate", ga.mutazione_gene)
    toolbox.register("select", tools.selNSGA2)

    evaluator_rows: list[dict[str, Any]] = []
    generation_rows: list[dict[str, Any]] = []
    evaluator_calls = 0
    first_feasible_evaluation: int | None = None
    first_feasible_generation: int | None = None
    seeder_inference_seconds = 0.0

    def raw_objectives(individual: Any) -> tuple[float, float, float]:
        simulation = individual.sim
        target = scenario["ac0"]["p_target"]
        target_error = math.hypot(
            float(simulation["exit_point"][0]) - float(target[0]),
            float(simulation["exit_point"][1]) - float(target[1]),
        )
        bearing_error = ga._angle_error(
            float(simulation["final_heading_deg"]),
            float(scenario["ac0"].get("prua_f", scenario["ac0"]["prua0"])),
        )
        return float(simulation["path_length_inside"]), target_error, bearing_error

    def record_evaluation(
        individual: Any, generation: int, phase: str, source: str, *,
        fitness_values: Sequence[float], simulation: dict[str, Any],
        preference: Sequence[float] | None = None,
    ) -> None:
        nonlocal evaluator_calls, first_feasible_evaluation, first_feasible_generation
        individual.fitness.values = tuple(fitness_values)
        individual.sim = simulation
        evaluator_calls += 1
        individual.seed_source = source
        individual.seed_preference = tuple(map(float, preference)) if preference is not None else None
        individual.evaluation_index = evaluator_calls
        if individual.sim["feasible"] and first_feasible_evaluation is None:
            first_feasible_evaluation = evaluator_calls
            first_feasible_generation = generation
        if not compact_logs:
            path_length, target_error, bearing_error = raw_objectives(individual)
            evaluator_rows.append({
            "experiment": experiment,
            "evaluation": evaluator_calls,
            "generation": generation,
            "phase": phase,
            "source": source,
            "selected_initial": 0,
            "path_length": path_length,
            "horizontal_target_error": target_error,
            "final_bearing_error": bearing_error,
            "minimum_horizontal_separation_nm": individual.sim["minimum_separation"]["horizontal_nm"],
            "target_constraint_violation_nm": individual.sim["target_constraint_violation_nm"],
            "separation_constraint_violation_nm": individual.sim["separation_constraint_violation_nm"],
            "constraint_violation": individual.sim["constraint_violation"],
            "feasible": int(individual.sim["feasible"]),
            "preference_f1": None if preference is None else preference[0],
            "preference_f2": None if preference is None else preference[1],
            "preference_f3": None if preference is None else preference[2],
            "elapsed_seconds": time.perf_counter() - run_start,
            })

    def evaluate_individual(
        individual: Any, generation: int, phase: str, source: str,
    ) -> None:
        fitness_values, simulation = toolbox.evaluate(individual)
        record_evaluation(
            individual, generation, phase, source,
            fitness_values=fitness_values, simulation=simulation,
        )

    options = {
        "mode": "random",
        "map_model_path": None,
        "map_fraction": 0.6,
        "map_oversample_factor": 1.0,
        "provided_initial_population": None,
    }
    options.update(seeder_options or {})
    if options["mode"] not in {"random", "map-sac", "provided"}:
        raise ValueError("seeder mode deve essere random, map-sac oppure provided")
    if not 0.0 <= float(options["map_fraction"]) <= 1.0:
        raise ValueError("map_fraction deve essere in [0, 1]")
    if float(options["map_oversample_factor"]) < 1.0:
        raise ValueError("map_oversample_factor deve essere almeno 1")

    if options["mode"] == "random":
        population = toolbox.population(n=pop_size)
        for individual in population:
            evaluate_individual(individual, 0, "initial", "random")
    elif options["mode"] == "provided":
        genomes = options.get("provided_initial_population")
        if genomes is None or len(genomes) != pop_size:
            raise ValueError("provided_initial_population deve contenere pop_size genomi")
        population = [creator.IndividualGarvis3Objectives(genome) for genome in genomes]
        for individual in population:
            evaluate_individual(individual, 0, "initial", "provided")
    else:
        from ga import map_sac as map_api

        seed_target = min(pop_size, round(pop_size * float(options["map_fraction"])))
        candidate_count = max(seed_target, math.ceil(seed_target * float(options["map_oversample_factor"])))
        selected_seeded: list[Any] = []
        precomputed_random: list[tuple[Any, Any]] = []
        try:
            if not options["map_model_path"]:
                raise ValueError("map_model_path mancante")
            model = map_api.load_model(str(options["map_model_path"]))
            if map_api.is_stateful_model(model):
                if candidate_count != seed_target:
                    raise ValueError("checkpoint stateful richiede map_sac_oversample=1")
                # Il seeder vede le stesse valutazioni casuali che entreranno in Gen0;
                # non cambia operatori, fitness o budget del GA.
                if initial_seed is not None:
                    random.seed(initial_seed + experiment)
                random_population = toolbox.population(n=pop_size - seed_target)
                precomputed_random = []
                for individual in random_population:
                    fitness_values, simulation = toolbox.evaluate(individual)
                    precomputed_random.append((individual, map_api.candidate_from_evaluation(
                        individual, fitness_values, simulation,
                    )))
                candidate_records, seeder_inference_seconds = map_api.generate_population_candidates(
                    model, scenario, seed_target,
                    (initial_seed if initial_seed is not None else 0) + experiment,
                    n_segments=int(scn["n_segments"]),
                    baseline_candidates=[candidate for _, candidate in precomputed_random],
                )
            else:
                inference_start = time.perf_counter()
                generated = map_api.generate_candidates(
                    model, scenario, candidate_count,
                    (initial_seed if initial_seed is not None else 0) + experiment,
                    n_segments=int(scn["n_segments"]),
                )
                seeder_inference_seconds = time.perf_counter() - inference_start
                candidate_records = [
                    map_api.evaluate_genome(genome, scenario, preference)
                    for genome, preference in generated
                ]
            candidate_individuals: dict[int, Any] = {}
            for candidate in candidate_records:
                individual = creator.IndividualGarvis3Objectives(candidate.genome)
                record_evaluation(
                    individual, 0, "initial_oversample", "map_sac",
                    fitness_values=candidate.values, simulation=candidate.simulation,
                    preference=candidate.preference,
                )
                candidate_individuals[id(candidate)] = individual
            # Con budget unitario ogni candidato e' gia' parte della
            # popolazione: simulare e poi selezionare non aggiunge valore.
            selected_candidates = (
                candidate_records
                if candidate_count == seed_target
                else map_api.select_candidates(candidate_records, seed_target)
            )
            selected_seeded = [candidate_individuals[id(candidate)] for candidate in selected_candidates]
        except Exception:
            logger.exception("Scenario %s: seeder map-sac non disponibile, fallback random", experiment)
            selected_seeded = []

        # La quota casuale continua a usare esattamente l'inizializzatore GA.
        random_source = "random" if len(selected_seeded) == seed_target else "random_fallback"
        if precomputed_random and len(selected_seeded) == seed_target:
            random_population = []
            for individual, candidate in precomputed_random:
                record_evaluation(
                    individual, 0, "initial", random_source,
                    fitness_values=candidate.values, simulation=candidate.simulation,
                )
                random_population.append(individual)
        else:
            if initial_seed is not None:
                random.seed(initial_seed + experiment)
            random_population = toolbox.population(n=pop_size - len(selected_seeded))
            for individual in random_population:
                evaluate_individual(individual, 0, "initial", random_source)
        population = selected_seeded + random_population

    if not compact_logs:
        for individual in population:
            evaluator_rows[individual.evaluation_index - 1]["selected_initial"] = 1
    population = toolbox.select(population, len(population))
    initial_evaluator_calls = evaluator_calls
    initialization_seconds = time.perf_counter() - run_start

    # Se non specificato, il flusso RNG legacy resta identico alla baseline.
    # Per confronti appaiati passare esplicitamente lo stesso evolution_seed.
    if evolution_seed is not None:
        random.seed(evolution_seed + experiment)

    configured_snapshots = (
        snapshot_generations
        if snapshot_generations is not None
        else scn.get("pareto_snapshot_generations", [50, 100, 150, 200, 250])
    )
    snapshots = {int(value) for value in configured_snapshots if 0 <= int(value) <= generations}
    snapshots.add(generations)
    saved_outputs: dict[int, str] = {}
    archive: list[Any] = []
    archive_capacity = int(scn.get("pareto_archive_size", 100))

    fitness_rows = []
    for generation in range(generations + 1):
        archive, exact_pareto_size = _update_archive(archive + population, archive_capacity)
        if not compact_logs:
            for individual in population:
                fitness_rows.append((experiment, generation, *individual.fitness.values,
                                     individual.sim["minimum_separation"]["horizontal_nm"],
                                     int(individual.sim["feasible"])))
        if generation in snapshots:
            population_unique, population_nearest = _geometry_metrics(population)
            archive_unique, archive_nearest = _geometry_metrics(archive)
        else:
            population_unique = population_nearest = None
            archive_unique = archive_nearest = None
        requested_preferences = [
            item.seed_preference for item in population
            if getattr(item, "seed_preference", None) is not None
        ]
        violations = [float(item.sim["constraint_violation"]) for item in population]
        generation_rows.append({
            "experiment": experiment,
            "generation": generation,
            "seeder_mode": options["mode"],
            "initialization_seed": initial_seed,
            "evolution_seed": evolution_seed,
            "seeder_model_path": options["map_model_path"] if options["mode"] == "map-sac" else None,
            "seeder_fraction": options["map_fraction"] if options["mode"] == "map-sac" else 0.0,
            "seeder_oversample_factor": (
                options["map_oversample_factor"] if options["mode"] == "map-sac" else 1.0
            ),
            "cumulative_evaluations": evaluator_calls,
            "initial_evaluations": initial_evaluator_calls,
            "initialization_seconds": initialization_seconds,
            "seeder_inference_seconds": seeder_inference_seconds,
            "population_size": len(population),
            "population_feasible": sum(int(item.sim["feasible"]) for item in population),
            "feasible_rate": sum(int(item.sim["feasible"]) for item in population) / len(population),
            "median_constraint_violation": statistics.median(violations),
            "archive_size": len(archive),
            "exact_pareto_size": exact_pareto_size,
            "distinct_genomes": len({_genome_key(item) for item in archive}),
            "population_geometry_unique": population_unique,
            "population_nearest_rms_nm": population_nearest,
            "archive_geometry_unique": archive_unique,
            "archive_nearest_rms_nm": archive_nearest,
            "seeded_initial_count": sum(getattr(item, "seed_source", "") == "map_sac" for item in population),
            "random_seed_count": sum(getattr(item, "seed_source", "").startswith("random") for item in population),
            "seed_preference_f1_mean": (
                statistics.mean(value[0] for value in requested_preferences)
                if requested_preferences else None
            ),
            "seed_preference_f2_mean": (
                statistics.mean(value[1] for value in requested_preferences)
                if requested_preferences else None
            ),
            "seed_preference_f3_mean": (
                statistics.mean(value[2] for value in requested_preferences)
                if requested_preferences else None
            ),
            "first_feasible_evaluation": first_feasible_evaluation,
            "first_feasible_generation": first_feasible_generation,
            "archive_objectives_json": json.dumps(
                [raw_objectives(item) for item in archive], separators=(",", ":"),
            ),
            "elapsed_seconds": time.perf_counter() - run_start,
        })
        if generation in snapshots:
            output, _ = _save_generation_snapshot(
                experiment, generation, scenario, archive, population, output_dir,
                exact_pareto_size,
            )
            saved_outputs[generation] = output
        if generation == generations:
            break
        # selTournamentDCD richiede k divisibile per quattro quando k == len(pop).
        offspring_count = pop_size - pop_size % 4
        parents = tools.selTournamentDCD(population, offspring_count)
        offspring = [toolbox.clone(item) for item in parents]
        for first, second in zip(offspring[::2], offspring[1::2]):
            if random.random() < float(scn.get("crossover_probability", 0.7)):
                first[:], second[:] = toolbox.mate(first, second)
            if random.random() < float(scn.get("mutation_probability", 0.3)):
                first[:] = toolbox.mutate(first)
            if random.random() < float(scn.get("mutation_probability", 0.3)):
                second[:] = toolbox.mutate(second)
            for item in (first, second):
                evaluate_individual(item, generation + 1, "evolution", "offspring")
        immigrant_count = min(pop_size, round(pop_size * float(scn.get("random_immigrant_fraction", 0.0))))
        immigrants = toolbox.population(n=immigrant_count)
        for individual in immigrants:
            evaluate_individual(individual, generation + 1, "evolution", "immigrant")
        population = _diverse_select(population + offspring + immigrants, pop_size)

    if not compact_logs:
        log_path = os.path.join(output_dir, f"fitness_log_exp{experiment}_pop{pop_size}.csv")
        with open(log_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(("experiment", "generation", "path_length",
                             "horizontal_target_error", "final_bearing_error",
                             "minimum_horizontal_separation_nm", "feasible"))
            writer.writerows(fitness_rows)
        evaluator_path = os.path.join(output_dir, f"evaluator_log_exp{experiment}_pop{pop_size}.csv")
        with open(evaluator_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(evaluator_rows[0]))
            writer.writeheader()
            writer.writerows(evaluator_rows)
    metrics_path = os.path.join(output_dir, f"generation_metrics_exp{experiment}_pop{pop_size}.csv")
    with open(metrics_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(generation_rows[0]))
        writer.writeheader()
        writer.writerows(generation_rows)
    logger.info("Scenario %s: snapshot salvati alle generazioni %s", experiment, sorted(saved_outputs))
    return saved_outputs[generations]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=scn["input_scenarios_file"])
    parser.add_argument("--output-dir", default="data")
    parser.add_argument("--first", type=int, default=scn["first_experiment"])
    parser.add_argument("--count", type=int, default=scn["n_experiments"])
    parser.add_argument("--population", type=int, default=scn["pop_size"])
    parser.add_argument("--generations", type=int, default=scn["n_generations"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--initialization-seed", type=int, default=None,
        help="Seed separato per Gen 0; se omesso usa --seed mantenendo il comportamento legacy.",
    )
    parser.add_argument(
        "--evolution-seed", type=int, default=None,
        help="Seed di crossover/mutazione/immigrati; specificarlo per confronti appaiati.",
    )
    parser.add_argument(
        "--seeder", choices=("random", "map-sac"),
        default=scn.get("initial_population_seeder", "random"),
    )
    parser.add_argument(
        "--map-sac-model",
        help="Checkpoint del nuovo seeder geometrico (best_model.zip o last_model.zip).",
    )
    parser.add_argument(
        "--map-sac-fraction", type=float, default=0.6,
        help="Quota Gen0 prodotta dal nuovo SAC; il resto usa init_individuo_random.",
    )
    parser.add_argument(
        "--map-sac-oversample", type=float, default=1.0,
        help="Candidati map-sac valutati per ogni seed selezionato; 1 mantiene il budget del GA.",
    )
    parser.add_argument("--workers", type=int, default=scn.get("n_worker", 16))
    parser.add_argument(
        "--full-logs", action="store_true",
        help="Scrive i CSV per individuo; rallenta sensibilmente il batch.",
    )
    parser.add_argument(
        "--snapshots", type=int, nargs="+",
        default=scn.get("pareto_snapshot_generations", [50, 100, 150, 200, 250]),
        help="Generazioni di cui salvare il fronte Pareto (la finale viene sempre inclusa).",
    )
    args = parser.parse_args()
    if args.workers <= 0:
        parser.error("--workers deve essere positivo")
    if args.population <= 0:
        parser.error("--population deve essere positivo")
    if not 0.0 <= args.map_sac_fraction <= 1.0:
        parser.error("--map-sac-fraction deve essere in [0, 1]")
    if args.map_sac_oversample < 1.0:
        parser.error("--map-sac-oversample deve essere almeno 1")
    if args.seeder == "map-sac" and not args.map_sac_model:
        parser.error("--map-sac-model e' richiesto con --seeder map-sac")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    scenarios = load_scenarios(args.input)
    identifiers = [identifier for identifier in sorted(scenarios) if identifier >= args.first][:args.count]
    if not identifiers:
        parser.error("nessuno scenario completo nell'intervallo richiesto")
    start = time.time()
    logger.info("Avvio %s scenari con %s worker e seeder %s", len(identifiers), args.workers, args.seeder)
    seeder_options = {
        "mode": args.seeder,
        "map_model_path": args.map_sac_model,
        "map_fraction": args.map_sac_fraction,
        "map_oversample_factor": args.map_sac_oversample,
    }
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        list(executor.map(
            run_experiment,
            identifiers,
            (scenarios[identifier] for identifier in identifiers),
            repeat(args.output_dir),
            repeat(args.population),
            repeat(args.generations),
            repeat(args.seed),
            repeat(args.snapshots),
            repeat(seeder_options),
            repeat(args.initialization_seed),
            repeat(args.evolution_seed),
            repeat(not args.full_logs),
            chunksize=1,
        ))
    logger.info("Completato in %.2f s", time.time() - start)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
