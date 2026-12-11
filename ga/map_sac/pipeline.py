
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import gymnasium as gym
import numpy as np
import torch as th
from deap import base, creator, tools
from deap.tools._hypervolume import hv
from gymnasium import spaces
from stable_baselines3 import SAC

from ga import deap_ga_module_v2 as ga
from scenario.conf import scn


ACTION_EPS = 1.0e-5
PREFERENCE_DIM = 3
SCENARIO_OBSERVATION_DIM = 16
OBSERVATION_DIM = SCENARIO_OBSERVATION_DIM + PREFERENCE_DIM
_STATE_ARCHIVE_CAPACITY = int(scn.get("pareto_archive_size", 100))
_STATE_POPULATION_CAPACITY = int(scn.get("pop_size", 100))
_POPULATION_FEATURE_DIM = PREFERENCE_DIM + 2
_LEGACY_POPULATION_STATE_DIM = _POPULATION_FEATURE_DIM * _STATE_POPULATION_CAPACITY + 3
_POPULATION_STATE_DIM = _LEGACY_POPULATION_STATE_DIM + 1
LEGACY_STATEFUL_OBSERVATION_DIM = OBSERVATION_DIM + PREFERENCE_DIM * _STATE_ARCHIVE_CAPACITY + 3
LEGACY_POPULATION_OBSERVATION_DIM = OBSERVATION_DIM + _LEGACY_POPULATION_STATE_DIM
STATEFUL_OBSERVATION_DIM = OBSERVATION_DIM + _POPULATION_STATE_DIM
_MODEL_CACHE: dict[tuple[str, str], Any] = {}


class _MinFitness(base.Fitness):
    weights = (-1.0, -1.0, -1.0)


@dataclass
class Candidate:
    genome: list[tuple[float, float, float]]
    values: tuple[float, float, float]
    simulation: dict[str, Any]
    preference: tuple[float, float, float]
    source: str = "sac"
    fitness: _MinFitness = field(init=False)

    def __post_init__(self) -> None:
        self.fitness = _MinFitness(values=self.values)


@dataclass
class Demo:
    action: np.ndarray
    preference: tuple[float, float, float]
    candidate: Candidate


@dataclass
class HistoricalScenario:
    key: str
    scenario: dict[str, Any]
    demos: list[Demo]
    source: str
    negatives: list[Candidate] = field(default_factory=list)


@dataclass
class DemoTransition:
    observation: np.ndarray
    action: np.ndarray
    next_observation: np.ndarray
    reward: float
    done: bool
    negative_action: np.ndarray | None = None
    negative_constraint_distance: float = 0.0
    negative_origin: str = "none"


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def _normalised_speed(speed: float) -> float:
    width = float(scn["speed_max"] - scn["speed_min"])
    return 0.0 if width <= 0.0 else _clamp((float(speed) - scn["speed_min"]) / width, 0.0, 1.0)


def _heading(heading_deg: float) -> tuple[float, float]:
    radians = math.radians(float(heading_deg))
    return math.sin(radians), math.cos(radians)


def max_time(scenario: dict[str, Any]) -> float:
    value = min(float(scenario["ac0"]["exit_time_sec"]), float(scn["t_max_sim"]))
    if value <= 0.0:
        raise ValueError("exit_time_sec deve essere positivo")
    return value


def _aircraft_contract(aircraft: dict[str, Any]) -> dict[str, Any]:
    required = ("id_aereo", "p0", "p_target", "prua0", "prua_f", "v0", "exit_time_sec", "tipo")
    missing = [name for name in required if name not in aircraft]
    if missing:
        raise ValueError(f"scenario incompleto: {', '.join(missing)}")
    try:
        p0 = [float(value) for value in aircraft["p0"]]
        p_target = [float(value) for value in aircraft["p_target"]]
    except (TypeError, ValueError) as exc:
        raise ValueError("coordinate scenario non valide") from exc
    if len(p0) != 2 or len(p_target) != 2 or not all(math.isfinite(value) for value in (*p0, *p_target)):
        raise ValueError("p0 e p_target devono contenere coordinate XY finite")
    return {
        "id_aereo": int(aircraft["id_aereo"]),
        "p0": p0,
        "p_target": p_target,
        "prua0": float(aircraft["prua0"]),
        "prua_f": float(aircraft["prua_f"]),
        "v0": float(aircraft["v0"]),
        "exit_time_sec": float(aircraft["exit_time_sec"]),
        "tipo": str(aircraft["tipo"]),
    }


def prepare_scenario(raw: dict[str, Any]) -> dict[str, Any]:
    scenario = {"ac0": _aircraft_contract(raw["ac0"]), "ac1": _aircraft_contract(raw["ac1"])}
    scenario["intruder_sim"] = ga.nominal_simulation(scenario["ac1"])
    return scenario


def scenario_key(raw: dict[str, Any]) -> str:
    payload = {"ac0": _aircraft_contract(raw["ac0"]), "ac1": _aircraft_contract(raw["ac1"])}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def normalise_preference(values: Sequence[float]) -> tuple[float, float, float]:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if array.shape != (PREFERENCE_DIM,) or not np.isfinite(array).all() or np.any(array < 0.0):
        raise ValueError("preferenza f1/f2/f3 non valida")
    total = float(array.sum())
    if total <= 0.0:
        raise ValueError("la preferenza deve avere somma positiva")
    return tuple(float(value / total) for value in array)


def preference_samples(count: int, seed: int) -> list[tuple[float, float, float]]:
    """Copre estremi, compromessi a due obiettivi e interno del simplesso."""
    if count <= 0:
        return []
    anchors = np.asarray((
        (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
        (0.5, 0.5, 0.0), (0.5, 0.0, 0.5), (0.0, 0.5, 0.5),
        (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
    ), dtype=np.float64)
    if count == 1:
        return [tuple(anchors[-1])]
    if count <= len(anchors):
        indices = np.linspace(0, len(anchors) - 1, count, dtype=int)
        return [tuple(anchors[index]) for index in indices]
    rng = np.random.default_rng(seed)
    interior = rng.dirichlet(np.full(PREFERENCE_DIM, 0.2), size=count - len(anchors))
    values = np.concatenate((anchors, interior))
    rng.shuffle(values)
    return [tuple(float(value) for value in row) for row in values]


def observation(scenario: dict[str, Any], preference: Sequence[float]) -> np.ndarray:
    """Scenario normalizzato e preferenza Pareto; non usa statistiche dei dataset."""
    ac0, ac1 = scenario["ac0"], scenario["ac1"]
    side = max(float(scn["area_size"]), ga.EPS)
    horizon = max(float(scn["t_max_sim"]), ga.EPS)
    h0sin, h0cos = _heading(ac0["prua0"])
    hfsin, hfcos = _heading(ac0["prua_f"])
    h1sin, h1cos = _heading(ac1["prua0"])
    values = (
        ac0["p0"][0] / side, ac0["p0"][1] / side,
        (ac0["p_target"][0] - ac0["p0"][0]) / side,
        (ac0["p_target"][1] - ac0["p0"][1]) / side,
        h0sin, h0cos, hfsin, hfcos,
        _normalised_speed(ac0["v0"]), _clamp(ac0["exit_time_sec"] / horizon, 0.0, 1.0),
        ac1["p0"][0] / side, ac1["p0"][1] / side,
        h1sin, h1cos,
        _normalised_speed(ac1["v0"]), _clamp(ac1["exit_time_sec"] / horizon, 0.0, 1.0),
        *normalise_preference(preference),
    )
    result = np.asarray(values, dtype=np.float32)
    if result.shape != (OBSERVATION_DIM,) or not np.isfinite(result).all():
        raise ValueError("osservazione non valida")
    return result


def decode_action(action: Sequence[float], scenario: dict[str, Any], n_segments: int) -> list[tuple[float, float, float]]:
    """Decodifica azioni continue in geni validi, con tempi ordinati."""
    if n_segments <= 0:
        raise ValueError("n_segments deve essere positivo")
    values = np.asarray(action, dtype=np.float64).reshape(-1)
    if values.size != 3 * n_segments or not np.isfinite(values).all():
        raise ValueError("azione C0 non valida")
    horizon, previous = max_time(scenario), 0.0
    genes: list[tuple[float, float, float]] = []
    for index in range(n_segments):
        time_action = _clamp(float(values[3 * index]), -1.0 + ACTION_EPS, 1.0 - ACTION_EPS)
        unit = 0.5 * (time_action + 1.0)
        remaining = n_segments - index
        fraction = 1.0 - (1.0 - unit) ** (1.0 / remaining)
        time_value = previous + (horizon - previous) * fraction
        heading = float(scn["max_turn_angle_deg"]) * _clamp(float(values[3 * index + 1]), -1.0, 1.0)
        speed_unit = 0.5 * (_clamp(float(values[3 * index + 2]), -1.0, 1.0) + 1.0)
        speed = float(scn["speed_min"]) + speed_unit * float(scn["speed_max"] - scn["speed_min"])
        genes.append((time_value, heading, speed))
        previous = time_value
    if not genome_is_valid(genes, scenario, n_segments):
        raise RuntimeError("decoder ha prodotto un genome non valido")
    return genes


def _project_genome_to_target(
    genome: Sequence[Sequence[float]], scenario: dict[str, Any], strength: float,
) -> list[tuple[float, float, float]]:
    genes = [list(map(float, gene)) for gene in sorted(genome, key=lambda gene: float(gene[0]))]
    strength = _clamp(float(strength), 0.0, 1.0)
    if not genes or strength <= 0.0:
        return [tuple(gene) for gene in genes]
    aircraft = scenario["ac0"]
    simulation = ga.simula_traiettoria(
        genes, aircraft["p0"], aircraft["prua0"], aircraft["v0"],
        lato=scn["area_size"], p_target_scenario=aircraft["p_target"],
    )
    active = [index for index, gene in enumerate(genes) if gene[0] < simulation["time_of_exit"] - ga.EPS]
    if not active:
        return [tuple(gene) for gene in genes]
    index = active[-1]
    point = simulation["segments"][-1]["p0"]
    target = aircraft["p_target"]
    desired_heading = math.degrees(math.atan2(target[1] - point[1], target[0] - point[0]))
    previous_heading = float(aircraft["prua0"]) + sum(genes[item][1] for item in active[:-1])
    desired_delta = (desired_heading - previous_heading + 180.0) % 360.0 - 180.0
    correction = (desired_delta - genes[index][1] + 180.0) % 360.0 - 180.0
    genes[index][1] = _clamp(
        genes[index][1] + strength * correction,
        -float(scn["max_turn_angle_deg"]), float(scn["max_turn_angle_deg"]),
    )
    return [tuple(gene) for gene in genes]


def encode_genome(genome: Sequence[Sequence[float]], scenario: dict[str, Any], n_segments: int) -> np.ndarray:
    if len(genome) != n_segments:
        raise ValueError(f"genome da {len(genome)} geni, attesi {n_segments}")
    ordered = sorted((tuple(map(float, gene)) for gene in genome), key=lambda gene: gene[0])
    horizon, previous = max_time(scenario), 0.0
    action: list[float] = []
    for index, (time_value, heading, speed) in enumerate(ordered):
        remaining_time = max(horizon - previous, ACTION_EPS)
        fraction = _clamp((time_value - previous) / remaining_time, ACTION_EPS, 1.0 - ACTION_EPS)
        unit = 1.0 - (1.0 - fraction) ** (n_segments - index)
        action.extend((
            _clamp(2.0 * unit - 1.0, -1.0 + ACTION_EPS, 1.0 - ACTION_EPS),
            _clamp(heading / float(scn["max_turn_angle_deg"]), -1.0 + ACTION_EPS, 1.0 - ACTION_EPS),
            _clamp(2.0 * _normalised_speed(speed) - 1.0, -1.0 + ACTION_EPS, 1.0 - ACTION_EPS),
        ))
        previous = _clamp(time_value, previous, horizon)
    return np.asarray(action, dtype=np.float32)


def genome_is_valid(genome: Sequence[Sequence[float]], scenario: dict[str, Any], n_segments: int) -> bool:
    if len(genome) != n_segments:
        return False
    horizon, previous = max_time(scenario), -math.inf
    for gene in genome:
        if len(gene) != 3 or not all(math.isfinite(float(value)) for value in gene):
            return False
        time_value, heading, speed = map(float, gene)
        if not (0.0 <= time_value < horizon and time_value > previous):
            return False
        if abs(heading) > float(scn["max_turn_angle_deg"]) + 1.0e-8:
            return False
        if not float(scn["speed_min"]) <= speed <= float(scn["speed_max"]):
            return False
        previous = time_value
    return True


def raw_objectives(simulation: dict[str, Any], scenario: dict[str, Any]) -> tuple[float, float, float]:
    target = scenario["ac0"]["p_target"]
    target_error = math.hypot(
        float(simulation["exit_point"][0]) - float(target[0]),
        float(simulation["exit_point"][1]) - float(target[1]),
    )
    bearing_error = ga._angle_error(float(simulation["final_heading_deg"]), float(scenario["ac0"]["prua_f"]))
    return float(simulation["path_length_inside"]), target_error, bearing_error


def normalised_objectives(values: Sequence[float], n_segments: int | None = None) -> tuple[float, float, float]:
    """Stesse f1/f2/f3 del GA, riportate ai loro limiti fisici formali."""
    path, target_error, bearing_error = (float(value) for value in values)
    segments = int(scn["n_segments"] if n_segments is None else n_segments)
    path_upper = max((segments + 1) * math.hypot(float(scn["area_size"]), float(scn["area_size"])), ga.EPS)
    target_tolerance = max(float(scn["target_error_tolerance_nm"]), ga.EPS)
    return (
        _clamp(path / path_upper, 0.0, 1.0),
        _clamp(target_error / target_tolerance, 0.0, 1.0),
        _clamp(abs(bearing_error) / 180.0, 0.0, 1.0),
    )


def pareto_hypervolume(raw: Sequence[Sequence[float]], n_segments: int | None = None) -> float:
    """Hypervolume 3-D delle f1/f2/f3 ammissibili, maggiore e' meglio."""
    if not raw:
        return 0.0
    points = np.asarray(
        [normalised_objectives(values, n_segments) for values in raw], dtype=np.float64,
    )
    reference = np.asarray((1.001, 1.001, 1.001), dtype=np.float64)
    points = points[np.all(points < reference, axis=1)]
    return 0.0 if not len(points) else float(hv.hypervolume(points, reference))


def _constraint_ratios(simulation: dict[str, Any]) -> tuple[float, float]:
    return (
        max(0.0, float(simulation["target_constraint_violation_nm"]))
        / max(float(scn["target_error_tolerance_nm"]), ga.EPS),
        max(0.0, float(simulation["separation_constraint_violation_nm"]))
        / max(float(scn["separation_min"]), ga.EPS),
    )


def reward_components(
    simulation: dict[str, Any],
    scenario: dict[str, Any],
    preference: Sequence[float],
    n_segments: int,
) -> dict[str, Any]:
    """Diagnostica del candidato; il reward usa il delta della popolazione."""
    raw = raw_objectives(simulation, scenario)
    objectives = normalised_objectives(raw, n_segments)
    weights = normalise_preference(preference)
    target_violation = max(0.0, float(simulation["target_constraint_violation_nm"]))
    separation_violation = max(0.0, float(simulation["separation_constraint_violation_nm"]))
    target_ratio, separation_ratio = _constraint_ratios(simulation)
    constraint_distance = max(target_ratio, separation_ratio)
    objective_cost = sum(weight * objective for weight, objective in zip(weights, objectives))
    return {
        "feasible": bool(simulation["feasible"]),
        "constraint_violation": float(target_violation + separation_violation),
        "target_violation_ratio": float(target_ratio),
        "separation_violation_ratio": float(separation_ratio),
        "constraint_distance": float(constraint_distance),
        "candidate_feasibility_progress": float(1.0 / (1.0 + constraint_distance)),
        "objectives": objectives,
        "weighted_fitness": float(objective_cost),
    }


def evaluate_genome(
    genome: Sequence[Sequence[float]],
    scenario: dict[str, Any],
    preference: Sequence[float],
    source: str = "sac",
) -> Candidate:
    canonical = [tuple(map(float, gene)) for gene in genome]
    fitness, simulation = ga.valuta_individuo(canonical, scenario)
    return Candidate(canonical, tuple(map(float, fitness)), simulation, normalise_preference(preference), source)


def candidate_from_evaluation(
    genome: Sequence[Sequence[float]],
    fitness: Sequence[float],
    simulation: dict[str, Any],
    preference: Sequence[float] = (1.0, 1.0, 1.0),
    source: str = "random",
) -> Candidate:
    """Adatta una valutazione gia' effettuata dal runner, senza risimularla."""
    return Candidate(
        [tuple(map(float, gene)) for gene in genome],
        tuple(map(float, fitness)), simulation, normalise_preference(preference), source,
    )


def _candidate_key(candidate: Candidate) -> tuple[float, ...]:
    return tuple(round(float(value), 9) for gene in candidate.genome for value in gene)


def _archive_candidates(candidates: Sequence[Candidate], capacity: int) -> list[Candidate]:
    """Stessa ammissibilita' dell'archivio Gen0 del GA, senza toccare il GA."""
    feasible = [
        candidate for candidate in candidates
        if candidate.simulation["feasible"]
        and candidate.simulation["target_reached"]
        and candidate.simulation["target_constraint_violation_nm"] <= ga.EPS
    ]
    unique = {_candidate_key(candidate): candidate for candidate in feasible}
    return list(tools.selNSGA2(list(unique.values()), min(capacity, len(unique)))) if unique else []


def _archive_hypervolume(
    candidates: Sequence[Candidate], scenario: dict[str, Any], n_segments: int,
) -> float:
    return pareto_hypervolume(
        [raw_objectives(candidate.simulation, scenario) for candidate in candidates], n_segments,
    )


def population_quality(
    population: Sequence[Candidate],
    scenario: dict[str, Any],
    n_segments: int,
    archive: Sequence[Candidate] | None = None,
) -> dict[str, float]:
    """Qualita' densa dell'intera Gen0, normalizzata da limiti fisici."""
    distances = [
        max(_constraint_ratios(item.simulation))
        for item in population
    ]
    best_distance = min(distances, default=math.inf)
    progresses = [1.0 / (1.0 + distance) for distance in distances]
    feasibility_progress = max(progresses, default=0.0)
    mean_feasibility_progress = statistics.fmean(progresses) if progresses else 0.0
    feasible_rate = (
        sum(
            item.simulation["feasible"] and item.simulation["target_reached"]
            and item.simulation["target_constraint_violation_nm"] <= ga.EPS
            for item in population
        ) / len(population)
        if population else 0.0
    )
    feasible_archive = (
        list(archive)
        if archive is not None
        else _archive_candidates(population, _STATE_ARCHIVE_CAPACITY)
    )
    hypervolume = _archive_hypervolume(feasible_archive, scenario, n_segments)
    return {
        "quality": float(
            hypervolume
            + (feasibility_progress + mean_feasibility_progress + feasible_rate) / 3.0
        ),
        "feasibility_progress": float(feasibility_progress),
        "mean_feasibility_progress": float(mean_feasibility_progress),
        "feasible_rate": float(feasible_rate),
        "best_constraint_distance": float(best_distance),
        "hypervolume": float(hypervolume),
    }


def _population_observation(
    scenario: dict[str, Any],
    preference: Sequence[float],
    population: Sequence[Candidate],
    *,
    n_segments: int,
    step_index: int,
    seed_count: int,
    population_capacity: int,
    include_feasibility_progress: bool,
) -> np.ndarray:
    """Scenario, preferenza e intera Gen0 corrente, inclusi gli infeasible."""
    if population_capacity != _STATE_POPULATION_CAPACITY:
        raise ValueError("pop_size diverso dal checkpoint: riaddestrare il seeder")
    if len(population) > population_capacity:
        raise ValueError("popolazione oltre la capacita' del checkpoint")
    violation_upper = max(
        math.hypot(float(scn["area_size"]), float(scn["area_size"])) + float(scn["separation_min"]),
        ga.EPS,
    )
    rows = []
    for item in population:
        simulation = item.simulation
        features = (
            *normalised_objectives(raw_objectives(simulation, scenario), n_segments),
            _clamp(float(simulation["constraint_violation"]) / violation_upper, 0.0, 1.0),
            float(
                simulation["feasible"] and simulation["target_reached"]
                and simulation["target_constraint_violation_nm"] <= ga.EPS
            ),
        )
        rows.append((features, item))
    rows.sort(key=lambda row: (*row[0], _candidate_key(row[1])))
    population_state = np.full(
        (_STATE_POPULATION_CAPACITY, _POPULATION_FEATURE_DIM), -1.0, dtype=np.float32,
    )
    for index, (features, _) in enumerate(rows[:_STATE_POPULATION_CAPACITY]):
        population_state[index] = features
    archive = _archive_candidates(population, _STATE_ARCHIVE_CAPACITY)
    quality = population_quality(population, scenario, n_segments, archive)
    extras = [
        _clamp(quality["hypervolume"] / (1.001 ** 3), 0.0, 1.0),
        _clamp(len(archive) / max(_STATE_ARCHIVE_CAPACITY, 1), 0.0, 1.0),
        _clamp(step_index / max(seed_count, 1), 0.0, 1.0),
    ]
    if include_feasibility_progress:
        extras.append(_clamp(quality["feasibility_progress"], 0.0, 1.0))
    state = np.concatenate((
        observation(scenario, preference),
        population_state.reshape(-1),
        np.asarray(extras, dtype=np.float32),
    ))
    expected = STATEFUL_OBSERVATION_DIM if include_feasibility_progress else LEGACY_POPULATION_OBSERVATION_DIM
    if state.shape != (expected,) or not np.isfinite(state).all():
        raise ValueError("osservazione di popolazione non valida")
    return state.astype(np.float32, copy=False)


def population_observation(
    scenario: dict[str, Any],
    preference: Sequence[float],
    population: Sequence[Candidate],
    *,
    n_segments: int,
    step_index: int,
    seed_count: int,
    population_capacity: int,
) -> np.ndarray:
    return _population_observation(
        scenario, preference, population, n_segments=n_segments, step_index=step_index,
        seed_count=seed_count, population_capacity=population_capacity,
        include_feasibility_progress=True,
    )


def _legacy_population_observation(
    scenario: dict[str, Any], preference: Sequence[float], population: Sequence[Candidate],
    *, n_segments: int, step_index: int, seed_count: int,
) -> np.ndarray:
    """Compatibilita' dei checkpoint v5 senza feasibility progress."""
    return _population_observation(
        scenario, preference, population, n_segments=n_segments, step_index=step_index,
        seed_count=seed_count, population_capacity=_STATE_POPULATION_CAPACITY,
        include_feasibility_progress=False,
    )


def _legacy_archive_observation(
    scenario: dict[str, Any], preference: Sequence[float], population: Sequence[Candidate],
    *, n_segments: int, step_index: int, seed_count: int,
) -> np.ndarray:
    """Compatibilita' dei checkpoint v4 gia' in validazione."""
    archive = _archive_candidates(population, _STATE_ARCHIVE_CAPACITY)
    archive_state = np.ones((_STATE_ARCHIVE_CAPACITY, PREFERENCE_DIM), dtype=np.float32)
    ordered = sorted(
        archive,
        key=lambda item: (*normalised_objectives(raw_objectives(item.simulation, scenario), n_segments), _candidate_key(item)),
    )
    for index, item in enumerate(ordered):
        archive_state[index] = normalised_objectives(raw_objectives(item.simulation, scenario), n_segments)
    state = np.concatenate((
        observation(scenario, preference), archive_state.reshape(-1),
        np.asarray((
            _clamp(_archive_hypervolume(archive, scenario, n_segments) / (1.001 ** 3), 0.0, 1.0),
            _clamp(len(archive) / max(_STATE_ARCHIVE_CAPACITY, 1), 0.0, 1.0),
            _clamp(step_index / max(seed_count, 1), 0.0, 1.0),
        ), dtype=np.float32),
    ))
    if state.shape != (LEGACY_STATEFUL_OBSERVATION_DIM,):
        raise ValueError("osservazione legacy non valida")
    return state


def is_stateful_model(model: SAC) -> bool:
    return tuple(model.observation_space.shape) in {
        (LEGACY_STATEFUL_OBSERVATION_DIM,), (LEGACY_POPULATION_OBSERVATION_DIM,),
        (STATEFUL_OBSERVATION_DIM,),
    }


def generate_population_candidates(
    model: SAC,
    scenario: dict[str, Any],
    count: int,
    seed: int,
    *,
    n_segments: int,
    baseline_candidates: Sequence[Candidate],
) -> tuple[list[Candidate], float]:
    """Genera i seed uno alla volta sullo stesso archivio visto in training."""
    if not is_stateful_model(model):
        raise ValueError("il checkpoint non usa lo stato di popolazione")
    preferences = preference_samples(count, seed)
    population = list(baseline_candidates)
    candidates: list[Candidate] = []
    inference_seconds = 0.0
    for index, preference in enumerate(preferences):
        shape = tuple(model.observation_space.shape)
        state = (
            population_observation(
                scenario, preference, population, n_segments=n_segments, step_index=index,
                seed_count=len(preferences), population_capacity=_STATE_POPULATION_CAPACITY,
            )
            if shape == (STATEFUL_OBSERVATION_DIM,)
            else _legacy_population_observation(
                scenario, preference, population, n_segments=n_segments,
                step_index=index, seed_count=len(preferences),
            )
            if shape == (LEGACY_POPULATION_OBSERVATION_DIM,)
            else _legacy_archive_observation(
                scenario, preference, population, n_segments=n_segments,
                step_index=index, seed_count=len(preferences),
            )
        )
        started = time.perf_counter()
        action, _ = model.predict(state, deterministic=True)
        inference_seconds += time.perf_counter() - started
        genome = decode_action(np.asarray(action, dtype=np.float64), scenario, n_segments)
        candidate = evaluate_genome(
            _project_genome_to_target(genome, scenario, 1.0), scenario, preference,
        )
        candidates.append(candidate)
        population.append(candidate)
    return candidates, inference_seconds


def generate_candidates(
    model: SAC,
    scenario: dict[str, Any],
    count: int,
    seed: int,
    *,
    n_segments: int,
) -> list[tuple[list[tuple[float, float, float]], tuple[float, float, float]]]:
    """Genera un candidato per preferenza Pareto, senza campionamento extra."""
    if is_stateful_model(model):
        raise ValueError("usare generate_population_candidates per checkpoint stateful")
    if tuple(model.observation_space.shape) != (OBSERVATION_DIM,):
        raise ValueError("checkpoint incompatibile con l'osservazione")
    preferences = preference_samples(count, seed)
    if not preferences:
        return []
    batch = np.stack([observation(scenario, preference) for preference in preferences])
    actions, _ = model.predict(batch, deterministic=True)
    actions = np.asarray(actions, dtype=np.float64).reshape(len(preferences), 3 * n_segments)
    return [
        (_project_genome_to_target(
            decode_action(action, scenario, n_segments), scenario, 1.0,
        ), preference)
        for action, preference in zip(actions, preferences)
    ]


def evaluate_generated_candidates(
    model: SAC,
    scenario: dict[str, Any],
    count: int,
    seed: int,
    *,
    n_segments: int,
) -> list[Candidate]:
    if is_stateful_model(model):
        raise ValueError("usare generate_population_candidates per checkpoint stateful")
    return [
        evaluate_genome(genome, scenario, preference)
        for genome, preference in generate_candidates(model, scenario, count, seed, n_segments=n_segments)
    ]


def select_candidates(candidates: Sequence[Candidate], count: int) -> list[Candidate]:
    """Usa le fitness e la constraint-domination canoniche del GA."""
    return list(tools.selNSGA2(list(candidates), min(count, len(candidates)))) if count > 0 else []


def _history_files(root: Path, generation: int, source: str = "raw") -> list[Path]:
    if root.is_file():
        return [root]
    if generation < 0:
        raise ValueError("generation deve essere non negativa")
    if source not in {"raw", "pruned"}:
        raise ValueError("source deve essere raw o pruned")
    pruned = sorted(root.rglob(f"*_pareto_front_{generation}_pruned.json"))
    raw = sorted(root.rglob(f"*_pareto_front_{generation}.json"))
    return raw if source == "raw" else (pruned or raw)


def _demo_seed(key: str) -> int:
    return int(key[:16], 16) % (2 ** 32)


def load_historical_scenarios(
    root: str | Path,
    *,
    n_segments: int,
    front_generation: int = 250,
    front_source: str = "raw",
    max_demos_per_scenario: int = 24,
    max_files: int | None = None,
) -> tuple[list[HistoricalScenario], dict[str, Any]]:
    """Carica il fronte richiesto e associa una soluzione a ogni preferenza."""
    if max_demos_per_scenario <= 0:
        raise ValueError("max_demos_per_scenario deve essere positivo")
    paths = _history_files(Path(root), front_generation, front_source)
    if max_files is not None:
        paths = paths[:max_files]
    records: list[HistoricalScenario] = []
    seen: set[str] = set()
    report = {
        "front_generation": front_generation, "front_source": front_source,
        "files": len(paths), "duplicate_scenarios": 0, "invalid_genomes": 0,
        "infeasible_genomes": 0, "front_solutions": 0, "demos": 0,
        "generation_population_solutions": 0, "generation_population_infeasible": 0,
    }
    for path in paths:
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
            raw = document["scenario"]
            key = scenario_key(raw)
            if key in seen:
                report["duplicate_scenarios"] += 1
                continue
            scenario = prepare_scenario(raw)
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            report["invalid_genomes"] += 1
            continue
        candidates: list[Candidate] = []
        for item in document.get("population", []):
            try:
                action = encode_genome(item["genome"], scenario, n_segments)
                genome = decode_action(action, scenario, n_segments)
                candidate = evaluate_genome(genome, scenario, (1.0, 1.0, 1.0), "history")
                if not candidate.simulation["feasible"]:
                    report["infeasible_genomes"] += 1
                    continue
                candidates.append(candidate)
            except (KeyError, TypeError, ValueError, RuntimeError):
                report["invalid_genomes"] += 1
        seen.add(key)
        report["front_solutions"] += len(candidates)
        if not candidates:
            continue
        negatives: list[Candidate] = []
        for item in document.get("generation_population", []):
            try:
                action = encode_genome(item["genome"], scenario, n_segments)
                genome = decode_action(action, scenario, n_segments)
                candidate = evaluate_genome(genome, scenario, (1.0, 1.0, 1.0), "generation_population")
                report["generation_population_solutions"] += 1
                if not candidate.simulation["feasible"]:
                    negatives.append(candidate)
                    report["generation_population_infeasible"] += 1
            except (KeyError, TypeError, ValueError, RuntimeError):
                report["invalid_genomes"] += 1
        objectives = [normalised_objectives(raw_objectives(item.simulation, scenario), n_segments) for item in candidates]
        demos: list[Demo] = []
        for preference in preference_samples(max_demos_per_scenario, _demo_seed(key)):
            index = min(
                range(len(candidates)),
                key=lambda value: sum(weight * objective for weight, objective in zip(preference, objectives[value])),
            )
            candidate = candidates[index]
            demos.append(Demo(encode_genome(candidate.genome, scenario, n_segments), preference, candidate))
        report["demos"] += len(demos)
        records.append(HistoricalScenario(key, scenario, demos, str(path), negatives))
    if not records:
        raise ValueError(f"nessun demo valido in {root}")
    return records, report


def split_scenarios(
    records: Sequence[HistoricalScenario],
    validation_fraction: float,
    seed: int,
) -> tuple[list[HistoricalScenario], list[HistoricalScenario]]:
    if not 0.0 < validation_fraction < 1.0 or len(records) < 2:
        raise ValueError("validation_fraction deve essere in (0, 1)")
    ordered = sorted(records, key=lambda record: hashlib.sha256(f"{seed}:{record.key}".encode()).hexdigest())
    validation_count = min(len(ordered) - 1, max(1, round(len(ordered) * validation_fraction)))
    validation, train = ordered[:validation_count], ordered[validation_count:]
    return train, validation


def split_scenarios_from_metadata(
    records: Sequence[HistoricalScenario], metadata_path: str | Path,
) -> tuple[list[HistoricalScenario], list[HistoricalScenario]]:
    """Riusa lo split di un clone precedente per un confronto appaiato."""
    metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    train_keys = set(metadata["train_scenarios"])
    validation_keys = set(metadata["validation_scenarios"])
    by_key = {record.key: record for record in records}
    missing = (train_keys | validation_keys) - set(by_key)
    if missing:
        raise ValueError(f"fronti richiesti mancanti per {len(missing)} scenari dello split")
    return (
        [record for record in records if record.key in train_keys],
        [record for record in records if record.key in validation_keys],
    )


def _native_random_genomes(
    scenario: dict[str, Any], n_segments: int, count: int, initialization_seed: int,
) -> list[list[tuple[float, float, float]]]:
    """Richiama l'inizializzatore del GA senza alterarne lo stato RNG esterno."""
    state = random.getstate()
    try:
        random.seed(initialization_seed)
        horizon = max_time(scenario)
        return [
            ga.init_individuo_random(
                n_segments, (scn["speed_min"], scn["speed_max"]), scn["max_turn_angle_deg"], (0.0, horizon),
            )
            for _ in range(count)
        ]
    finally:
        random.setstate(state)


class MapSeederEnv(gym.Env[np.ndarray, np.ndarray]):
    """Un episodio e' una Gen0: seed C0 + quota casuale nativa del GA."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        scenarios: Sequence[HistoricalScenario],
        n_segments: int,
        *,
        population_size: int = 100,
        sac_fraction: float = 0.6,
    ) -> None:
        self.scenarios = list(scenarios)
        if not self.scenarios:
            raise ValueError("nessuno scenario per l'environment")
        if population_size <= 0 or not 0.0 < sac_fraction <= 1.0:
            raise ValueError("popolazione o quota C0 non valide")
        self.n_segments = int(n_segments)
        self.population_size = int(population_size)
        if self.population_size > _STATE_POPULATION_CAPACITY:
            raise ValueError("popolazione oltre la capacita' del checkpoint")
        self.seeded_count = min(self.population_size, round(self.population_size * sac_fraction))
        if self.seeded_count <= 0:
            raise ValueError("la quota C0 non produce alcun seed")
        self.random_count = self.population_size - self.seeded_count
        self.archive_capacity = _STATE_ARCHIVE_CAPACITY
        self.action_space = spaces.Box(-1.0, 1.0, shape=(3 * self.n_segments,), dtype=np.float32)
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(OBSERVATION_DIM,), dtype=np.float32)
        self.current: HistoricalScenario | None = None
        self.preferences: list[tuple[float, float, float]] = []
        self.population: list[Candidate] = []
        self.archive: list[Candidate] = []
        self.step_index = 0
        self.initial_hypervolume = 0.0
        self.current_hypervolume = 0.0
        self.initial_quality = 0.0
        self.current_quality = 0.0
        self.initialization_seed = 0

    def _current_preference(self) -> tuple[float, float, float]:
        return self.preferences[min(self.step_index, self.seeded_count - 1)]

    def _observation(self) -> np.ndarray:
        if self.current is None:
            raise RuntimeError("reset deve precedere osservazione")
        return observation(self.current.scenario, self._current_preference())

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        options = options or {}
        index = int(options.get("scenario_index", self.np_random.integers(len(self.scenarios))))
        self.current = self.scenarios[index % len(self.scenarios)]
        self.initialization_seed = int(options.get("initialization_seed", self.np_random.integers(2 ** 32)))
        supplied = options.get("preferences")
        if supplied is None:
            self.preferences = preference_samples(self.seeded_count, self.initialization_seed)
        else:
            self.preferences = [normalise_preference(preference) for preference in supplied]
            if len(self.preferences) != self.seeded_count:
                raise ValueError("numero di preferenze non coerente con i seed C0")
        baseline = [
            evaluate_genome(genome, self.current.scenario, (1.0, 1.0, 1.0), "random")
            for genome in _native_random_genomes(
                self.current.scenario, self.n_segments, self.random_count, self.initialization_seed,
            )
        ]
        self.population = baseline
        self.archive = _archive_candidates(self.population, self.archive_capacity)
        self.step_index = 0
        quality = population_quality(self.population, self.current.scenario, self.n_segments, self.archive)
        self.initial_hypervolume = quality["hypervolume"]
        self.current_hypervolume = quality["hypervolume"]
        self.initial_quality = quality["quality"]
        self.current_quality = quality["quality"]
        return self._observation(), {
            "scenario_key": self.current.key,
            "population_size": self.population_size,
            "seeded_count": self.seeded_count,
            "random_count": self.random_count,
            "initialization_seed": self.initialization_seed,
            "initial_hypervolume": self.initial_hypervolume,
            "initial_quality": self.initial_quality,
            "initial_feasibility_progress": quality["feasibility_progress"],
            "initial_best_constraint_distance": quality["best_constraint_distance"],
        }

    def step(self, action: np.ndarray):
        if self.current is None:
            raise RuntimeError("reset deve precedere step")
        preference = self._current_preference()
        genome = decode_action(action, self.current.scenario, self.n_segments)
        candidate = evaluate_genome(
            _project_genome_to_target(genome, self.current.scenario, 1.0),
            self.current.scenario, preference,
        )
        hypervolume_before = self.current_hypervolume
        quality_before = self.current_quality
        self.population.append(candidate)
        self.archive = _archive_candidates(self.population, self.archive_capacity)
        quality = population_quality(self.population, self.current.scenario, self.n_segments, self.archive)
        self.current_hypervolume = quality["hypervolume"]
        self.current_quality = quality["quality"]
        hypervolume_delta = self.current_hypervolume - hypervolume_before
        reward = self.current_quality - quality_before
        values = reward_components(candidate.simulation, self.current.scenario, preference, self.n_segments)
        seed_index = self.step_index
        self.step_index += 1
        terminated = self.step_index >= self.seeded_count
        return self._observation(), float(reward), terminated, False, {
            **values,
            "reward": float(reward),
            "preference": preference,
            "seed_index": seed_index,
            "seed_count": self.seeded_count,
            "quality_before": quality_before,
            "quality_after": self.current_quality,
            "feasibility_progress": quality["feasibility_progress"],
            "best_constraint_distance": quality["best_constraint_distance"],
            "hypervolume_before": hypervolume_before,
            "hypervolume_after": self.current_hypervolume,
            "hypervolume_delta": hypervolume_delta,
            "archive_size": len(self.archive),
        }


def build_demo_transitions(
    scenarios: Sequence[HistoricalScenario],
    n_segments: int,
    *,
    population_size: int,
    sac_fraction: float,
    augmentations: int = 1,
    seed: int = 0,
    negative_pool_size: int | None = None,
    negative_source: str = "auto",
) -> list[DemoTransition]:
    """Replay offline nello stesso MDP della Gen0 usata dal seeder."""
    if augmentations <= 0:
        raise ValueError("augmentations deve essere positivo")
    if negative_source not in {"auto", "random", "generation-population"}:
        raise ValueError("negative_source non valido")
    seeded_count = min(population_size, round(population_size * sac_fraction))
    random_count = population_size - seeded_count
    archive_capacity = _STATE_ARCHIVE_CAPACITY
    transitions: list[DemoTransition] = []
    for record in scenarios:
        if len(record.demos) < seeded_count:
            raise ValueError("demo insufficienti per ricostruire la Gen0")
        demos = record.demos[:seeded_count]
        for augmentation in range(augmentations):
            initialization_seed = _demo_seed(hashlib.sha256(
                f"{seed}:{record.key}:{augmentation}".encode(),
            ).hexdigest())
            candidate_pool_size = max(random_count, negative_pool_size or 0)
            candidate_pool = [
                evaluate_genome(genome, record.scenario, (1.0, 1.0, 1.0), "random")
                for genome in _native_random_genomes(
                    record.scenario, n_segments, candidate_pool_size, initialization_seed,
                )
            ]
            baseline = candidate_pool[:random_count]
            random_unsafe = [candidate for candidate in candidate_pool if not candidate.simulation["feasible"]]
            if negative_source == "generation-population":
                unsafe, negative_origin = record.negatives, "generation_population"
            elif negative_source == "random":
                unsafe, negative_origin = random_unsafe, "random"
            elif record.negatives:
                unsafe, negative_origin = record.negatives, "generation_population"
            else:
                unsafe, negative_origin = random_unsafe, "random"
            population = list(baseline)
            archive = _archive_candidates(population, archive_capacity)
            current_quality = population_quality(population, record.scenario, n_segments, archive)["quality"]
            for index, demo in enumerate(demos):
                current = observation(record.scenario, demo.preference)
                population.append(demo.candidate)
                archive = _archive_candidates(population, archive_capacity)
                next_quality = population_quality(population, record.scenario, n_segments, archive)["quality"]
                done = index + 1 >= seeded_count
                next_preference = demos[min(index + 1, seeded_count - 1)].preference
                following = observation(record.scenario, next_preference)
                negative = min(
                    unsafe,
                    key=lambda candidate: sum(
                        weight * objective
                        for weight, objective in zip(
                            demo.preference,
                            normalised_objectives(
                                raw_objectives(candidate.simulation, record.scenario), n_segments,
                            ),
                        )
                    ),
                    default=None,
                )
                transitions.append(DemoTransition(
                    current, demo.action, following,
                    float(next_quality - current_quality), done,
                    None if negative is None else encode_genome(negative.genome, record.scenario, n_segments),
                    0.0 if negative is None else max(_constraint_ratios(negative.simulation)),
                    "none" if negative is None else negative_origin,
                ))
                current_quality = next_quality
    if not transitions:
        raise ValueError("nessuna transizione demo valida")
    return transitions


def _demo_tensors(
    model: SAC, transitions: Sequence[DemoTransition],
) -> tuple[th.Tensor, th.Tensor, th.Tensor, th.Tensor]:
    if not transitions:
        raise ValueError("nessuna demo valida per behaviour cloning")
    actions = np.asarray([item.action for item in transitions])
    negative_actions = np.asarray([
        item.action if item.negative_action is None else item.negative_action
        for item in transitions
    ])
    return (
        th.as_tensor(np.asarray([item.observation for item in transitions]), device=model.device),
        th.as_tensor(actions, device=model.device),
        th.as_tensor(negative_actions, device=model.device),
        th.as_tensor(
            np.asarray([item.negative_constraint_distance for item in transitions], dtype=np.float32),
            device=model.device,
        ),
    )


def violation_weight(distance: th.Tensor, maximum: float) -> th.Tensor:
    """Peso monotono in [1, maximum]; zero identifica una negative assente."""
    if maximum < 1.0:
        raise ValueError("negative_weight_clip deve essere almeno 1")
    positive = distance > 0.0
    bounded = 1.0 + (maximum - 1.0) * distance / (1.0 + distance)
    return th.where(positive, bounded, th.zeros_like(distance))


def contrastive_safety_loss(
    safe_logprob: th.Tensor,
    unsafe_logprob: th.Tensor,
    weights: th.Tensor,
    margin: float,
) -> th.Tensor:
    valid = weights > 0.0
    if not th.any(valid):
        return safe_logprob.sum() * 0.0
    return (
        weights[valid]
        * th.nn.functional.softplus(margin + unsafe_logprob[valid] - safe_logprob[valid])
    ).mean()


def _actor_bc_step(
    model: SAC,
    observations: th.Tensor,
    actions: th.Tensor,
    negative_actions: th.Tensor,
    negative_distances: th.Tensor,
    indices: np.ndarray,
    *,
    lambda_safety: float,
    safety_margin_loss: float,
    negative_weight_clip: float,
) -> dict[str, float]:
    mean, log_std, kwargs = model.actor.get_action_dist_params(observations[indices])
    distribution = model.actor.action_dist.proba_distribution(mean, log_std, **kwargs)
    safe_logprob = distribution.log_prob(actions[indices])
    bc_loss = th.nn.functional.mse_loss(distribution.mode(), actions[indices])
    safety_loss = bc_loss * 0.0
    weights = violation_weight(negative_distances[indices], negative_weight_clip)
    unsafe_logprob = safe_logprob.detach()
    if th.any(weights > 0.0):
        if lambda_safety > 0.0:
            unsafe_logprob = distribution.log_prob(negative_actions[indices])
            safety_loss = contrastive_safety_loss(
                safe_logprob, unsafe_logprob, weights, safety_margin_loss,
            )
        else:
            with th.no_grad():
                unsafe_logprob = distribution.log_prob(negative_actions[indices])
    loss = bc_loss + lambda_safety * safety_loss
    model.actor.optimizer.zero_grad(set_to_none=True)
    loss.backward()
    th.nn.utils.clip_grad_norm_(model.actor.parameters(), 10.0)
    model.actor.optimizer.step()
    valid = weights > 0.0
    return {
        "total_loss": float(loss.detach().cpu()),
        "bc_loss": float(bc_loss.detach().cpu()),
        "safety_loss": float(safety_loss.detach().cpu()),
        "positive_logprob": float(safe_logprob.detach().mean().cpu()),
        "negative_logprob": (
            float(unsafe_logprob.detach()[valid].mean().cpu()) if th.any(valid) else 0.0
        ),
        "safe_minus_unsafe_logprob_margin": (
            float((safe_logprob.detach()[valid] - unsafe_logprob.detach()[valid]).mean().cpu())
            if th.any(valid) else 0.0
        ),
        "mean_violation_weight": float(weights[valid].mean().cpu()) if th.any(valid) else 0.0,
    }


def pretrain_actor(
    model: SAC,
    transitions: Sequence[DemoTransition],
    steps: int,
    batch_size: int,
    seed: int,
    *,
    lambda_safety: float = 0.0,
    safety_margin_loss: float = 1.0,
    negative_weight_clip: float = 3.0,
    metrics: dict[str, float] | None = None,
) -> float:
    """Behaviour cloning C0 sulle azioni dei fronti Pareto pruned."""
    if steps <= 0:
        return 0.0
    if lambda_safety < 0.0 or safety_margin_loss < 0.0 or negative_weight_clip < 1.0:
        raise ValueError("parametri safety non validi")
    observations, actions, negative_actions, negative_distances = _demo_tensors(model, transitions)
    rng, history = np.random.default_rng(seed), []
    model.actor.train()
    for _ in range(steps):
        index = rng.integers(len(actions), size=min(batch_size, len(actions)))
        history.append(_actor_bc_step(
            model, observations, actions, negative_actions, negative_distances, index,
            lambda_safety=lambda_safety,
            safety_margin_loss=safety_margin_loss,
            negative_weight_clip=negative_weight_clip,
        ))
    if metrics is not None:
        metrics.update({
            key: float(statistics.fmean(item[key] for item in history))
            for key in history[0]
        })
        metrics["positive_example_count"] = len(transitions)
        metrics["negative_example_count"] = sum(
            item.negative_action is not None for item in transitions
        )
        metrics["generation_population_negative_example_count"] = sum(
            item.negative_origin == "generation_population" for item in transitions
        )
        metrics["random_negative_example_count"] = sum(
            item.negative_origin == "random" for item in transitions
        )
    return float(statistics.fmean(item["total_loss"] for item in history))


def _model_path(run_dir: Path, checkpoint: str) -> Path:
    name = checkpoint if checkpoint.endswith(".zip") else f"{checkpoint}_model.zip"
    path = run_dir / name
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def load_model(path: str | Path, *, device: str = "auto") -> Any:
    resolved = Path(path).resolve()
    key = (str(resolved), str(device))
    model = _MODEL_CACHE.get(key)
    if model is None:
        metadata_path = resolved.parent / "metadata.json"
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            metadata = {}
        if metadata.get("model_adapter") == "residual_to_bc":
            from ga.online_sac.pipeline import load_residual_model
            model = load_residual_model(resolved, device=device)
        else:
            model = SAC.load(str(resolved), device=device)
        _MODEL_CACHE[key] = model
    if tuple(model.action_space.shape) != (3 * int(scn["n_segments"]),):
        raise ValueError("checkpoint incompatibile con n_segments corrente")
    if tuple(model.observation_space.shape) not in {
        (OBSERVATION_DIM,), (LEGACY_STATEFUL_OBSERVATION_DIM,),
        (LEGACY_POPULATION_OBSERVATION_DIM,), (STATEFUL_OBSERVATION_DIM,),
    }:
        raise ValueError("checkpoint incompatibile con l'osservazione f1/f2/f3")
    return model


def _write_metadata(
    run_dir: Path,
    args: argparse.Namespace,
    train: Sequence[HistoricalScenario],
    validation: Sequence[HistoricalScenario],
    report: dict[str, Any],
) -> None:
    metadata = {
        "model_kind": "map_sac_behavioral_clone",
        "training_type": "offline_imitation_learning",
        "online_rl": False,
        "critic_used_for_training": False,
        "clone_version": "safety_aware" if args.lambda_safety > 0.0 else "legacy_c0",
        "data": str(args.data),
        "front_generation": args.front_generation,
        "front_source": args.front_source,
        "seed": args.seed,
        "n_segments": args.n_segments,
        "train_scenarios": [item.key for item in train],
        "validation_scenarios": [item.key for item in validation],
        "history_report": report,
        "objective_contract": {
            "fitness": ["f1_path_length", "f2_target_error", "f3_bearing_error"],
            "constraints": ["target_error_tolerance_nm", "separation_min"],
            "normalisation": "physical configuration only; no dataset statistics",
            "population": {
                "population_size": args.population,
                "sac_fraction": args.sac_fraction,
                "native_random_fraction": 1.0 - args.sac_fraction,
            },
            "state": "scenario and preference",
            "policy": "C0 behaviour cloning of Pareto genotypes",
            "target_projection": "final active segment projected to the scenario target",
            "demo_augmentations": args.demo_augmentations,
        },
        "selection_rule": {
            "validation": "paired GA baseline vs C0 on internal hold-out",
            "primary": "evaluations to 95% and 100% of baseline Gen250 quality",
            "secondary": "same-generation hypervolume curve with final quality non-regression",
        },
        "safety_training": {
            "enabled": args.lambda_safety > 0.0,
            "lambda_safety": args.lambda_safety,
            "margin_loss": args.safety_margin_loss,
            "negative_weight_clip": args.negative_weight_clip,
            "negative_pool_size": args.negative_pool_size,
            "negative_source": args.negative_source,
            "positive_weighting_enabled": False,
        },
        "external_test_used": False,
    }
    (run_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def command_train(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    if run_dir.exists() and any(run_dir.glob("*_model.zip")):
        raise FileExistsError(f"run-dir contiene gia' checkpoint: {run_dir}")
    print(
        f"[C0] caricamento fronti {args.front_source} Gen{args.front_generation} da {args.data}",
        flush=True,
    )
    random.seed(args.seed)
    np.random.seed(args.seed)
    th.manual_seed(args.seed)
    seeded_count = min(args.population, round(args.population * args.sac_fraction))
    demo_limit = max(args.max_demos_per_scenario, seeded_count)
    records, history_report = load_historical_scenarios(
        args.data, n_segments=args.n_segments,
        front_generation=args.front_generation,
        front_source=args.front_source,
        max_demos_per_scenario=demo_limit, max_files=args.max_files,
    )
    if args.split_from:
        train, validation = split_scenarios_from_metadata(records, args.split_from)
        split_report: dict[str, str] = {"mode": "metadata", "source": str(args.split_from)}
    else:
        train, validation = split_scenarios(records, args.validation_fraction, args.seed)
        split_report = {"mode": "hash"}
    print(
        f"[C0] scenari: train={len(train)}, validation={len(validation)}, "
        f"demo={history_report['demos']}",
        flush=True,
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_metadata(run_dir, args, train, validation, {"history": history_report, "split": split_report})

    base_env = MapSeederEnv(
        train, args.n_segments, population_size=args.population, sac_fraction=args.sac_fraction,
    )
    demo_transitions = build_demo_transitions(
        train, args.n_segments, population_size=args.population, sac_fraction=args.sac_fraction,
        augmentations=args.demo_augmentations, seed=args.seed,
        negative_pool_size=args.negative_pool_size,
        negative_source=args.negative_source,
    )
    if args.lambda_safety > 0.0 and args.negative_source == "generation-population" and not any(
        item.negative_action is not None for item in demo_transitions
    ):
        raise ValueError("generation_population non contiene negative canoniche per gli scenari train")
    model = SAC(
        "MlpPolicy", base_env, seed=args.seed, verbose=0, device=args.device,
        learning_rate=args.learning_rate, buffer_size=1, batch_size=args.batch_size,
        learning_starts=0, train_freq=1, gradient_steps=1, gamma=1.0, ent_coef=0.0,
    )
    print(
        f"[C0] behaviour cloning: {len(demo_transitions)} dimostrazioni "
        f"({args.demo_augmentations} Gen0 random/scenario)",
        flush=True,
    )
    training_metrics: dict[str, float] = {}
    total_loss = pretrain_actor(
        model, demo_transitions, args.actor_warm_steps, args.batch_size, args.seed,
        lambda_safety=args.lambda_safety,
        safety_margin_loss=args.safety_margin_loss,
        negative_weight_clip=args.negative_weight_clip,
        metrics=training_metrics,
    )
    demo_transition_count = len(demo_transitions)
    del demo_transitions
    model.save(str(run_dir / "checkpoint_0_model"))
    print("[C0] cloning completato; checkpoint_0_model.zip salvato", flush=True)
    report = {
        "kind": "c0_behavior_cloning",
        "model_kind": "map_sac_behavioral_clone",
        "training_type": "offline_imitation_learning",
        "online_rl": False,
        "critic_used_for_training": False,
        "clone_version": "safety_aware" if args.lambda_safety > 0.0 else "legacy_c0",
        "actor_warm_steps": args.actor_warm_steps,
        "train_scenarios": len(train),
        "validation_scenarios": len(validation),
        "demo_transitions": demo_transition_count,
        "demo_augmentations": args.demo_augmentations,
        "actor_bc_loss": training_metrics["bc_loss"],
        "actor_total_loss": total_loss,
        "training_metrics": training_metrics,
        "safety_training": {
            "enabled": args.lambda_safety > 0.0,
            "lambda_safety": args.lambda_safety,
            "margin_loss": args.safety_margin_loss,
            "negative_weight_clip": args.negative_weight_clip,
            "negative_pool_size": args.negative_pool_size,
            "negative_source": args.negative_source,
            "positive_weighting_enabled": False,
        },
        "population": {
            "population_size": base_env.population_size,
            "c0_seed_count": base_env.seeded_count,
            "native_random_count": base_env.random_count,
        },
        "model": "checkpoint_0_model.zip",
    }
    (run_dir / "training.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="addestra C0 per cloning sui fronti Pareto")
    train.add_argument("--data", required=True)
    train.add_argument("--run-dir", required=True)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--front-generation", type=int, default=250)
    train.add_argument("--front-source", choices=("raw", "pruned"), default="raw")
    train.add_argument(
        "--split-from",
        help="metadata.json di un clone da cui riusare train/validation per confronto appaiato",
    )
    train.add_argument("--n-segments", type=int, default=int(scn["n_segments"]))
    train.add_argument("--population", type=int, default=int(scn["pop_size"]))
    train.add_argument("--sac-fraction", type=float, default=0.6)
    train.add_argument("--validation-fraction", type=float, default=0.2)
    train.add_argument("--max-demos-per-scenario", type=int, default=24)
    train.add_argument(
        "--demo-augmentations", type=int, default=2,
        help="Popolazioni random Gen0 diverse ricostruite per ogni scenario demo.",
    )
    train.add_argument("--max-files", type=int, default=None)
    train.add_argument("--actor-warm-steps", type=int, default=4_000)
    train.add_argument("--learning-rate", type=float, default=3e-4)
    train.add_argument("--batch-size", type=int, default=256)
    train.add_argument("--lambda-safety", type=float, default=0.0)
    train.add_argument("--safety-margin-loss", type=float, default=1.0)
    train.add_argument("--negative-weight-clip", type=float, default=3.0)
    train.add_argument("--negative-pool-size", type=int, default=40)
    train.add_argument(
        "--negative-source", choices=("auto", "random", "generation-population"), default="auto",
        help="Origine delle negative unsafe: auto usa generation_population se disponibile.",
    )
    train.add_argument("--device", default="auto")
    train.set_defaults(function=command_train)
    from .experiments import add_parsers
    add_parsers(commands)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "train" and (
        args.max_demos_per_scenario <= 0 or args.actor_warm_steps <= 0
        or args.demo_augmentations <= 0
        or args.learning_rate <= 0.0 or args.batch_size <= 0
        or args.population <= 0 or not 0.0 < args.sac_fraction <= 1.0
        or round(args.population * args.sac_fraction) <= 0
        or not 0.0 < args.validation_fraction < 1.0
        or args.front_generation < 0
        or args.lambda_safety < 0.0 or args.safety_margin_loss < 0.0
        or args.negative_weight_clip < 1.0
        or args.negative_pool_size < 0
    ):
        raise SystemExit("parametri train non validi")
    return int(args.function(args))


if __name__ == "__main__":
    raise SystemExit(main())
