
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import statistics
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .pipeline import _history_files, _model_path, pareto_hypervolume, scenario_key


def _metadata(run_dir: Path) -> dict[str, Any]:
    return json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))


def _load_inputs(
    paths: Sequence[str], *, front_generation: int = 250, front_source: str = "pruned",
) -> tuple[list[tuple[str, dict[str, Any]]], list[dict[str, Any]]]:
    from ga.run_nsga2 import load_scenarios

    unique: dict[str, tuple[str, dict[str, Any]]] = {}
    duplicates: list[dict[str, Any]] = []
    for path in paths:
        input_path = Path(path)
        fronts = (
            _history_files(input_path, front_generation, front_source)
            if input_path.is_dir()
            else [input_path] if input_path.suffix.lower() == ".json" else []
        )
        if fronts:
            for front in fronts:
                try:
                    scenario = json.loads(front.read_text(encoding="utf-8"))["scenario"]
                except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                    raise ValueError(f"fronte pruned non valido: {front}: {exc}") from exc
                key = scenario_key(scenario)
                if key in unique:
                    duplicates.append({"scenario_key": key, "first": unique[key][0], "duplicate": str(front)})
                else:
                    unique[key] = (str(front), scenario)
        else:
            for identifier, scenario in sorted(load_scenarios(path).items()):
                key = scenario_key(scenario)
                source = f"{path}:{identifier}"
                if key in unique:
                    duplicates.append({"scenario_key": key, "first": unique[key][0], "duplicate": source})
                else:
                    unique[key] = (source, scenario)
    return list(unique.values()), duplicates


def _hv(raw: Sequence[Sequence[float]]) -> float:
    """Ipervolume dei veri f1/f2/f3, normalizzati solo da limiti fisici."""
    return pareto_hypervolume(raw)


def _read_trace(path: Path, label: str, run_key: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            objectives = json.loads(raw["archive_objectives_json"])
            first_feasible = raw["first_feasible_evaluation"]
            rows.append({
                "run_key": run_key,
                "seeder": label,
                "generation": int(raw["generation"]),
                "evaluator_calls": int(raw["cumulative_evaluations"]),
                "initial_evaluator_calls": int(raw["initial_evaluations"]),
                "hypervolume": _hv(objectives),
                "feasible_rate": float(raw["feasible_rate"]),
                "median_constraint_violation": float(raw["median_constraint_violation"]),
                "archive_size": int(raw["archive_size"]),
                "exact_pareto_size": int(raw["exact_pareto_size"]),
                "_objectives": objectives,
                "first_feasible_evaluation": None if not first_feasible else int(first_feasible),
                "first_feasible_generation": raw["first_feasible_generation"] or None,
                "initialization_seconds": float(raw.get("initialization_seconds") or 0.0),
                "seeder_inference_seconds": float(raw.get("seeder_inference_seconds") or 0.0),
                "elapsed_seconds": float(raw["elapsed_seconds"]),
            })
    return rows


def _auc(trace: Sequence[dict[str, Any]]) -> float:
    if len(trace) < 2:
        return 0.0
    x = np.asarray([row["evaluator_calls"] for row in trace], dtype=np.float64)
    y = np.asarray([row["hypervolume"] for row in trace], dtype=np.float64)
    return float(np.trapezoid(y, x))


def _first_reaching(trace: Sequence[dict[str, Any]], threshold: float) -> int | None:
    if threshold <= 0.0:
        return None
    return next((int(row["evaluator_calls"]) for row in trace if row["hypervolume"] >= threshold), None)


def _first_generation_reaching(trace: Sequence[dict[str, Any]], threshold: float) -> int | None:
    if threshold <= 0.0:
        return None
    return next((int(row["generation"]) for row in trace if row["hypervolume"] >= threshold), None)


def _coverage(source: Sequence[Sequence[float]], target: Sequence[Sequence[float]]) -> float | None:
    """Quota del fronte target dominata debolmente dal fronte source."""
    if not target:
        return None
    if not source:
        return 0.0
    left = np.asarray(source, dtype=np.float64)
    right = np.asarray(target, dtype=np.float64)
    dominated = np.any(np.all(left[:, None, :] <= right[None, :, :] + 1.0e-12, axis=2), axis=0)
    return float(np.mean(dominated))


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        return
    fields = sorted({field for row in rows for field in row if not field.startswith("_")})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _aggregate(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    numeric = {
        "delta_initial_hypervolume", "delta_final_hypervolume", "delta_auc_hypervolume",
        "delta_initial_feasible_rate", "delta_final_feasible_rate", "delta_final_violation",
        "delta_first_feasible_evaluator_calls", "baseline_e95_evaluator_calls",
        "map_sac_e95_evaluator_calls", "delta_e95_evaluator_calls", "delta_wall_seconds",
        "map_sac_cold_start_seconds", "map_sac_inference_seconds", "delta_steady_seconds",
        "steady_seconds_ratio", "mean_delta_checkpoint_hypervolume",
        "same_generation_hv_win_rate", "baseline_e100_evaluator_calls",
        "baseline_g95", "baseline_g100", "map_sac_first_feasible_reached",
        "map_sac_first_feasible_censored_evaluator_calls",
    }
    dynamic_prefixes = (
        "delta_", "map_sac_e", "map_sac_g", "map_to_baseline_final_",
        "map_covers_", "baseline_covers_", "same_generation_hv_win_gen_",
    )
    numeric.update(
        field for row in rows for field in row
        if field.startswith(dynamic_prefixes)
    )
    summary: dict[str, Any] = {"pairs": len(rows)}
    for field in sorted(numeric):
        values = [
            float(row[field]) for row in rows
            if row.get(field) is not None and math.isfinite(float(row[field]))
        ]
        if values:
            summary[field] = {
                "mean": statistics.mean(values),
                "median": statistics.median(values),
                "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
            }
    final = [float(row["delta_final_hypervolume"]) for row in rows]
    summary["map_sac_better_final_hv_rate"] = sum(value > 0.0 for value in final) / len(final) if final else 0.0
    for level in (95, 100):
        reached = [float(row[f"map_sac_e{level}_reached"]) for row in rows if row.get(f"map_sac_e{level}_reached") is not None]
        summary[f"map_sac_e{level}_reach_rate"] = statistics.mean(reached) if reached else 0.0
    return summary


def _run_pair_job(job: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from ga.run_nsga2 import run_experiment

    scenario_index = job["scenario_index"]
    source, scenario, evolution_seed = job["source"], job["scenario"], job["evolution_seed"]
    run_key = f"{scenario_index}:{evolution_seed}"
    baseline_dir = Path(job.get("baseline_output") or job["output"]) / "runs" / run_key / "baseline"
    seeded_dir = Path(job["output"]) / "runs" / run_key / "map_sac"
    common = {
        "experiment": scenario_index,
        "scenario": scenario,
        "pop_size": job["population"],
        "generations": job["generations"],
        "seed": job["initialization_seed"],
        "snapshot_generations": job["snapshots"],
        "initialization_seed": job["initialization_seed"],
        "evolution_seed": evolution_seed,
        "compact_logs": True,
    }
    filename = f"generation_metrics_exp{scenario_index}_pop{job['population']}.csv"
    baseline_model = job.get("baseline_model")
    baseline_seeder = (
        {
            "mode": "map-sac",
            "map_model_path": baseline_model,
            "map_fraction": job["sac_fraction"],
            "map_oversample_factor": 1.0,
        }
        if baseline_model else {"mode": "random"}
    )
    if not (baseline_dir / filename).exists():
        run_experiment(output_dir=str(baseline_dir), seeder_options=baseline_seeder, **common)
    run_experiment(
        output_dir=str(seeded_dir),
        seeder_options={
            "mode": "map-sac",
            "map_model_path": job["checkpoint"],
            "map_fraction": job["sac_fraction"],
            "map_oversample_factor": job["oversample"],
        },
        **common,
    )
    baseline = _read_trace(baseline_dir / filename, "baseline", run_key)
    seeded = _read_trace(seeded_dir / filename, "map_sac", run_key)
    base_initial, seeded_initial = baseline[0], seeded[0]
    base_final, seeded_final = baseline[-1], seeded[-1]
    baseline_first = base_final["first_feasible_evaluation"]
    map_first = seeded_final["first_feasible_evaluation"]
    evaluation_censor = max(base_final["evaluator_calls"], seeded_final["evaluator_calls"]) + 1
    generation_censor = max(base_final["generation"], seeded_final["generation"]) + 1
    cold_start = max(
        0.0,
        seeded_final["initialization_seconds"] - base_final["initialization_seconds"]
        - seeded_final["seeder_inference_seconds"],
    )
    map_steady_seconds = seeded_final["elapsed_seconds"] - cold_start
    pair = {
        "run_key": run_key,
        "source": source,
        "scenario_key": scenario_key(scenario),
        "evolution_seed": evolution_seed,
        "baseline_initial_evaluations": base_final["initial_evaluator_calls"],
        "map_sac_initial_evaluations": seeded_final["initial_evaluator_calls"],
        "baseline_initial_hypervolume": base_initial["hypervolume"],
        "map_sac_initial_hypervolume": seeded_initial["hypervolume"],
        "delta_initial_hypervolume": seeded_initial["hypervolume"] - base_initial["hypervolume"],
        "baseline_final_hypervolume": base_final["hypervolume"],
        "map_sac_final_hypervolume": seeded_final["hypervolume"],
        "delta_final_hypervolume": seeded_final["hypervolume"] - base_final["hypervolume"],
        "baseline_auc_hypervolume": _auc(baseline),
        "map_sac_auc_hypervolume": _auc(seeded),
        "delta_auc_hypervolume": _auc(seeded) - _auc(baseline),
        "baseline_initial_feasible_rate": base_initial["feasible_rate"],
        "map_sac_initial_feasible_rate": seeded_initial["feasible_rate"],
        "delta_initial_feasible_rate": seeded_initial["feasible_rate"] - base_initial["feasible_rate"],
        "baseline_final_feasible_rate": base_final["feasible_rate"],
        "map_sac_final_feasible_rate": seeded_final["feasible_rate"],
        "delta_final_feasible_rate": seeded_final["feasible_rate"] - base_final["feasible_rate"],
        "baseline_final_violation": base_final["median_constraint_violation"],
        "map_sac_final_violation": seeded_final["median_constraint_violation"],
        "delta_final_violation": seeded_final["median_constraint_violation"] - base_final["median_constraint_violation"],
        "baseline_first_feasible_evaluation": baseline_first,
        "map_sac_first_feasible_evaluation": map_first,
        "map_sac_first_feasible_reached": float(map_first is not None),
        "delta_first_feasible_evaluator_calls": (
            None if baseline_first is None or map_first is None else baseline_first - map_first
        ),
        "map_sac_first_feasible_censored_evaluator_calls": (
            None if baseline_first is None else map_first if map_first is not None else evaluation_censor
        ),
        "delta_first_feasible_censored_evaluator_calls": (
            None if baseline_first is None else baseline_first - (map_first if map_first is not None else evaluation_censor)
        ),
        "baseline_wall_seconds": base_final["elapsed_seconds"],
        "map_sac_wall_seconds": seeded_final["elapsed_seconds"],
        "delta_wall_seconds": seeded_final["elapsed_seconds"] - base_final["elapsed_seconds"],
        "map_sac_cold_start_seconds": cold_start,
        "map_sac_inference_seconds": seeded_final["seeder_inference_seconds"],
        "baseline_steady_seconds": base_final["elapsed_seconds"],
        "map_sac_steady_seconds": map_steady_seconds,
        "delta_steady_seconds": map_steady_seconds - base_final["elapsed_seconds"],
        "steady_seconds_ratio": (
            None if base_final["elapsed_seconds"] <= 0.0
            else map_steady_seconds / base_final["elapsed_seconds"]
        ),
    }
    for level, fraction in ((95, 0.95), (100, 1.0)):
        threshold = fraction * base_final["hypervolume"]
        baseline_e = _first_reaching(baseline, threshold)
        map_e = _first_reaching(seeded, threshold)
        baseline_g = _first_generation_reaching(baseline, threshold)
        map_g = _first_generation_reaching(seeded, threshold)
        reference_available = threshold > 0.0 and baseline_e is not None and baseline_g is not None
        pair.update({
            f"baseline_e{level}_evaluator_calls": baseline_e,
            f"map_sac_e{level}_evaluator_calls": map_e,
            f"delta_e{level}_evaluator_calls": (
                None if baseline_e is None or map_e is None else baseline_e - map_e
            ),
            f"map_sac_e{level}_reached": None if not reference_available else float(map_e is not None),
            f"map_sac_e{level}_censored_evaluator_calls": (
                None if not reference_available else map_e if map_e is not None else evaluation_censor
            ),
            f"delta_e{level}_censored_evaluator_calls": (
                None if not reference_available else baseline_e - (map_e if map_e is not None else evaluation_censor)
            ),
            f"baseline_g{level}": baseline_g,
            f"map_sac_g{level}": map_g,
            f"map_sac_g{level}_censored": (
                None if not reference_available else map_g if map_g is not None else generation_censor
            ),
            f"delta_g{level}_censored": (
                None if not reference_available else baseline_g - (map_g if map_g is not None else generation_censor)
            ),
        })

    baseline_by_generation = {row["generation"]: row for row in baseline}
    seeded_by_generation = {row["generation"]: row for row in seeded}
    comparison_generations = sorted(
        {0, int(job["generations"]), *(int(value) for value in job["snapshots"])}
        & baseline_by_generation.keys() & seeded_by_generation.keys()
    )
    checkpoint_deltas: list[float] = []
    for generation in comparison_generations:
        base_row = baseline_by_generation[generation]
        map_row = seeded_by_generation[generation]
        base_objectives = base_row["_objectives"]
        map_objectives = map_row["_objectives"]
        delta_hv = map_row["hypervolume"] - base_row["hypervolume"]
        checkpoint_deltas.append(delta_hv)
        suffix = f"gen_{generation}"
        pair.update({
            f"baseline_hypervolume_{suffix}": base_row["hypervolume"],
            f"map_sac_hypervolume_{suffix}": map_row["hypervolume"],
            f"delta_hypervolume_{suffix}": delta_hv,
            f"same_generation_hv_win_{suffix}": float(delta_hv > 0.0),
            f"delta_feasible_rate_{suffix}": map_row["feasible_rate"] - base_row["feasible_rate"],
            f"delta_archive_size_{suffix}": map_row["archive_size"] - base_row["archive_size"],
            f"delta_exact_pareto_size_{suffix}": map_row["exact_pareto_size"] - base_row["exact_pareto_size"],
            f"delta_median_constraint_violation_{suffix}": (
                map_row["median_constraint_violation"] - base_row["median_constraint_violation"]
            ),
            f"map_covers_baseline_same_{suffix}": _coverage(map_objectives, base_objectives),
            f"baseline_covers_map_same_{suffix}": _coverage(base_objectives, map_objectives),
            f"map_covers_baseline_final_{suffix}": _coverage(map_objectives, base_final["_objectives"]),
            f"map_to_baseline_final_hv_ratio_{suffix}": (
                None if base_final["hypervolume"] <= 0.0
                else map_row["hypervolume"] / base_final["hypervolume"]
            ),
        })
        for objective in range(3):
            base_values = [float(values[objective]) for values in base_objectives]
            map_values = [float(values[objective]) for values in map_objectives]
            for statistic, reducer in (("best", min), ("median", statistics.median)):
                baseline_value = reducer(base_values) if base_values else None
                map_value = reducer(map_values) if map_values else None
                pair[f"baseline_{statistic}_f{objective + 1}_{suffix}"] = baseline_value
                pair[f"map_sac_{statistic}_f{objective + 1}_{suffix}"] = map_value
                pair[f"delta_{statistic}_f{objective + 1}_{suffix}"] = (
                    None if baseline_value is None or map_value is None else baseline_value - map_value
                )
    pair["mean_delta_checkpoint_hypervolume"] = statistics.mean(checkpoint_deltas)
    pair["same_generation_hv_win_rate"] = statistics.mean(delta > 0.0 for delta in checkpoint_deltas)
    return baseline + seeded, pair


def _run_pairs(
    args: Any,
    scenarios: Sequence[tuple[str, dict[str, Any]]],
    output: Path,
    *,
    baseline_output: Path | None = None,
) -> dict[str, Any]:
    if args.workers <= 0 or args.population <= 0 or args.generations < 0:
        raise ValueError("parametri esperimento non validi")
    if not 0.0 <= args.sac_fraction <= 1.0 or args.oversample < 1.0:
        raise ValueError("parametri seeder non validi")
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = _model_path(Path(args.run_dir), args.checkpoint)
    jobs = [
        {
            "scenario_index": index,
            "source": source,
            "scenario": scenario,
            "evolution_seed": evolution_seed,
            "output": str(output),
            "baseline_output": None if baseline_output is None else str(baseline_output),
            "checkpoint": str(checkpoint),
            "baseline_model": None if not args.baseline_model else str(Path(args.baseline_model).resolve()),
            "population": args.population,
            "generations": args.generations,
            "snapshots": args.snapshots,
            "initialization_seed": args.initialization_seed,
            "sac_fraction": args.sac_fraction,
            "oversample": args.oversample,
        }
        for index, (source, scenario) in enumerate(scenarios)
        for evolution_seed in args.evolution_seeds
    ]
    if args.workers == 1:
        results = [_run_pair_job(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            results = list(executor.map(_run_pair_job, jobs, chunksize=1))
    traces, pairs = [], []
    for trace, pair in results:
        traces.extend(trace)
        pairs.append(pair)
    _write_csv(output / "paired_traces.csv", traces)
    _write_csv(output / "paired_rows.csv", pairs)
    summary = _aggregate(pairs)
    (output / "paired_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _validation_inputs(args: Any) -> tuple[dict[str, Any], list[tuple[str, dict[str, Any]]], list[dict[str, Any]]]:
    metadata = _metadata(Path(args.run_dir))
    scenarios, duplicates = _load_inputs(
        (args.input,),
        front_generation=int(metadata.get("front_generation", 250)),
        front_source=str(metadata.get("front_source", "pruned")),
    )
    wanted = set(metadata["validation_scenarios"])
    selected = [(source, scenario) for source, scenario in scenarios if scenario_key(scenario) in wanted]
    if {scenario_key(scenario) for _, scenario in selected} != wanted:
        raise ValueError("input non contiene esattamente gli scenari validation del checkpoint")
    return metadata, selected[:args.max_scenarios] if args.max_scenarios else selected, duplicates


def _checkpoint_names(run_dir: Path) -> list[str]:
    initial = run_dir / "checkpoint_0_model.zip"
    if not initial.exists():
        raise FileNotFoundError(initial)
    numbered: list[tuple[int, str]] = []
    for path in run_dir.glob("checkpoint_*_model.zip"):
        raw = path.name.removeprefix("checkpoint_").removesuffix("_model.zip")
        if raw.isdigit() and int(raw) > 0:
            numbered.append((int(raw), f"checkpoint_{raw}"))
    result = ["checkpoint_0", *(name for _, name in sorted(numbered))]
    if (run_dir / "last_model.zip").exists():
        result.append("last")
    return result


def _summary_value(summary: dict[str, Any], field: str, statistic: str = "mean") -> float:
    value = summary.get(field, {}).get(statistic)
    return -math.inf if value is None else float(value)


def _acceptable(summary: dict[str, Any], *, require_better_initial_population: bool = False) -> bool:
    quality = (
        _summary_value(summary, "delta_final_hypervolume") > 0.0
        and _summary_value(summary, "delta_final_hypervolume", "median") >= 0.0
        and float(summary.get("map_sac_better_final_hv_rate", 0.0)) >= 0.5
        and _summary_value(summary, "mean_delta_checkpoint_hypervolume") > 0.0
        and _summary_value(summary, "delta_auc_hypervolume") > 0.0
        and _summary_value(summary, "delta_e95_censored_evaluator_calls", "median") > 0.0
    )
    if not require_better_initial_population:
        return quality
    return (
        quality
        and _summary_value(summary, "delta_initial_feasible_rate") > 0.0
        and _summary_value(summary, "delta_initial_hypervolume") >= 0.0
    )


def _score(summary: dict[str, Any]) -> tuple[float, ...]:
    return (
        float(summary.get("map_sac_e100_reach_rate", 0.0)),
        _summary_value(summary, "delta_e100_censored_evaluator_calls", "median"),
        _summary_value(summary, "delta_e95_censored_evaluator_calls", "median"),
        _summary_value(summary, "delta_auc_hypervolume"),
        _summary_value(summary, "mean_delta_checkpoint_hypervolume"),
        _summary_value(summary, "delta_final_hypervolume"),
    )


def command_paired_validate(args: Any) -> int:
    _, selected, duplicates = _validation_inputs(args)
    print(f"[VALIDATION] avvio: {len(selected)} scenari, checkpoint={args.checkpoint}", flush=True)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "manifest.json").write_text(json.dumps({
        "kind": "paired_validation",
        "scenario_count": len(selected),
        "duplicates": duplicates,
        "external_test_used": False,
    }, indent=2), encoding="utf-8")
    print(json.dumps(_run_pairs(args, selected, output), indent=2))
    return 0


def command_select_warm_start(args: Any) -> int:
    """Sceglie solo checkpoint che migliorano robustamente il GA a Gen250."""
    if not math.isclose(args.oversample, 1.0):
        raise ValueError("select-warm-start richiede --oversample 1: budget iniziale identico")
    metadata, selected, duplicates = _validation_inputs(args)
    if not selected:
        raise ValueError("nessuno scenario validation")
    output = Path(args.output)
    checkpoints = _checkpoint_names(Path(args.run_dir))
    c0_comparison = bool(args.baseline_model)
    shared_baseline = output / ("baseline_c0" if c0_comparison else "baseline")
    reports: dict[str, dict[str, Any]] = {}
    for index, checkpoint in enumerate(checkpoints, 1):
        print(f"[VALIDATION] checkpoint {index}/{len(checkpoints)}: {checkpoint}", flush=True)
        candidate = argparse.Namespace(**{**vars(args), "checkpoint": checkpoint, "output": str(output / checkpoint)})
        reports[checkpoint] = _run_pairs(candidate, selected, output / checkpoint, baseline_output=shared_baseline)
        print(
            f"[VALIDATION] {checkpoint}: "
            f"delta_HV_mean={_summary_value(reports[checkpoint], 'delta_final_hypervolume'):.6f}, "
            f"E100_rate={reports[checkpoint].get('map_sac_e100_reach_rate', 0.0):.3f}, "
            f"delta_E95_median={_summary_value(reports[checkpoint], 'delta_e95_censored_evaluator_calls', 'median'):.1f}",
            flush=True,
        )
    accepted = [
        checkpoint for checkpoint, report in reports.items()
        if _acceptable(report, require_better_initial_population=c0_comparison)
    ]
    selected_checkpoint = max(accepted, key=lambda name: _score(reports[name])) if accepted else (
        "checkpoint_0" if c0_comparison else None
    )
    report = {
        "kind": "warm_start_checkpoint_selection",
        "scenario_count": len(selected),
        "duplicates": duplicates,
        "external_test_used": False,
        "criterion": [
            "mean_delta_final_hypervolume > 0",
            "median_delta_final_hypervolume >= 0",
            "better_final_hypervolume_rate >= 0.5",
            "mean same-generation checkpoint hypervolume and AUC > 0",
            "median censored E95 acceleration > 0",
            *(
                ["against C0: initial feasible rate > 0 and initial hypervolume >= 0"]
                if c0_comparison else []
            ),
            "then E100 reach rate and censored acceleration, E95, AUC, same-generation and final HV",
        ],
        "metric_contract": {
            "same_generation": (
                "checkpoint Gen-g versus C0 Gen-g at 0/50/100/150/200/250"
                if c0_comparison else "checkpoint Gen-g versus random Gen-g at 0/50/100/150/200/250"
            ),
            "cross_generation": (
                "checkpoint Gen-g and first E95/E100 versus C0 Gen250"
                if c0_comparison else "checkpoint Gen-g and first E95/E100 versus random Gen250"
            ),
            "positive_delta_hypervolume_or_fitness": "checkpoint is better",
            "negative_delta_constraint_violation": "checkpoint is better",
            "unreached_e95_e100": "charged as final evaluator/generation budget plus one",
        },
        "candidate_checkpoints": checkpoints,
        "accepted_checkpoints": accepted,
        "selected_checkpoint": selected_checkpoint,
        "selection_status": "improved_over_c0" if accepted else "fallback_checkpoint_0" if c0_comparison else "rejected",
        "baseline_model": args.baseline_model,
        "reports": reports,
        "shared_baseline": str(shared_baseline),
        "applied": bool(args.apply and selected_checkpoint),
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "selection.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if selected_checkpoint is None:
        raise RuntimeError("nessun checkpoint migliora robustamente il GA sul validation hold-out")
    if args.apply:
        run_dir = Path(args.run_dir)
        selected_path = _model_path(run_dir, selected_checkpoint)
        best_path = run_dir / "best_model.zip"
        shutil.copy2(selected_path, best_path)
        metadata["warm_start_selection"] = {
            "checkpoint": selected_checkpoint,
            "report": str(output / "selection.json"),
            "criterion": report["criterion"],
        }
        (run_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def command_audit_overlap(args: Any) -> int:
    scenarios, duplicates = _load_inputs(args.input)
    print(json.dumps({
        "inputs": args.input,
        "unique_scenarios": len(scenarios),
        "duplicate_count": len(duplicates),
        "duplicates": duplicates if args.show_duplicates else duplicates[:10],
    }, indent=2))
    return 0


def command_test(args: Any) -> int:
    if not args.confirm_final_test:
        raise ValueError("aggiungere --confirm-final-test per usare dataset esterni")
    metadata = _metadata(Path(args.run_dir))
    scenarios, duplicates = _load_inputs(args.input)
    seen = set(metadata["train_scenarios"]) | set(metadata["validation_scenarios"])
    overlap = [scenario_key(scenario) for _, scenario in scenarios if scenario_key(scenario) in seen]
    if overlap:
        raise ValueError(f"overlap tra test e dati C0: {len(overlap)} scenari")
    selected = scenarios[:args.max_scenarios] if args.max_scenarios else scenarios
    print(f"[TEST] avvio: {len(selected)} scenari, checkpoint={args.checkpoint}", flush=True)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "test_manifest.json").write_text(json.dumps({
        "kind": "external_test",
        "inputs": args.input,
        "unique_scenarios": len(selected),
        "duplicates": duplicates,
        "training_overlap": overlap,
        "checkpoint": args.checkpoint,
    }, indent=2), encoding="utf-8")
    print(json.dumps(_run_pairs(args, selected, output), indent=2))
    return 0


def _common(parser: Any, *, checkpoint: bool = True) -> None:
    parser.add_argument("--run-dir", required=True)
    if checkpoint:
        parser.add_argument("--checkpoint", default="best")
    parser.add_argument("--output", required=True)
    parser.add_argument("--baseline-model", default=None,
                        help="checkpoint C0 per il confronto diretto; omesso = baseline casuale")
    parser.add_argument("--population", type=int, default=100)
    parser.add_argument("--generations", type=int, default=250)
    parser.add_argument("--snapshots", type=int, nargs="+", default=(50, 100, 150, 200, 250))
    parser.add_argument("--initialization-seed", type=int, default=42)
    parser.add_argument("--evolution-seeds", type=int, nargs="+", default=(4101, 4102, 4103))
    parser.add_argument("--sac-fraction", type=float, default=0.6)
    parser.add_argument("--oversample", type=float, default=1.0)
    parser.add_argument("--max-scenarios", type=int, default=None)
    parser.add_argument("--workers", type=int, default=1)


def add_parsers(commands: Any) -> None:
    paired = commands.add_parser("paired-validate", help="confronto GA su hold-out interno")
    paired.add_argument("--input", required=True)
    _common(paired)
    paired.set_defaults(function=command_paired_validate)

    select = commands.add_parser("select-warm-start", help="sceglie il checkpoint tramite GA sul hold-out")
    select.add_argument("--input", required=True)
    _common(select, checkpoint=False)
    select.add_argument("--apply", action="store_true")
    select.set_defaults(function=command_select_warm_start)

    audit = commands.add_parser("audit-overlap", help="controlla overlap di scenari canonici")
    audit.add_argument("--input", action="append", required=True)
    audit.add_argument("--show-duplicates", action="store_true")
    audit.set_defaults(function=command_audit_overlap)

    test = commands.add_parser("test", help="test esterno appaiato sul dataset pruned/test")
    test.add_argument("--input", action="append", required=True)
    test.add_argument("--confirm-final-test", action="store_true")
    _common(test)
    test.set_defaults(function=command_test)
