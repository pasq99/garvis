from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import statistics
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ga.run_nsga2 import load_scenarios, run_experiment
from .pipeline import load_model


METHODS = ("random", "classic_bc", "safety_aware_bc")
SUMMARY_METRICS = (
    "feasible_rate", "mean_constraint_violation", "median_constraint_violation",
    "severe_violation_rate", "feasible_hypervolume", "genotype_diversity",
    "action_diversity",
)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _positive_signature(run_dir: Path) -> str:
    rows = []
    with (run_dir / "safety_dataset.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["example_type"] == "positive":
                rows.append({key: row[key] for key in (
                    "scenario_key", "genome", "encoded_action", "preference",
                )})
    encoded = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def validate_fairness(classic_path: Path, safety_path: Path) -> dict[str, Any]:
    classic_meta = _read_json(classic_path.parent / "metadata.json")
    safety_meta = _read_json(safety_path.parent / "metadata.json")
    classic_cfg = classic_meta["safety_training"]
    safety_cfg = safety_meta["safety_training"]
    if classic_meta.get("clone_version") != "classic_bc":
        raise ValueError("il controllo deve essere un Classic BC nuovo e compatibile")
    if safety_meta.get("clone_version") != "safety_aware":
        raise ValueError("il modello sperimentale deve essere Safety-aware BC")
    if classic_cfg["lambda_safety"] != 0.0 or classic_cfg["positive_weight"] != 0.0:
        raise ValueError("Classic BC deve avere lambda_safety=0 e positive_weight=0")
    if safety_cfg["lambda_safety"] <= 0.0 or safety_cfg["positive_weight"] <= 0.0:
        raise ValueError("Safety-aware BC deve avere entrambe le componenti safety attive")

    fields = ("seed", "n_segments")
    nested = ("actor_steps", "learning_rate", "batch_size", "optimizer", "preference_conditioning")
    if any(classic_meta.get(key) != safety_meta.get(key) for key in fields):
        raise ValueError("seed o n_segments diversi tra i clone")
    if any(classic_meta["training"].get(key) != safety_meta["training"].get(key) for key in nested):
        raise ValueError("configurazione actor diversa tra i clone")
    for split in ("train_scenarios", "validation_scenarios"):
        if classic_meta["dataset"].get(split) != safety_meta["dataset"].get(split):
            raise ValueError(f"split {split} diverso tra i clone")
    classic_positive = _positive_signature(classic_path.parent)
    safety_positive = _positive_signature(safety_path.parent)
    if classic_positive != safety_positive:
        raise ValueError("demo positive diverse tra i clone")

    classic_model = load_model(classic_path)
    safety_model = load_model(safety_path)
    if (classic_model.observation_space.shape != safety_model.observation_space.shape
            or classic_model.action_space.shape != safety_model.action_space.shape):
        raise ValueError("architettura actor incompatibile tra i clone")
    classic_architecture = [(name, list(parameter.shape)) for name, parameter in classic_model.actor.named_parameters()]
    safety_architecture = [(name, list(parameter.shape)) for name, parameter in safety_model.actor.named_parameters()]
    if classic_architecture != safety_architecture:
        raise ValueError("reti actor diverse tra i clone")
    if type(classic_model.actor.optimizer) is not type(safety_model.actor.optimizer):
        raise ValueError("optimizer actor diverso tra i clone")
    return {
        "same_split": True, "same_positive_demos": True, "same_training_setup": True,
        "observation_shape": list(classic_model.observation_space.shape),
        "action_shape": list(classic_model.action_space.shape),
        "actor_architecture": classic_architecture,
        "optimizer": type(classic_model.actor.optimizer).__name__,
        "positive_dataset_hash": classic_positive,
    }


def _row(method: str, scenario_id: int, metrics: dict[str, Any]) -> dict[str, Any]:
    overall = metrics["overall"]
    margins = metrics["margins"]
    diversity = metrics["diversity"]
    quality = metrics["quality"]
    distribution = metrics["violation_distribution"]
    initialization = metrics["initialization"]
    return {
        "method": method, "scenario_id": scenario_id,
        "population_size": metrics["population_size"],
        "feasible_count": overall["feasible_count"], "feasible_rate": overall["feasible_rate"],
        "target_violation_count": overall["target_violation_count"],
        "separation_violation_count": overall["separation_violation_count"],
        "mean_constraint_violation": overall["mean_constraint_violation"],
        "median_constraint_violation": overall["median_constraint_violation"],
        "p90_constraint_violation": overall["p90_constraint_violation"],
        "max_constraint_violation": overall["max_constraint_violation"],
        "mild_violation_rate": distribution["mild"]["rate"],
        "medium_violation_rate": distribution["medium"]["rate"],
        "severe_violation_rate": distribution["severe"]["rate"],
        "mean_constraint_distance": overall["mean_constraint_distance"],
        "median_constraint_distance": overall["median_constraint_distance"],
        "mean_target_margin_nm": margins["mean_target_margin_nm"],
        "median_target_margin_nm": margins["median_target_margin_nm"],
        "mean_separation_margin_nm": margins["mean_separation_margin_nm"],
        "median_separation_margin_nm": margins["median_separation_margin_nm"],
        "feasible_nondominated_count": quality["nondominated_feasible_count"],
        "feasible_hypervolume": quality["feasible_hypervolume"],
        "genotype_diversity": diversity["genotype_diversity"],
        "action_diversity": diversity["action_diversity"],
        "fitness_space_spread": diversity["fitness_spread"],
        **{key: initialization[key] for key in (
            "generated_candidates", "evaluated_candidates", "initialization_evaluations",
            "initialization_seconds", "inference_seconds", "pool_feasible_count",
            "pool_feasible_rate", "zero_feasible_pool", "selected_feasible_count",
            "selected_feasible_rate",
        )},
    }


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def bootstrap_ci(values: Sequence[float], samples: int, seed: int) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    if not len(array) or samples <= 0:
        raise ValueError("bootstrap richiede valori e samples positivi")
    if len(array) == 1:
        return float(array[0]), float(array[0])
    rng = np.random.default_rng(seed)
    means = array[rng.integers(0, len(array), size=(samples, len(array)))].mean(axis=1)
    return tuple(map(float, np.quantile(means, (0.025, 0.975))))


def _statistics(rows: Sequence[dict[str, Any]], samples: int, seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    summary = []
    for method_index, method in enumerate(METHODS):
        selected = [row for row in rows if row["method"] == method]
        for metric_index, metric in enumerate(SUMMARY_METRICS):
            values = [float(row[metric]) for row in selected]
            low, high = bootstrap_ci(values, samples, seed + 100 * method_index + metric_index)
            summary.append({
                "method": method, "metric": metric, "mean": statistics.fmean(values),
                "median": statistics.median(values),
                "std": statistics.stdev(values) if len(values) > 1 else 0.0,
                "ci95_low": low, "ci95_high": high, "scenario_count": len(values),
            })

    paired = []
    comparisons = (("classic_bc", "random"), ("safety_aware_bc", "random"),
                   ("safety_aware_bc", "classic_bc"))
    by_key = {(row["method"], row["scenario_id"]): row for row in rows}
    scenario_ids = sorted({int(row["scenario_id"]) for row in rows})
    for comparison_index, (left, right) in enumerate(comparisons):
        for metric_index, metric in enumerate(SUMMARY_METRICS):
            deltas = [
                float(by_key[(left, scenario_id)][metric]) - float(by_key[(right, scenario_id)][metric])
                for scenario_id in scenario_ids
            ]
            low, high = bootstrap_ci(
                deltas, samples, seed + 1000 + 100 * comparison_index + metric_index,
            )
            paired.append({
                "comparison": f"{left}_vs_{right}", "left_method": left,
                "right_method": right, "metric": metric,
                "mean_delta": statistics.fmean(deltas), "median_delta": statistics.median(deltas),
                "ci95_low": low, "ci95_high": high, "scenario_count": len(deltas),
            })
    return summary, paired


def _plots(output: Path, rows: Sequence[dict[str, Any]]) -> None:
    import matplotlib.pyplot as plt

    def save(figure: Any, name: str) -> None:
        figure.tight_layout()
        figure.savefig(output / "plots" / f"{name}.png", dpi=160)
        figure.savefig(output / "plots" / f"{name}.pdf")
        plt.close(figure)

    def bar(metric: str, name: str) -> None:
        figure, axis = plt.subplots(figsize=(7, 4))
        axis.bar(METHODS, [statistics.fmean(float(row[metric]) for row in rows if row["method"] == method) for method in METHODS])
        axis.set_ylabel(metric)
        save(figure, name)

    bar("feasible_rate", "01_gen0_feasible_rate")
    figure, axis = plt.subplots(figsize=(7, 4))
    bottom = np.zeros(len(METHODS))
    for metric in ("feasible_rate", "mild_violation_rate", "medium_violation_rate", "severe_violation_rate"):
        values = np.asarray([statistics.fmean(float(row[metric]) for row in rows if row["method"] == method) for method in METHODS])
        axis.bar(METHODS, values, bottom=bottom, label=metric.removesuffix("_rate"))
        bottom += values
    axis.legend()
    save(figure, "02_constraint_violation_distribution")
    for metric, name in (
        ("severe_violation_rate", "03_severe_violation_rate"),
        ("feasible_hypervolume", "04_feasible_hypervolume"),
        ("genotype_diversity", "05_genotype_diversity"),
        ("action_diversity", "06_action_diversity"),
    ):
        bar(metric, name)
    for metric, name in (("feasible_rate", "07_feasible_rate_vs_initialization_evaluations"),
                         ("mean_constraint_violation", "08_violation_vs_initialization_evaluations")):
        figure, axis = plt.subplots(figsize=(7, 4))
        for method in METHODS:
            selected = [row for row in rows if row["method"] == method]
            axis.scatter([row["initialization_evaluations"] for row in selected],
                         [row[metric] for row in selected], label=method)
        axis.set_xlabel("initialization_evaluations")
        axis.set_ylabel(metric)
        axis.legend()
        save(figure, name)
    by_key = {(row["method"], row["scenario_id"]): row for row in rows}
    scenario_ids = sorted({int(row["scenario_id"]) for row in rows})
    for metric, name in (("feasible_rate", "09_per_scenario_feasible_rate_delta"),
                         ("mean_constraint_violation", "10_per_scenario_violation_delta")):
        figure, axis = plt.subplots(figsize=(8, 4))
        axis.axhline(0.0, color="black", linewidth=0.8)
        axis.bar(scenario_ids, [by_key[("safety_aware_bc", key)][metric] - by_key[("classic_bc", key)][metric] for key in scenario_ids])
        axis.set_xlabel("scenario_id")
        axis.set_ylabel(f"safety-aware minus classic: {metric}")
        save(figure, name)


def _mean(rows: Sequence[dict[str, Any]], method: str, metric: str) -> float:
    return statistics.fmean(float(row[metric]) for row in rows if row["method"] == method)


def _validation_margin(checkpoint: Path) -> float | None:
    path = checkpoint.parent / "losses.csv"
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    value = rows[-1].get("validation_safe_minus_unsafe_logprob_margin") if rows else None
    return None if value in (None, "") else float(value)


def _report(output: Path, rows: Sequence[dict[str, Any]], safety_path: Path) -> None:
    delta_feasible = _mean(rows, "safety_aware_bc", "feasible_rate") - _mean(rows, "classic_bc", "feasible_rate")
    delta_violation = _mean(rows, "safety_aware_bc", "mean_constraint_violation") - _mean(rows, "classic_bc", "mean_constraint_violation")
    delta_median_violation = _mean(rows, "safety_aware_bc", "median_constraint_violation") - _mean(rows, "classic_bc", "median_constraint_violation")
    delta_severe = _mean(rows, "safety_aware_bc", "severe_violation_rate") - _mean(rows, "classic_bc", "severe_violation_rate")
    classic_diversity = _mean(rows, "classic_bc", "genotype_diversity")
    classic_action_diversity = _mean(rows, "classic_bc", "action_diversity")
    classic_hv = _mean(rows, "classic_bc", "feasible_hypervolume")
    diversity_retained = _mean(rows, "safety_aware_bc", "genotype_diversity") >= 0.9 * classic_diversity
    action_diversity_retained = _mean(rows, "safety_aware_bc", "action_diversity") >= 0.9 * classic_action_diversity
    quality_retained = _mean(rows, "safety_aware_bc", "feasible_hypervolume") >= 0.9 * classic_hv
    improved_any = delta_feasible > 0.0 or delta_violation < 0.0 or delta_severe < 0.0
    safety_improved = (
        delta_feasible >= 0.0 and delta_violation <= 0.0 and delta_severe <= 0.0
        and improved_any
    )
    claim = "SUPPORTED" if safety_improved and diversity_retained and action_diversity_retained and quality_retained else (
        "PARTIALLY SUPPORTED" if improved_any
        and diversity_retained and action_diversity_retained and quality_retained else "NOT SUPPORTED"
    )
    zero_rows = [row for row in rows if row["method"] == "safety_aware_bc" and row["zero_feasible_pool"]]
    margin = _validation_margin(safety_path)
    lines = [
        "# Gen0 pilot summary", "", f"Final claim classification: **{claim}**", "",
        "This paired pilot is descriptive and does not establish effects beyond the tested scenarios.", "",
        f"1. Feasible-rate delta Safety-aware − Classic: {delta_feasible:.6g}.",
        f"2. Mean-violation delta: {delta_violation:.6g}; median delta: {delta_median_violation:.6g}; severe-rate delta: {delta_severe:.6g}.",
        f"3. Mild-rate delta: {_mean(rows, 'safety_aware_bc', 'mild_violation_rate') - _mean(rows, 'classic_bc', 'mild_violation_rate'):.6g}.",
        f"4. Diversity retained at >=90% of Classic (descriptive guard, not a feasibility threshold): genotype={diversity_retained}, action={action_diversity_retained}.",
        f"5. Feasible hypervolume retained relative to Classic: {quality_retained}.",
        f"6. Mean initialization evaluations: Random={_mean(rows, 'random', 'initialization_evaluations'):.3f}, Classic={_mean(rows, 'classic_bc', 'initialization_evaluations'):.3f}, Safety-aware={_mean(rows, 'safety_aware_bc', 'initialization_evaluations'):.3f}.",
        f"7. Classic-vs-Random deltas: feasible rate={_mean(rows, 'classic_bc', 'feasible_rate') - _mean(rows, 'random', 'feasible_rate'):.6g}, mean violation={_mean(rows, 'classic_bc', 'mean_constraint_violation') - _mean(rows, 'random', 'mean_constraint_violation'):.6g}, hypervolume={_mean(rows, 'classic_bc', 'feasible_hypervolume') - _mean(rows, 'random', 'feasible_hypervolume'):.6g}.",
        f"8. Safety-aware adds the deltas reported in points 1–3 over pure BC.",
        f"9. Safety-aware zero-feasible pools: {len(zero_rows)}/{sum(row['method'] == 'safety_aware_bc' for row in rows)}.",
        f"10. Zero-pool selected severity: mean violation={statistics.fmean(float(row['mean_constraint_violation']) for row in zero_rows) if zero_rows else 0.0:.6g}, median constraint distance={statistics.fmean(float(row['median_constraint_distance']) for row in zero_rows) if zero_rows else 0.0:.6g}, severe rate={statistics.fmean(float(row['severe_violation_rate']) for row in zero_rows) if zero_rows else 0.0:.6g}.",
        f"Validation logp_safe − logp_unsafe: {margin if margin is not None else 'unavailable'}; positive={margin is not None and margin > 0.0}.",
    ]
    (output / "reports" / "gen0_pilot_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_pilot(
    scenarios: dict[int, dict[str, Any]], classic_model: Path, safety_model: Path,
    output: Path, *, count: int, population: int, seed: int,
    oversampling_factor: float, bootstrap_samples: int,
) -> Path:
    if count <= 0 or population <= 0 or oversampling_factor < 1.0 or bootstrap_samples <= 0:
        raise ValueError("parametri pilot non validi")
    selected = list(sorted(scenarios.items()))[:count]
    if not selected:
        raise ValueError("nessuno scenario per il pilot")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    fairness = validate_fairness(classic_model, safety_model)
    source_hashes = {str(path): _sha256(path) for path in (classic_model, safety_model)}
    for directory in (output / "tables", output / "plots", output / "reports", output / "runs"):
        directory.mkdir(parents=True, exist_ok=True)

    rows = []
    for scenario_id, scenario in selected:
        for method, model in (("random", None), ("classic_bc", classic_model),
                              ("safety_aware_bc", safety_model)):
            run_dir = output / "runs" / str(scenario_id) / method
            options = {"mode": "random"} if model is None else {
                "mode": "map-sac", "map_model_path": str(model), "map_fraction": 1.0,
                "map_oversample_factor": oversampling_factor,
            }
            run_experiment(
                experiment=scenario_id, scenario=copy.deepcopy(scenario),
                output_dir=str(run_dir), pop_size=population, generations=0,
                initialization_seed=seed, evolution_seed=seed, snapshot_generations=(0,),
                seeder_options=options,
            )
            metrics = _read_json(run_dir / "gen0" / f"gen0_safety_metrics_exp{scenario_id}.json")
            rows.append(_row(method, scenario_id, metrics))

    if source_hashes != {str(path): _sha256(path) for path in (classic_model, safety_model)}:
        raise RuntimeError("un checkpoint sorgente e' stato modificato")
    summary, paired = _statistics(rows, bootstrap_samples, seed)
    _write_csv(output / "tables" / "gen0_per_scenario.csv", rows)
    _write_csv(output / "tables" / "gen0_summary.csv", summary)
    _write_csv(output / "tables" / "gen0_pairwise_comparison.csv", paired)
    _write_csv(output / "tables" / "evaluation_budget.csv", [{key: row[key] for key in (
        "method", "scenario_id", "generated_candidates", "evaluated_candidates",
        "initialization_evaluations", "initialization_seconds", "inference_seconds",
        "pool_feasible_count", "pool_feasible_rate", "zero_feasible_pool",
    )} for row in rows])
    (output / "config.json").write_text(json.dumps({
        "pilot_kind": "gen0_only", "generations": 0, "scenario_ids": [key for key, _ in selected],
        "population": population, "map_fraction": 1.0,
        "oversampling_factor": oversampling_factor, "seed": seed,
        "bootstrap_samples": bootstrap_samples, "methods": list(METHODS),
        "bootstrap_unit": "scenario", "bootstrap_statistic": "mean",
        "pool_selection": "ga.map_sac.pipeline.select_candidates for both clone methods",
        "classic_model": str(classic_model), "safety_model": str(safety_model),
        "source_hashes": source_hashes, "fairness": fairness,
    }, indent=2), encoding="utf-8")
    _plots(output, rows)
    _report(output, rows, safety_model)
    return output


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--classic-model", required=True)
    parser.add_argument("--safety-model", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--population", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--map-sac-oversampling-factor", type=float, default=3.0)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    args = parser.parse_args(argv)
    output = Path(args.output or f"results/map_sac_gen0_pilot_{datetime.now():%Y%m%d_%H%M%S}")
    run_pilot(
        load_scenarios(args.input), Path(args.classic_model).resolve(),
        Path(args.safety_model).resolve(), output, count=args.count,
        population=args.population, seed=args.seed,
        oversampling_factor=args.map_sac_oversampling_factor,
        bootstrap_samples=args.bootstrap_samples,
    )
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
