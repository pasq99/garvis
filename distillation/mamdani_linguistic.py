"""Distill PPO logits into the fixed linguistic Mamdani basis of rlfuzzy."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import skfuzzy as fuzz

from interpretability.data import (
    assert_disjoint_groups,
    front_features,
    load_fronts,
    load_policy,
    model_contract,
    score_fronts,
    sha256_file,
    split_train_validation,
)
from recommender.policy_contract import ROUTE_FEATURES


OUTPUT_NAMES = ("very_low", "low", "medium", "high", "optimal")
RULE_ANTECEDENTS = (
    ("direct", "precise", "aligned"),
    ("direct", "precise", "deviated"),
    ("direct", "precise", "poor"),
    ("direct", "acceptable", "aligned"),
    ("direct", "acceptable", "deviated"),
    ("direct", "acceptable", "poor"),
    ("direct", "limit", "*"),
    ("moderate", "precise", "aligned"),
    ("moderate", "precise", "deviated"),
    ("moderate", "precise", "poor"),
    ("moderate", "acceptable", "aligned"),
    ("moderate", "acceptable", "deviated"),
    ("moderate", "limit", "*"),
    ("moderate", "acceptable", "poor"),
    ("long", "precise", "aligned"),
    ("long", "acceptable|limit", "deviated|poor"),
)
RULE_NAMES = (
    "direct AND precise AND aligned",
    "direct AND precise AND deviated",
    "direct AND precise AND poor",
    "direct AND acceptable AND aligned",
    "direct AND acceptable AND deviated",
    "direct AND acceptable AND poor",
    "direct AND limit",
    "moderate AND precise AND aligned",
    "moderate AND precise AND deviated",
    "moderate AND precise AND poor",
    "moderate AND acceptable AND aligned",
    "moderate AND acceptable AND deviated",
    "moderate AND limit",
    "moderate AND acceptable AND poor",
    "long AND precise AND aligned",
    "long AND (acceptable OR limit OR deviated OR poor)",
)
WEIGHT_GRID = np.linspace(0.1, 1.0, 10)


def rule_firing(features: np.ndarray) -> np.ndarray:
    values = np.asarray(features, dtype=np.float64).reshape(-1, 3)
    path = 1.0 + 1.5 * values[:, 0]
    horizontal = 0.10 * values[:, 1]
    bearing = 180.0 * values[:, 2]
    p = {
        "direct": fuzz.trapmf(path, (1.0, 1.0, 1.03, 1.10)),
        "moderate": fuzz.trimf(path, (1.05, 1.15, 1.30)),
        "long": fuzz.trapmf(path, (1.20, 1.40, 2.50, 2.50)),
    }
    h = {
        "precise": fuzz.trapmf(horizontal, (0.0, 0.0, 0.005, 0.020)),
        "acceptable": fuzz.trimf(horizontal, (0.010, 0.040, 0.075)),
        "limit": fuzz.trapmf(horizontal, (0.055, 0.085, 0.10, 0.10)),
    }
    b = {
        "aligned": fuzz.trapmf(bearing, (0.0, 0.0, 1.0, 3.0)),
        "deviated": fuzz.trimf(bearing, (2.0, 10.0, 30.0)),
        "poor": fuzz.trapmf(bearing, (20.0, 45.0, 180.0, 180.0)),
    }
    return np.column_stack((
        np.minimum.reduce((p["direct"], h["precise"], b["aligned"])),
        np.minimum.reduce((p["direct"], h["precise"], b["deviated"])),
        np.minimum.reduce((p["direct"], h["precise"], b["poor"])),
        np.minimum.reduce((p["direct"], h["acceptable"], b["aligned"])),
        np.minimum.reduce((p["direct"], h["acceptable"], b["deviated"])),
        np.minimum.reduce((p["direct"], h["acceptable"], b["poor"])),
        np.minimum(p["direct"], h["limit"]),
        np.minimum.reduce((p["moderate"], h["precise"], b["aligned"])),
        np.minimum.reduce((p["moderate"], h["precise"], b["deviated"])),
        np.minimum.reduce((p["moderate"], h["precise"], b["poor"])),
        np.minimum.reduce((p["moderate"], h["acceptable"], b["aligned"])),
        np.minimum.reduce((p["moderate"], h["acceptable"], b["deviated"])),
        np.minimum(p["moderate"], h["limit"]),
        np.minimum.reduce((p["moderate"], h["acceptable"], b["poor"])),
        np.minimum.reduce((p["long"], h["precise"], b["aligned"])),
        np.minimum(
            p["long"],
            np.maximum.reduce((h["acceptable"], h["limit"], b["deviated"], b["poor"])),
        ),
    )).astype(np.float32)


def output_basis() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    universe = np.arange(0.0, 101.0)
    memberships = np.asarray((
        fuzz.trapmf(universe, (0.0, 0.0, 10.0, 25.0)),
        fuzz.trimf(universe, (15.0, 30.0, 45.0)),
        fuzz.trimf(universe, (35.0, 50.0, 65.0)),
        fuzz.trimf(universe, (55.0, 72.0, 85.0)),
        fuzz.trapmf(universe, (80.0, 90.0, 100.0, 100.0)),
    ), dtype=np.float32)
    centroids = np.asarray([
        np.sum(universe * membership) / np.sum(membership) for membership in memberships
    ])
    return universe, memberships, centroids


def basis_signature() -> str:
    document = {
        "features": list(ROUTE_FEATURES),
        "antecedents": RULE_ANTECEDENTS,
        "outputs": OUTPUT_NAMES,
    }
    return hashlib.sha256(json.dumps(document, sort_keys=True).encode()).hexdigest()


def _centroid(membership: np.ndarray, universe: np.ndarray) -> np.ndarray:
    left, right = membership[:, :-1], membership[:, 1:]
    height = left + right
    width = np.diff(universe)[None]
    area = 0.5 * width * height
    moment = universe[:-1][None] + (
        (2.0 / 3.0) * width * (right + 0.5 * left)
        / np.maximum(height, np.finfo(float).eps)
    )
    return (moment * area).sum(axis=1) / np.maximum(area.sum(axis=1), np.finfo(float).eps)


def mamdani_scores_from_firing(
    firing: np.ndarray, consequents: np.ndarray, weights: np.ndarray, batch_size: int = 4096,
) -> np.ndarray:
    universe, memberships, _ = output_basis()
    selected = memberships[np.asarray(consequents, dtype=np.int64)]
    result = []
    for start in range(0, len(firing), batch_size):
        strength = firing[start:start + batch_size] * weights[None]
        aggregate = np.minimum(strength[:, :, None], selected[None]).max(axis=1)
        result.append(_centroid(aggregate, universe))
    return np.concatenate(result)


def _flatten(
    fronts: Sequence[dict[str, Any]], scores: Sequence[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.concatenate([front_features(front) for front in fronts]).astype(np.float64),
        np.concatenate(scores).astype(np.float64),
        np.asarray([len(front["routes"]) for front in fronts], dtype=np.int32),
    )


def fidelity(
    sizes: np.ndarray, teacher: np.ndarray, predicted: np.ndarray, low: float, high: float,
) -> dict[str, Any]:
    top1 = top2 = matching_pairs = pairs = 0
    regrets, error_regrets = [], []
    offset = 0
    for size in sizes:
        reference = teacher[offset:offset + size]
        scores = predicted[offset:offset + size]
        expected = int(np.argmax(reference))
        selected = int(np.argmax(scores))
        teacher_order = np.argsort(-reference, kind="stable")
        rank = int(np.flatnonzero(teacher_order == selected)[0]) + 1
        top1 += selected == expected
        top2 += rank <= min(2, int(size))
        regret = float(reference[expected] - reference[selected])
        regrets.append(regret)
        if selected != expected:
            error_regrets.append(regret)
        difference = reference[:, None] - reference[None]
        predicted_difference = scores[:, None] - scores[None]
        valid = np.triu(np.ones((size, size), dtype=bool), 1) & ~np.isclose(difference, 0.0)
        pairs += int(valid.sum())
        matching_pairs += int((np.sign(difference[valid]) == np.sign(predicted_difference[valid])).sum())
        offset += size
    mapped = low + predicted / 100.0 * (high - low)
    return {
        "fronts": int(len(sizes)),
        "routes": int(sizes.sum()),
        "top1_fidelity": top1 / len(sizes),
        "top2_fidelity": top2 / len(sizes),
        "pairwise_agreement": matching_pairs / pairs if pairs else 1.0,
        "mean_logit_regret": float(np.mean(regrets)),
        "mean_error_logit_regret": float(np.mean(error_regrets)) if error_regrets else 0.0,
        "rmse_logit": float(np.sqrt(np.mean(np.square(mapped - teacher)))),
    }


def _selection_key(report: dict[str, Any]) -> tuple[float, ...]:
    return (
        2.0 * report["top1_fidelity"] + report["pairwise_agreement"],
        report["top1_fidelity"], report["pairwise_agreement"],
        -report["mean_error_logit_regret"], -report["rmse_logit"],
    )


def _ordinal_labels(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values)
    sorted_values = np.asarray(values)[order]
    count, groups = len(sorted_values), len(OUTPUT_NAMES)
    prefix = np.concatenate(([0.0], np.cumsum(sorted_values)))
    prefix_square = np.concatenate(([0.0], np.cumsum(sorted_values**2)))
    table = np.full((groups + 1, count + 1), np.inf)
    previous = np.full((groups + 1, count + 1), -1, dtype=int)
    table[0, 0] = 0.0
    for group in range(1, groups + 1):
        for end in range(group, count + 1):
            for start in range(group - 1, end):
                size = end - start
                total = prefix[end] - prefix[start]
                cost = prefix_square[end] - prefix_square[start] - total * total / size
                candidate = table[group - 1, start] + cost
                if candidate < table[group, end]:
                    table[group, end], previous[group, end] = candidate, start
    labels_sorted = np.empty(count, dtype=np.int64)
    end = count
    for group in range(groups, 0, -1):
        start = previous[group, end]
        labels_sorted[start:end] = group - 1
        end = start
    labels = np.empty(count, dtype=np.int64)
    labels[order] = labels_sorted
    return labels


def _initial_consequents(firing: np.ndarray, targets: np.ndarray) -> list[tuple[str, np.ndarray]]:
    centroids = output_basis()[2]
    responsibility = firing / np.maximum(firing.sum(axis=1, keepdims=True), 1e-8)
    ridge = 1e-4
    coefficients = np.linalg.solve(
        responsibility.T @ responsibility + ridge * np.eye(len(RULE_ANTECEDENTS)),
        responsibility.T @ targets,
    )
    evidence_mean = (firing.T @ targets) / np.maximum(firing.sum(axis=0), 1e-8)
    dominant = np.argmax(firing, axis=1)
    dominant_mean = np.asarray([
        np.average(targets[dominant == rule], weights=firing[dominant == rule, rule])
        if np.any(dominant == rule) else evidence_mean[rule]
        for rule in range(len(RULE_ANTECEDENTS))
    ])
    nearest = lambda values: np.argmin(np.abs(values[:, None] - centroids[None]), axis=1)
    return [
        ("ridge_responsibility", nearest(coefficients)),
        ("ridge_ordinal", _ordinal_labels(coefficients)),
        ("activation_evidence", nearest(evidence_mean)),
        ("activation_ordinal", _ordinal_labels(evidence_mean)),
        ("dominant_evidence", nearest(dominant_mean)),
        ("dominant_ordinal", _ordinal_labels(dominant_mean)),
    ]


def _coordinate_search(
    firing: np.ndarray,
    sizes: np.ndarray,
    teacher: np.ndarray,
    consequents: np.ndarray,
    weights: np.ndarray,
    low: float,
    high: float,
    *,
    optimize_consequents: bool,
    optimize_weights: bool,
) -> tuple[np.ndarray, np.ndarray]:
    universe, output_mf, _ = output_basis()
    consequent, rule_weights = consequents.copy(), weights.copy()
    contribution = np.minimum(
        firing[:, :, None] * rule_weights[None, :, None], output_mf[consequent][None]
    )
    for rule in range(len(RULE_ANTECEDENTS)):
        other = np.maximum(
            contribution[:, :rule].max(axis=1) if rule else 0.0,
            contribution[:, rule + 1:].max(axis=1) if rule + 1 < len(RULE_ANTECEDENTS) else 0.0,
        )
        best_key, best_label = None, int(consequent[rule])
        candidates = range(len(OUTPUT_NAMES)) if optimize_consequents else (best_label,)
        for candidate in candidates:
            proposed = np.minimum(firing[:, rule, None] * rule_weights[rule], output_mf[candidate])
            report = fidelity(sizes, teacher, _centroid(np.maximum(other, proposed), universe), low, high)
            key = _selection_key(report)
            if best_key is None or key > best_key:
                best_key, best_label = key, int(candidate)
        consequent[rule] = best_label
        contribution[:, rule] = np.minimum(
            firing[:, rule, None] * rule_weights[rule], output_mf[best_label]
        )

    if optimize_weights:
        for rule in range(len(RULE_ANTECEDENTS)):
            other = np.maximum(
                contribution[:, :rule].max(axis=1) if rule else 0.0,
                contribution[:, rule + 1:].max(axis=1) if rule + 1 < len(RULE_ANTECEDENTS) else 0.0,
            )
            best_key, best_weight = None, float(rule_weights[rule])
            for candidate in np.unique(np.append(WEIGHT_GRID, best_weight)):
                proposed = np.minimum(firing[:, rule, None] * candidate, output_mf[consequent[rule]])
                report = fidelity(sizes, teacher, _centroid(np.maximum(other, proposed), universe), low, high)
                key = _selection_key(report)
                if best_key is None or key > best_key:
                    best_key, best_weight = key, float(candidate)
            rule_weights[rule] = best_weight
            contribution[:, rule] = np.minimum(
                firing[:, rule, None] * best_weight, output_mf[consequent[rule]]
            )
    return consequent, rule_weights


def _subset(
    fronts: Sequence[dict[str, Any]], scores: Sequence[np.ndarray], seed: int, maximum: int,
) -> tuple[list[dict[str, Any]], list[np.ndarray]]:
    if maximum <= 0 or len(fronts) <= maximum:
        return list(fronts), list(scores)
    indices = np.sort(np.random.default_rng(seed).choice(len(fronts), maximum, replace=False))
    return [fronts[index] for index in indices], [scores[index] for index in indices]


def fit(
    model_path: str | Path,
    train_folder: str | Path,
    test_folder: str | Path,
    output_path: str | Path,
    *,
    seed: int = 42,
    search_fronts: int = 500,
    cycles: int = 3,
    device: str = "cpu",
) -> dict[str, Any]:
    if search_fronts < 0 or cycles <= 0:
        raise ValueError("search_fronts/cycles non validi")
    contract = model_contract(model_path)
    all_train, test_fronts = load_fronts(train_folder), load_fronts(test_folder)
    assert_disjoint_groups(all_train, test_fronts)
    train_fronts, validation_fronts, validation_groups = split_train_validation(
        all_train, contract.get("validation_groups"), seed
    )
    assert_disjoint_groups(train_fronts, validation_fronts, test_fronts)
    policy = load_policy(model_path, device)
    train_logits = score_fronts(policy, train_fronts)
    validation_logits = score_fronts(policy, validation_fronts)
    train_x, train_z, train_sizes = _flatten(train_fronts, train_logits)
    validation_x, validation_z, validation_sizes = _flatten(validation_fronts, validation_logits)
    low, high = map(float, np.percentile(train_z, (1.0, 99.0)))
    if high <= low:
        raise ValueError("Logit PPO costanti")
    targets = np.clip((train_z - low) / (high - low), 0.0, 1.0) * 100.0
    train_firing = rule_firing(train_x)
    search_front_list, search_logits = _subset(train_fronts, train_logits, seed, search_fronts)
    search_x, search_z, search_sizes = _flatten(search_front_list, search_logits)
    search_firing = rule_firing(search_x)

    initializations = []
    seen = set()
    for name, inferred in _initial_consequents(train_firing, targets):
        for shift in range(-2, 3):
            labels = np.clip(inferred + shift, 0, len(OUTPUT_NAMES) - 1).astype(np.int64)
            signature = tuple(labels)
            if signature in seen:
                continue
            seen.add(signature)
            weights = np.ones(len(RULE_ANTECEDENTS))
            report = fidelity(
                search_sizes, search_z,
                mamdani_scores_from_firing(search_firing, labels, weights), low, high,
            )
            initializations.append((f"{name}:shift_{shift:+d}", labels, weights, report))
    name, labels, weights, _ = max(initializations, key=lambda item: _selection_key(item[3]))
    snapshots = [(f"{name}:initial", labels.copy(), weights.copy())]
    for cycle in range(cycles):
        labels, weights = _coordinate_search(
            search_firing, search_sizes, search_z, labels, weights, low, high,
            optimize_consequents=True, optimize_weights=False,
        )
        snapshots.append((f"cycle_{cycle + 1}:consequents", labels.copy(), weights.copy()))
        labels, weights = _coordinate_search(
            search_firing, search_sizes, search_z, labels, weights, low, high,
            optimize_consequents=False, optimize_weights=True,
        )
        snapshots.append((f"cycle_{cycle + 1}:weights", labels.copy(), weights.copy()))

    validation_firing = rule_firing(validation_x)
    validation_trials = []
    for snapshot, candidate_labels, candidate_weights in snapshots:
        report = fidelity(
            validation_sizes, validation_z,
            mamdani_scores_from_firing(validation_firing, candidate_labels, candidate_weights),
            low, high,
        )
        validation_trials.append({
            "snapshot": snapshot,
            "consequents": candidate_labels.tolist(),
            "weights": candidate_weights.tolist(),
            "metrics": report,
        })
    selected = max(validation_trials, key=lambda item: _selection_key(item["metrics"]))
    labels = np.asarray(selected["consequents"], dtype=np.int64)
    weights = np.asarray(selected["weights"], dtype=np.float64)

    # Hold-out PPO scores and fuzzy activations are touched only after selection.
    test_logits = score_fronts(policy, test_fronts)
    test_x, test_z, test_sizes = _flatten(test_fronts, test_logits)
    test_firing = rule_firing(test_x)
    train_support = train_firing.mean(axis=0)
    test_support = test_firing.mean(axis=0)
    artifact = {
        "format_version": 1,
        "model_type": "mamdani_linguistic_fixed_antecedents",
        "basis_signature": basis_signature(),
        "teacher": str(Path(model_path).resolve()),
        "teacher_sha256": sha256_file(model_path),
        "rule_count": len(RULE_ANTECEDENTS),
        "fixed_structure": {
            "antecedents": True,
            "output_membership_shapes": True,
            "rule_antecedent_structure": True,
            "learned_consequent_labels": True,
            "learned_rule_weights": True,
        },
        "inference": {
            "and": "minimum", "or": "maximum", "implication": "minimum",
            "aggregation": "maximum", "defuzzification": "centroid",
        },
        "rules": [{
            "id": f"R{index + 1}",
            "name": RULE_NAMES[index],
            "antecedents": list(RULE_ANTECEDENTS[index]),
            "consequent": OUTPUT_NAMES[labels[index]],
            "weight": float(weights[index]),
            "coverage_train": float(train_support[index]),
            "coverage_test": float(test_support[index]),
        } for index in range(len(RULE_ANTECEDENTS))],
        "calibration": {"low_logit": low, "high_logit": high},
        "training": {
            "seed": seed,
            "search_fronts": len(search_front_list),
            "cycles": cycles,
            "selected_snapshot": selected["snapshot"],
            "validation_trials": validation_trials,
            "test_used_for_selection": False,
        },
        "validation_groups": validation_groups,
        "metrics": {
            "train": fidelity(
                train_sizes, train_z,
                mamdani_scores_from_firing(train_firing, labels, weights), low, high,
            ),
            "validation": fidelity(
                validation_sizes, validation_z,
                mamdani_scores_from_firing(validation_firing, labels, weights), low, high,
            ),
            "test": fidelity(
                test_sizes, test_z,
                mamdani_scores_from_firing(test_firing, labels, weights), low, high,
            ),
        },
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as handle:
        json.dump(artifact, handle, indent=2, ensure_ascii=False, allow_nan=False)
    return artifact


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--model", required=True)
    result.add_argument(
        "--train-fronts", default="risultati/addestramento/genetico/pruning/train"
    )
    result.add_argument(
        "--test-fronts", default="risultati/addestramento/genetico/pruning/test"
    )
    result.add_argument("--output", required=True)
    result.add_argument("--seed", type=int, default=42)
    result.add_argument("--search-fronts", type=int, default=500)
    result.add_argument("--cycles", type=int, default=3)
    result.add_argument("--device", default="cpu")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    artifact = fit(
        args.model, args.train_fronts, args.test_fronts, args.output,
        seed=args.seed, search_fronts=args.search_fronts, cycles=args.cycles, device=args.device,
    )
    for split in ("validation", "test"):
        values = artifact["metrics"][split]
        print(
            f"{split}: Top-1={100 * values['top1_fidelity']:.2f}%  "
            f"Top-2={100 * values['top2_fidelity']:.2f}%  "
            f"pairwise={100 * values['pairwise_agreement']:.2f}%"
        )
    print(f"snapshot={artifact['training']['selected_snapshot']} | output={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
