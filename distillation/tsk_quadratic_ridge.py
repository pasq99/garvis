"""Fixed 27-rule, 10-term quadratic TSK fitted directly to PPO logits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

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
from interpretability.fuzzy_common import (
    RULES,
    TERM_NAMES,
    fixed_points,
    rule_activations,
)
from interpretability.metrics import evaluate_fronts


TERMS = (
    "bias", "x1", "x2", "x3", "x1^2", "x2^2", "x3^2",
    "x1*x2", "x1*x3", "x2*x3",
)
RIDGES = (1e-8, 1e-6, 1e-4, 1e-2, 1.0)
BLOCK_SIZE = 8192


def polynomial_terms(features: np.ndarray) -> np.ndarray:
    values = np.asarray(features, dtype=np.float64).reshape(-1, 3)
    x1, x2, x3 = values.T
    return np.column_stack((
        np.ones(len(values)), x1, x2, x3, x1 * x1, x2 * x2, x3 * x3,
        x1 * x2, x1 * x3, x2 * x3,
    ))


def normalized_activation(features: np.ndarray) -> np.ndarray:
    values = np.asarray(features, dtype=np.float32).reshape(-1, 3)
    with torch.no_grad():
        activation = rule_activations(
            torch.from_numpy(values), fixed_points(), "product"
        ).double().numpy()
    return activation / np.maximum(activation.sum(axis=1, keepdims=True), 1e-12)


def design_matrix(features: np.ndarray) -> np.ndarray:
    activation = normalized_activation(features)
    terms = polynomial_terms(features)
    return (activation[:, :, None] * terms[:, None, :]).reshape(len(terms), -1)


def _flatten(
    fronts: Sequence[dict[str, Any]], scores: Sequence[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    if len(fronts) != len(scores):
        raise ValueError("Fronti e score PPO disallineati")
    sizes = np.asarray([len(front["routes"]) for front in fronts], dtype=np.int32)
    return (
        np.concatenate([front_features(front) for front in fronts]).astype(np.float64),
        np.concatenate(scores).astype(np.float64),
        sizes,
        [str(front["front_id"]) for front in fronts],
    )


def _split_values(values: np.ndarray, sizes: np.ndarray) -> list[np.ndarray]:
    offsets = np.cumsum(np.concatenate(([0], sizes)))
    return [values[offsets[index]:offsets[index + 1]] for index in range(len(sizes))]


def metrics(
    front_ids: Sequence[str], sizes: np.ndarray, teacher: np.ndarray, predicted: np.ndarray,
) -> dict[str, Any]:
    report = evaluate_fronts(
        front_ids, _split_values(teacher, sizes), _split_values(predicted, sizes)
    )
    report["aggregate"]["raw_score_rmse"] = float(
        np.sqrt(np.mean(np.square(predicted - teacher)))
    )
    return report


def _selection_key(report: dict[str, Any]) -> tuple[float, ...]:
    aggregate = report["aggregate"]
    return (
        float(aggregate["top1_fidelity"]),
        float(aggregate["pairwise_accuracy"]),
        -float(aggregate["normalized_regret"]),
        -float(aggregate["raw_score_rmse"]),
    )


def _compressed_qr_system(
    features: np.ndarray, targets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    width = len(RULES) * len(TERMS)
    sum_squares = np.zeros(width, dtype=np.float64)
    for start in range(0, len(features), BLOCK_SIZE):
        design = design_matrix(features[start:start + BLOCK_SIZE])
        sum_squares += np.einsum("ij,ij->j", design, design)
    scales = np.sqrt(sum_squares / len(features))
    scales[scales < np.finfo(np.float64).eps] = 1.0

    roots, projected = [], []
    normalizer = np.sqrt(len(features))
    for start in range(0, len(features), BLOCK_SIZE):
        design = design_matrix(features[start:start + BLOCK_SIZE]) / scales / normalizer
        target = targets[start:start + BLOCK_SIZE] / normalizer
        orthogonal, root = np.linalg.qr(design, mode="reduced")
        roots.append(root)
        projected.append(orthogonal.T @ target)
    return np.vstack(roots), np.concatenate(projected), scales


def _solve_ridge(
    compressed: np.ndarray, projected: np.ndarray, scales: np.ndarray, ridge: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    width = compressed.shape[1]
    augmented = np.vstack((compressed, np.sqrt(ridge) * np.eye(width)))
    right = np.concatenate((projected, np.zeros(width)))
    standardized, _, rank, singular = np.linalg.lstsq(augmented, right, rcond=None)
    coefficients = standardized / scales
    return coefficients, standardized, {
        "solver": "column_rms_blocked_qr_numpy_lstsq",
        "regularized_rank": int(rank),
        "regularized_condition_number": float(singular[0] / singular[-1]),
        "standardized_coefficient_max_abs": float(np.abs(standardized).max()),
        "coefficient_max_abs": float(np.abs(coefficients).max()),
    }


def predict(features: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    return np.concatenate([
        design_matrix(features[start:start + BLOCK_SIZE]) @ coefficients
        for start in range(0, len(features), BLOCK_SIZE)
    ])


def fit(
    model_path: str | Path,
    train_folder: str | Path,
    test_folder: str | Path,
    output_path: str | Path,
    *,
    ridge: float | None = None,
    seed: int = 42,
    device: str = "cpu",
) -> dict[str, Any]:
    if ridge is not None and ridge <= 0.0:
        raise ValueError("ridge deve essere positiva")
    contract = model_contract(model_path)
    all_train = load_fronts(train_folder)
    test_fronts = load_fronts(test_folder)
    assert_disjoint_groups(all_train, test_fronts)
    train_fronts, validation_fronts, validation_groups = split_train_validation(
        all_train, contract.get("validation_groups"), seed
    )
    assert_disjoint_groups(train_fronts, validation_fronts, test_fronts)

    model = load_policy(model_path, device)
    train_scores = score_fronts(model, train_fronts)
    validation_scores = score_fronts(model, validation_fronts)
    train_x, train_y, train_sizes, train_ids = _flatten(train_fronts, train_scores)
    validation_x, validation_y, validation_sizes, validation_ids = _flatten(
        validation_fronts, validation_scores
    )

    compressed, projected, scales = _compressed_qr_system(train_x, train_y)
    unregularized_rank = int(np.linalg.matrix_rank(compressed))
    trials, solutions = [], {}
    for value in ((float(ridge),) if ridge is not None else RIDGES):
        coefficients, standardized, diagnostics = _solve_ridge(
            compressed, projected, scales, value
        )
        validation_report = metrics(
            validation_ids, validation_sizes, validation_y,
            predict(validation_x, coefficients),
        )
        trials.append({"ridge": value, "metrics": validation_report["aggregate"], **diagnostics})
        solutions[value] = (coefficients, standardized, diagnostics)

    selected = max(trials, key=lambda item: _selection_key({"aggregate": item["metrics"]}))
    selected_ridge = float(selected["ridge"])
    coefficients, standardized, diagnostics = solutions[selected_ridge]
    coefficient_matrix = coefficients.reshape(len(RULES), len(TERMS))
    activation = normalized_activation(train_x)

    # The hold-out is touched only after model selection is complete.
    test_scores = score_fronts(model, test_fronts)
    test_x, test_y, test_sizes, test_ids = _flatten(test_fronts, test_scores)
    artifact = {
        "format_version": 1,
        "model_type": "tsk2_fixed_quadratic_ridge",
        "teacher": str(Path(model_path).resolve()),
        "teacher_sha256": sha256_file(model_path),
        "fit_target": "raw PPO route logits",
        "inference_clipping": False,
        "antecedents": "exact fixed rlfuzzy linguistic partition",
        "rule_operator": "normalized product",
        "rules": [
            {
                "id": f"R{index + 1}",
                "name": " AND ".join(
                    TERM_NAMES[feature][term] for feature, term in enumerate(rule)
                ),
                "antecedents": [
                    TERM_NAMES[feature][term] for feature, term in enumerate(rule)
                ],
                "train_effective_coverage": float(activation[:, index].mean()),
                "coefficients": dict(zip(TERMS, coefficient_matrix[index].tolist())),
            }
            for index, rule in enumerate(RULES)
        ],
        "complexity": {
            "rules": len(RULES),
            "terms_per_rule": len(TERMS),
            "parameters": len(coefficients),
        },
        "terms": list(TERMS),
        "coefficients": coefficient_matrix.tolist(),
        "standardized_coefficients": standardized.reshape(len(RULES), len(TERMS)).tolist(),
        "column_scales": scales.reshape(len(RULES), len(TERMS)).tolist(),
        "selected_ridge": selected_ridge,
        "solver": {"unregularized_rank": unregularized_rank, **diagnostics},
        "ridge_trials": trials,
        "validation_groups": validation_groups,
        "metrics": {
            "train": metrics(train_ids, train_sizes, train_y, predict(train_x, coefficients)),
            "validation": metrics(
                validation_ids, validation_sizes, validation_y,
                predict(validation_x, coefficients),
            ),
            "test": metrics(test_ids, test_sizes, test_y, predict(test_x, coefficients)),
        },
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as handle:
        json.dump(artifact, handle, indent=2, ensure_ascii=False, allow_nan=False)
    return artifact


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument(
        "--model",
        default="risultati/addestramento/fine_tuning_hitl/ppo_10/model.zip",
    )
    result.add_argument(
        "--train-fronts", default="risultati/addestramento/genetico/pruning/train"
    )
    result.add_argument(
        "--test-fronts", default="risultati/addestramento/genetico/pruning/test"
    )
    result.add_argument("--output", required=True)
    result.add_argument("--ridge", type=float)
    result.add_argument("--seed", type=int, default=42)
    result.add_argument("--device", default="cpu")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    artifact = fit(
        args.model, args.train_fronts, args.test_fronts, args.output,
        ridge=args.ridge, seed=args.seed, device=args.device,
    )
    for split in ("validation", "test"):
        values = artifact["metrics"][split]["aggregate"]
        print(
            f"{split}: Top-1={100 * values['top1_fidelity']:.2f}%  "
            f"Top-2={100 * values['top2_fidelity']:.2f}%  "
            f"pairwise={100 * values['pairwise_accuracy']:.2f}%"
        )
    print(f"ridge={artifact['selected_ridge']:g} | output={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
