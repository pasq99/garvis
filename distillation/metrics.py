"""Common group-aware ranking fidelity and drift metrics."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from scipy.stats import kendalltau, spearmanr

from interpretability.data import softmax


def _arrays(
    teacher_scores: Sequence[float], surrogate_scores: Sequence[float]
) -> tuple[np.ndarray, np.ndarray]:
    teacher = np.asarray(teacher_scores, dtype=np.float64).reshape(-1)
    surrogate = np.asarray(surrogate_scores, dtype=np.float64).reshape(-1)
    if not len(teacher) or teacher.shape != surrogate.shape:
        raise ValueError("Score teacher/surrogate vuoti o disallineati")
    if not np.isfinite(teacher).all() or not np.isfinite(surrogate).all():
        raise ValueError("Gli score devono essere finiti")
    return teacher, surrogate


def top1_fidelity(
    teacher_scores: Sequence[float], surrogate_scores: Sequence[float], tolerance: float = 0.0
) -> float:
    teacher, surrogate = _arrays(teacher_scores, surrogate_scores)
    if tolerance < 0.0:
        raise ValueError("tolerance deve essere non negativa")
    selected = int(np.argmax(surrogate))
    return float(teacher[selected] >= teacher.max() - tolerance)


def top2_fidelity(
    teacher_scores: Sequence[float], surrogate_scores: Sequence[float], tolerance: float = 0.0
) -> float:
    teacher, surrogate = _arrays(teacher_scores, surrogate_scores)
    if tolerance < 0.0:
        raise ValueError("tolerance deve essere non negativa")
    expected = np.flatnonzero(teacher >= teacher.max() - tolerance)
    top_two = np.argsort(-surrogate, kind="stable")[:min(2, len(surrogate))]
    return float(bool(np.intersect1d(expected, top_two).size))


def pairwise_counts(
    teacher_scores: Sequence[float], surrogate_scores: Sequence[float], tolerance: float = 1e-8
) -> dict[str, int]:
    teacher, surrogate = _arrays(teacher_scores, surrogate_scores)
    if tolerance < 0.0:
        raise ValueError("tolerance deve essere non negativa")
    first, second = np.triu_indices(len(teacher), 1)
    teacher_delta = teacher[first] - teacher[second]
    surrogate_delta = surrogate[first] - surrogate[second]
    teacher_sign = np.where(np.abs(teacher_delta) <= tolerance, 0, np.sign(teacher_delta))
    surrogate_sign = np.where(
        np.abs(surrogate_delta) <= tolerance, 0, np.sign(surrogate_delta)
    )
    return {
        "correct": int(np.count_nonzero(teacher_sign == surrogate_sign)),
        "pairs": int(len(first)),
        "teacher_ties": int(np.count_nonzero(teacher_sign == 0)),
        "surrogate_ties": int(np.count_nonzero(surrogate_sign == 0)),
    }


def pairwise_accuracy(
    teacher_scores: Sequence[float], surrogate_scores: Sequence[float], tolerance: float = 1e-8
) -> float:
    counts = pairwise_counts(teacher_scores, surrogate_scores, tolerance)
    return counts["correct"] / counts["pairs"] if counts["pairs"] else 1.0


def _constant(values: np.ndarray, tolerance: float) -> bool:
    return float(values.max() - values.min()) <= tolerance


def _tolerance_groups(values: np.ndarray, tolerance: float) -> np.ndarray:
    """Represent tolerance-defined adjacent clusters as exact ties for correlations."""
    if tolerance < 0.0:
        raise ValueError("tolerance deve essere non negativa")
    order = np.argsort(values, kind="stable")
    groups = np.empty(len(values), dtype=np.int64)
    group = 0
    anchor = float(values[order[0]])
    for index in order:
        if float(values[index]) - anchor > tolerance:
            group += 1
            anchor = float(values[index])
        groups[index] = group
    return groups


def kendall_tau(
    teacher_scores: Sequence[float], surrogate_scores: Sequence[float], tolerance: float = 1e-8
) -> float:
    teacher, surrogate = _arrays(teacher_scores, surrogate_scores)
    teacher_constant, surrogate_constant = _constant(teacher, tolerance), _constant(
        surrogate, tolerance
    )
    if teacher_constant or surrogate_constant:
        return float(teacher_constant and surrogate_constant)
    value = float(kendalltau(
        _tolerance_groups(teacher, tolerance), _tolerance_groups(surrogate, tolerance),
        variant="b",
    ).statistic)
    return value if math.isfinite(value) else 0.0


def spearman_rho(
    teacher_scores: Sequence[float], surrogate_scores: Sequence[float], tolerance: float = 1e-8
) -> float:
    teacher, surrogate = _arrays(teacher_scores, surrogate_scores)
    teacher_constant, surrogate_constant = _constant(teacher, tolerance), _constant(
        surrogate, tolerance
    )
    if teacher_constant or surrogate_constant:
        return float(teacher_constant and surrogate_constant)
    value = float(spearmanr(
        _tolerance_groups(teacher, tolerance), _tolerance_groups(surrogate, tolerance)
    ).statistic)
    return value if math.isfinite(value) else 0.0


def normalized_regret(
    teacher_scores: Sequence[float], surrogate_scores: Sequence[float], tolerance: float = 1e-8
) -> float:
    teacher, surrogate = _arrays(teacher_scores, surrogate_scores)
    span = float(teacher.max() - teacher.min())
    if span <= tolerance:
        return 0.0
    return float(
        (teacher.max() - teacher[int(np.argmax(surrogate))]) / span
    )


def minmax(values: Sequence[float], tolerance: float = 1e-8) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    span = float(array.max() - array.min())
    return np.zeros_like(array) if span <= tolerance else (array - array.min()) / span


def top_margin(
    teacher_scores: Sequence[float], tolerance: float = 1e-8,
) -> dict[str, float | None]:
    """Return the PPO top-two gap on raw and canonical per-front min-max scales."""
    teacher = np.asarray(teacher_scores, dtype=np.float64).reshape(-1)
    if not len(teacher) or not np.isfinite(teacher).all() or tolerance < 0.0:
        raise ValueError("Score PPO vuoti/non finiti o tolerance non valida")
    span = float(teacher.max() - teacher.min())
    if len(teacher) < 2:
        return {"margin_abs": None, "margin_norm": None, "score_range": span}
    order = np.argsort(-teacher, kind="stable")
    normalized = minmax(teacher, tolerance)
    return {
        "margin_abs": float(teacher[order[0]] - teacher[order[1]]),
        "margin_norm": float(normalized[order[0]] - normalized[order[1]]),
        "score_range": span,
    }


def topk_containment(
    teacher_scores: Sequence[float], surrogate_scores: Sequence[float], k: int,
    tolerance: float = 0.0,
) -> float:
    """Whether a tolerance-equivalent PPO top route occurs in surrogate top-k."""
    teacher, surrogate = _arrays(teacher_scores, surrogate_scores)
    if k <= 0 or tolerance < 0.0:
        raise ValueError("k deve essere positivo e tolerance non negativa")
    k_eff = min(k, len(teacher))
    teacher_top = np.flatnonzero(teacher >= teacher.max() - tolerance)
    surrogate_top = np.argsort(-surrogate, kind="stable")[:k_eff]
    return float(bool(np.intersect1d(teacher_top, surrogate_top).size))


def topk_set_overlap(
    teacher_scores: Sequence[float], surrogate_scores: Sequence[float], k: int,
) -> float:
    """Fractional overlap of stable PPO and surrogate top-k sets."""
    teacher, surrogate = _arrays(teacher_scores, surrogate_scores)
    if k <= 0:
        raise ValueError("k deve essere positivo")
    k_eff = min(k, len(teacher))
    teacher_top = np.argsort(-teacher, kind="stable")[:k_eff]
    surrogate_top = np.argsort(-surrogate, kind="stable")[:k_eff]
    return float(np.intersect1d(teacher_top, surrogate_top).size / k_eff)


def pairwise_at_teacher_topk(
    teacher_scores: Sequence[float], surrogate_scores: Sequence[float], k: int,
    tolerance: float = 1e-8,
) -> dict[str, int | float]:
    """Pairwise agreement restricted to the PPO-defined top-k routes."""
    teacher, surrogate = _arrays(teacher_scores, surrogate_scores)
    if k <= 0:
        raise ValueError("k deve essere positivo")
    selected = np.argsort(-teacher, kind="stable")[:min(k, len(teacher))]
    counts = pairwise_counts(teacher[selected], surrogate[selected], tolerance)
    return {
        **counts,
        "k_eff": len(selected),
        "accuracy": counts["correct"] / counts["pairs"] if counts["pairs"] else 1.0,
    }


def top1_error_severity(
    teacher_scores: Sequence[float], surrogate_scores: Sequence[float],
    tolerance: float = 1e-8,
) -> dict[str, float | int | bool]:
    """Describe the PPO rank and score loss of the surrogate-selected route."""
    teacher, surrogate = _arrays(teacher_scores, surrogate_scores)
    order = np.argsort(-teacher, kind="stable")
    selected = int(np.argsort(-surrogate, kind="stable")[0])
    rank = int(np.flatnonzero(order == selected)[0]) + 1
    score_loss = float(teacher[order[0]] - teacher[selected])
    normalized_loss = normalized_regret(teacher, surrogate, tolerance)
    return {
        "top1_correct": bool(teacher[selected] >= teacher.max() - tolerance),
        "selected_ppo_rank": rank,
        "score_loss": score_loss,
        "normalized_score_loss": normalized_loss,
        "normalized_rank_loss": float((rank - 1) / max(1, len(teacher) - 1)),
    }


def top_region_ambiguity(
    teacher_scores: Sequence[float], deltas: Sequence[float] = (0.01, 0.025, 0.05),
    tolerance: float = 1e-8,
) -> dict[str, int]:
    """Count routes lying within fixed normalized score gaps from the PPO top route."""
    teacher = np.asarray(teacher_scores, dtype=np.float64).reshape(-1)
    if not len(teacher) or not np.isfinite(teacher).all() or tolerance < 0.0:
        raise ValueError("Score PPO vuoti/non finiti o tolerance non valida")
    if any(delta < 0.0 for delta in deltas):
        raise ValueError("Le soglie di ambiguity devono essere non negative")
    normalized = minmax(teacher, tolerance)
    gaps = normalized.max() - normalized
    names = {0.01: "n_close_1pct", 0.025: "n_close_2_5pct", 0.05: "n_close_5pct"}
    return {
        names.get(float(delta), f"n_close_{delta:g}"): int(np.count_nonzero(gaps <= delta))
        for delta in deltas
    }


def bootstrap_front_indices(n_fronts: int, reps: int, seed: int) -> np.ndarray:
    """Deterministically resample complete Pareto fronts with replacement."""
    if n_fronts <= 0 or reps <= 0:
        raise ValueError("n_fronts e reps devono essere positivi")
    return np.random.default_rng(seed).integers(n_fronts, size=(reps, n_fronts))


def jensen_shannon_divergence(
    teacher_scores: Sequence[float],
    surrogate_scores: Sequence[float],
    temperature: float = 1.0,
    tolerance: float = 1e-8,
    normalize_scores: bool = True,
) -> float:
    teacher, surrogate = _arrays(teacher_scores, surrogate_scores)
    if normalize_scores:
        teacher, surrogate = minmax(teacher, tolerance), minmax(surrogate, tolerance)
    p, q = softmax(teacher, temperature), softmax(surrogate, temperature)
    midpoint = 0.5 * (p + q)
    divergence = 0.5 * np.sum(p * np.log(p / midpoint)) + 0.5 * np.sum(
        q * np.log(q / midpoint)
    )
    return float(max(0.0, divergence))


def evaluate_front(
    teacher_scores: Sequence[float],
    surrogate_scores: Sequence[float],
    *,
    tolerance: float = 1e-8,
    temperature: float = 1.0,
    normalize_js_scores: bool = True,
) -> dict[str, float | int]:
    teacher, surrogate = _arrays(teacher_scores, surrogate_scores)
    pairs = pairwise_counts(teacher, surrogate, tolerance)
    return {
        "routes": len(teacher),
        "top1_fidelity": top1_fidelity(teacher, surrogate, tolerance),
        "top2_fidelity": top2_fidelity(teacher, surrogate, tolerance),
        "pairwise_accuracy": pairs["correct"] / pairs["pairs"] if pairs["pairs"] else 1.0,
        "pairwise_correct": pairs["correct"],
        "pairwise_pairs": pairs["pairs"],
        "teacher_ties": pairs["teacher_ties"],
        "surrogate_ties": pairs["surrogate_ties"],
        "kendall_tau": kendall_tau(teacher, surrogate, tolerance),
        "spearman_rho": spearman_rho(teacher, surrogate, tolerance),
        "normalized_regret": normalized_regret(teacher, surrogate, tolerance),
        "js_divergence": jensen_shannon_divergence(
            teacher, surrogate, temperature, tolerance, normalize_js_scores
        ),
    }


def evaluate_fronts(
    front_ids: Sequence[str],
    teacher_scores: Sequence[Sequence[float]],
    surrogate_scores: Sequence[Sequence[float]],
    *,
    tolerance: float = 1e-8,
    temperature: float = 1.0,
    normalize_js_scores: bool = True,
) -> dict[str, Any]:
    if not (len(front_ids) == len(teacher_scores) == len(surrogate_scores)):
        raise ValueError("front_ids e score per fronte sono disallineati")
    if not front_ids:
        raise ValueError("Nessun fronte da valutare")
    details = []
    for front_id, teacher, surrogate in zip(front_ids, teacher_scores, surrogate_scores):
        details.append({
            "front_id": str(front_id),
            **evaluate_front(
                teacher,
                surrogate,
                tolerance=tolerance,
                temperature=temperature,
                normalize_js_scores=normalize_js_scores,
            ),
        })
    total_pairs = sum(int(item["pairwise_pairs"]) for item in details)
    total_correct = sum(int(item["pairwise_correct"]) for item in details)
    mean_fields = (
        "top1_fidelity", "top2_fidelity", "pairwise_accuracy", "kendall_tau",
        "spearman_rho", "normalized_regret", "js_divergence",
    )
    aggregate = {
        "fronts": len(details),
        "routes": sum(int(item["routes"]) for item in details),
        "pairwise_accuracy": total_correct / total_pairs if total_pairs else 1.0,
        "pairwise_accuracy_macro": float(
            np.mean([item["pairwise_accuracy"] for item in details])
        ),
        "pairwise_pairs": total_pairs,
        "pairwise_correct": total_correct,
        "teacher_ties": sum(int(item["teacher_ties"]) for item in details),
        "surrogate_ties": sum(int(item["surrogate_ties"]) for item in details),
    }
    for field in mean_fields:
        if field != "pairwise_accuracy":
            aggregate[field] = float(np.mean([item[field] for item in details]))
    return {"aggregate": aggregate, "per_front": details}
