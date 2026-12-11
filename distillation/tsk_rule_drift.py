"""Readable rule drift between two fixed-basis quadratic TSK artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from distillation.data import front_features, load_fronts
from distillation.plots import _save, plt
from distillation.tsk_quadratic_ridge import TERMS, normalized_activation, polynomial_terms


FEATURES = ("path ratio", "horizontal error", "bearing error")


def _load(path: str | Path) -> dict[str, Any]:
    artifact = json.loads(Path(path).read_text(encoding="utf-8"))
    if artifact.get("model_type") != "tsk2_fixed_quadratic_ridge":
        raise ValueError(f"Non e un artefatto TSK2 fixed: {path}")
    if tuple(artifact.get("terms", ())) != TERMS:
        raise ValueError(f"Termini TSK incompatibili: {path}")
    return artifact


def _same_rules(left: dict[str, Any], right: dict[str, Any]) -> None:
    keys = lambda artifact: [
        (rule["id"], rule["name"], tuple(rule["antecedents"])) for rule in artifact["rules"]
    ]
    if keys(left) != keys(right):
        raise ValueError("I due TSK non condividono la stessa base di regole")
    if not np.allclose(left["column_scales"], right["column_scales"], rtol=1e-7, atol=1e-12):
        raise ValueError("I coefficienti non sono standardizzati sulla stessa base dati")


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, probability: float) -> float:
    order = np.argsort(values)
    sorted_values, sorted_weights = values[order], weights[order]
    cumulative = np.cumsum(sorted_weights)
    return float(np.interp(probability * cumulative[-1], cumulative, sorted_values))


def local_rule_effects(
    features: np.ndarray, activation: np.ndarray, coefficients: np.ndarray, *, steps: int = 101,
) -> dict[str, Any] | None:
    """Evaluate one rule consequent inside its empirical activation support."""
    weights = np.asarray(activation, dtype=np.float64)
    if weights.sum() <= 1e-12:
        return None
    effective_samples = float(weights.sum() ** 2 / np.sum(weights ** 2))
    if effective_samples < 5.0:
        return None
    values = np.asarray(features, dtype=np.float64)
    center = np.average(values, axis=0, weights=weights)
    baseline = (polynomial_terms(center[None]) @ coefficients).item()
    effects, ranges = [], []
    for feature in range(3):
        low = _weighted_quantile(values[:, feature], weights, 0.05)
        high = _weighted_quantile(values[:, feature], weights, 0.95)
        varied = np.repeat(center[None], steps, axis=0)
        varied[:, feature] = np.linspace(low, high, steps)
        effects.append(polynomial_terms(varied) @ coefficients - baseline)
        ranges.append((low, high))
    return {
        "center": center, "ranges": np.asarray(ranges), "effects": np.asarray(effects),
        "effective_samples": effective_samples,
    }


def _bar_grid(
    rules: Sequence[dict[str, Any]], effects: Sequence[np.ndarray | None],
    output: Path, filename: str, title: str,
) -> None:
    fig, axes = plt.subplots(9, 3, figsize=(16, 25), sharex=True)
    feature_labels = [f"f{index} · {name}" for index, name in enumerate(FEATURES, start=1)]
    axes[0, 0].set_xticks(range(len(FEATURES)), feature_labels)
    for axis, rule, values in zip(axes.flat, rules, effects):
        axis.set_title(f"{rule['id']} — {rule['name']}", fontsize=8)
        if values is None:
            axis.text(.5, .5, "Regola non supportata\ndai dati", ha="center", va="center")
            axis.tick_params(axis="x", bottom=False, labelbottom=False)
            axis.set_yticks([])
            continue
        colors = ["#2e7d32" if value > 1e-8 else "#c62828" if value < -1e-8 else "#757575"
                  for value in values]
        bars = axis.bar(range(3), values, color=colors)
        axis.axhline(0.0, color="black", linewidth=0.6, alpha=0.5)
        limit = max(1.0, float(np.max(np.abs(values))) * 1.25)
        axis.set_ylim(-limit, limit)
        for bar, value in zip(bars, values):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                value + (0.05 * limit if value >= 0 else -0.05 * limit),
                f"{value:+.2f}", ha="center", va="bottom" if value >= 0 else "top", fontsize=6,
            )
        axis.tick_params(axis="x", labelbottom=True, labelsize=6)
        axis.grid(alpha=0.2)
    fig.suptitle(title, fontsize=16, y=1.02)
    fig.supxlabel("Fitness")
    fig.supylabel("Effetto sul conseguente: 95° − 5° percentile empirico (logit)")
    _save(fig, output, filename)


def run(
    ppo0_path: str | Path, ppo10_path: str | Path, output_dir: str | Path,
    fronts_path: str | Path,
) -> dict[str, Any]:
    ppo0, ppo10 = _load(ppo0_path), _load(ppo10_path)
    _same_rules(ppo0, ppo10)
    standardized0 = np.asarray(ppo0["standardized_coefficients"], dtype=np.float64)
    standardized10 = np.asarray(ppo10["standardized_coefficients"], dtype=np.float64)
    delta = standardized10 - standardized0
    coefficients0 = np.asarray(ppo0["coefficients"], dtype=np.float64)
    coefficients10 = np.asarray(ppo10["coefficients"], dtype=np.float64)
    features = np.concatenate([front_features(front) for front in load_fronts(fronts_path)])
    activation = normalized_activation(features)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    details, effects0, effects10 = [], [], []
    for index, rule in enumerate(ppo0["rules"]):
        effect0 = local_rule_effects(features, activation[:, index], coefficients0[index])
        effect10 = local_rule_effects(features, activation[:, index], coefficients10[index])
        supported = effect0 is not None and effect10 is not None
        change0 = effect0["effects"][:, -1] - effect0["effects"][:, 0] if supported else None
        change10 = effect10["effects"][:, -1] - effect10["effects"][:, 0] if supported else None
        effects0.append(change0)
        effects10.append(change10)
        details.append({
            "id": rule["id"], "name": rule["name"], "supported": supported,
            "effective_samples": effect0["effective_samples"] if supported else 0.0,
            "empirical_center": effect0["center"].tolist() if supported else None,
            "empirical_ranges": dict(zip(FEATURES, effect0["ranges"].tolist())) if supported else None,
            "ppo0_effect_low_to_high": dict(zip(FEATURES, change0.tolist())) if supported else None,
            "ppo10_effect_low_to_high": dict(zip(FEATURES, change10.tolist())) if supported else None,
            "drift_effect_low_to_high": dict(zip(FEATURES, (change10 - change0).tolist())) if supported else None,
            "coefficient_delta": dict(zip(TERMS, delta[index].tolist())),
            "coefficient_drift_rms": float(np.sqrt(np.mean(delta[index] ** 2))),
        })
    drift_effects = [
        after - before if before is not None and after is not None else None
        for before, after in zip(effects0, effects10)
    ]
    _bar_grid(
        ppo0["rules"], effects0, output, "tsk_rule_effect_ppo0",
        "TSK2 PPO0 — effetto delle tre fitness nelle 27 regole",
    )
    _bar_grid(
        ppo0["rules"], effects10, output, "tsk_rule_effect_ppo10",
        "TSK2 PPO10 — effetto delle tre fitness nelle 27 regole",
    )
    _bar_grid(
        ppo0["rules"], drift_effects, output, "tsk_rule_effect_drift",
        "TSK2 — drift dell'effetto delle tre fitness (PPO10 − PPO0)",
    )

    artifact = {
        "model_type": "tsk2_rule_drift",
        "from": str(Path(ppo0_path).resolve()),
        "to": str(Path(ppo10_path).resolve()),
        "coefficient_basis": "standardized_coefficients",
        "rule_influence": "local quadratic consequent; other features fixed at activation-weighted center",
        "empirical_support": "5th-95th activation-weighted quantiles on the supplied fronts",
        "fronts": str(Path(fronts_path).resolve()),
        "rules": details,
    }
    with (output / "tsk_rule_drift.json").open("x", encoding="utf-8") as handle:
        json.dump(artifact, handle, indent=2, ensure_ascii=False, allow_nan=False)
    return artifact


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--ppo0", required=True, help="Artefatto JSON TSK2 di PPO0")
    result.add_argument("--ppo10", required=True, help="Artefatto JSON TSK2 di PPO10")
    result.add_argument("--output-dir", required=True)
    result.add_argument(
        "--fronts", default="risultati/addestramento/genetico/pruning/test",
        help="Fronti usati soltanto per delimitare il supporto delle regole",
    )
    return result


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    artifact = run(args.ppo0, args.ppo10, args.output_dir, args.fronts)
    print(f"Drift TSK2: {len(artifact['rules'])} regole | output={args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
