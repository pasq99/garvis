"""Readable consequent and weight drift between two linguistic Mamdani artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from distillation.mamdani_linguistic import OUTPUT_NAMES
from distillation.plots import _save, plt


def _load(path: str | Path) -> dict[str, Any]:
    artifact = json.loads(Path(path).read_text(encoding="utf-8"))
    if artifact.get("model_type") != "mamdani_linguistic_fixed_antecedents":
        raise ValueError(f"Non e un artefatto Mamdani linguistic: {path}")
    return artifact


def _same_rules(left: dict[str, Any], right: dict[str, Any]) -> None:
    if left.get("basis_signature") != right.get("basis_signature"):
        raise ValueError("I due Mamdani non condividono la stessa base linguistica")
    keys = lambda artifact: [
        (rule["id"], rule["name"], tuple(rule["antecedents"])) for rule in artifact["rules"]
    ]
    if keys(left) != keys(right):
        raise ValueError("Le regole Mamdani non sono allineate")


def run(ppo0_path: str | Path, ppo10_path: str | Path, output_dir: str | Path) -> dict[str, Any]:
    ppo0, ppo10 = _load(ppo0_path), _load(ppo10_path)
    _same_rules(ppo0, ppo10)
    rules0, rules10 = ppo0["rules"], ppo10["rules"]
    consequence0 = np.asarray([OUTPUT_NAMES.index(rule["consequent"]) for rule in rules0])
    consequence10 = np.asarray([OUTPUT_NAMES.index(rule["consequent"]) for rule in rules10])
    weight0 = np.asarray([rule["weight"] for rule in rules0], dtype=np.float64)
    weight10 = np.asarray([rule["weight"] for rule in rules10], dtype=np.float64)
    rows = [f"{rule['id']} — {rule['name']}" for rule in rules0]
    y = np.arange(len(rows))

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    fig, axes = plt.subplots(1, 2, figsize=(17, max(8.0, 0.48 * len(rows))), sharey=True)
    for index in range(len(rows)):
        axes[0].plot((consequence0[index], consequence10[index]), (index, index), color="0.72", zorder=1)
        axes[1].plot((weight0[index], weight10[index]), (index, index), color="0.72", zorder=1)
    axes[0].scatter(consequence0, y, label="PPO0", marker="o", zorder=2)
    axes[0].scatter(consequence10, y, label="PPO10", marker="x", zorder=3)
    axes[0].set(
        title="Consequent drift", xlabel="Linguistic consequent",
        xticks=range(len(OUTPUT_NAMES)), xticklabels=[name.replace("_", " ").title() for name in OUTPUT_NAMES],
        yticks=y, yticklabels=rows,
    )
    axes[1].scatter(weight0, y, label="PPO0", marker="o", zorder=2)
    axes[1].scatter(weight10, y, label="PPO10", marker="x", zorder=3)
    axes[1].set(title="Weight drift", xlabel="Rule weight", xlim=(0.05, 1.05))
    for axis in axes:
        axis.invert_yaxis()
        axis.grid(axis="x", alpha=0.25)
        axis.legend()
        axis.tick_params(axis="y", labelsize=7)
    axes[0].tick_params(axis="y", labelleft=True)
    axes[1].tick_params(axis="y", labelleft=False)
    _save(fig, output, "mamdani_rule_drift")

    artifact = {
        "model_type": "mamdani_linguistic_rule_drift",
        "from": str(Path(ppo0_path).resolve()),
        "to": str(Path(ppo10_path).resolve()),
        "basis_signature": ppo0["basis_signature"],
        "rules": [{
            "id": before["id"], "name": before["name"],
            "consequent_ppo0": before["consequent"],
            "consequent_ppo10": after["consequent"],
            "consequent_delta": int(consequence10[index] - consequence0[index]),
            "weight_ppo0": float(weight0[index]),
            "weight_ppo10": float(weight10[index]),
            "weight_delta": float(weight10[index] - weight0[index]),
        } for index, (before, after) in enumerate(zip(rules0, rules10))],
    }
    with (output / "mamdani_rule_drift.json").open("x", encoding="utf-8") as handle:
        json.dump(artifact, handle, indent=2, ensure_ascii=False, allow_nan=False)
    return artifact


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--ppo0", required=True, help="Artefatto JSON Mamdani di PPO0")
    result.add_argument("--ppo10", required=True, help="Artefatto JSON Mamdani di PPO10")
    result.add_argument("--output-dir", required=True)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    artifact = run(args.ppo0, args.ppo10, args.output_dir)
    print(f"Drift Mamdani: {len(artifact['rules'])} regole | output={args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
