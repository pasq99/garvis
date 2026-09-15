"""Publication-ready plots from frozen analysis artifacts."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Sequence

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "garvis-matplotlib"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from interpretability.fuzzy_common import FEATURE_NAMES, TERM_NAMES


MODEL_LABELS = {
    "mamdani_fixed": "Mamdani fixed",
    "mamdani_adaptive": "Mamdani adaptive",
    "tsk0_fixed": "TSK0 fixed",
    "tsk0_adaptive": "TSK0 adaptive",
    "tsk1_fixed": "TSK1 fixed",
    "tsk2_fixed": "TSK2 fixed",
    "decision_tree": "Decision tree",
    "ebm": "EBM",
    "symbolic": "Symbolic",
}


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _cycle(label: str) -> int:
    return int(label[3:])


def _save(fig: plt.Figure, output: Path, name: str, caption: str | None = None) -> None:
    targets = (output / f"{name}.png", output / f"{name}.pdf")
    if any(path.exists() for path in targets):
        raise FileExistsError(f"Grafico gia esistente: {name}")
    fig.tight_layout()
    fig.savefig(
        targets[0], dpi=300, bbox_inches="tight",
        metadata={"Title": name, "Description": caption or ""},
    )
    fig.savefig(
        targets[1], bbox_inches="tight",
        metadata={"Title": name, "Subject": caption or ""},
    )
    plt.close(fig)


def _line_by_model(rows: Sequence[dict[str, str]], field: str, ylabel: str, output: Path, name: str) -> None:
    fig, axis = plt.subplots(figsize=(7.2, 4.2))
    models = sorted({row["model_type"] for row in rows})
    for model_type in models:
        selected = sorted(
            (row for row in rows if row["model_type"] == model_type),
            key=lambda row: _cycle(row["ppo_version"]),
        )
        if selected:
            axis.plot(
                [_cycle(row["ppo_version"]) for row in selected],
                [float(row[field]) for row in selected], marker="o", linewidth=1.5,
                label=MODEL_LABELS.get(model_type, model_type),
            )
    axis.set(xlabel="PPO fine-tuning cycle", ylabel=ylabel, xticks=range(11))
    axis.set_title(name.replace("_", " ").title())
    axis.grid(alpha=.25)
    axis.legend(ncol=2, fontsize=8)
    _save(fig, output, name)


def _semantic_drift(run_dir: Path, output: Path) -> dict[str, dict[int, float]]:
    series: dict[str, dict[int, float]] = {}
    fig, axis = plt.subplots(figsize=(7.2, 4.2))
    for family in ("mamdani_adaptive", "tsk0_adaptive"):
        path = run_dir / "tables" / f"{family}_drift" / "fuzzy_drift.json"
        if not path.is_file():
            continue
        comparisons = _read_json(path)["comparisons"]
        values = {_cycle(row["ppo_version"]): float(row["behavioral_weighted_drift"])
                  for row in comparisons}
        series[family] = values
        axis.plot(sorted(values), [values[index] for index in sorted(values)], marker="o",
                  label=MODEL_LABELS[family])
    if series:
        axis.set(xlabel="PPO fine-tuning cycle", ylabel="Coverage-weighted semantic drift",
                 xticks=range(11))
        axis.grid(alpha=.25)
        axis.legend()
    else:
        axis.text(.5, .5, "No adaptive fuzzy artifacts", ha="center", va="center")
        axis.axis("off")
    _save(fig, output, "03_semantic_drift_vs_cycle")
    return series


def _policy_drift(run_dir: Path, output: Path) -> dict[int, dict[str, float]]:
    artifact = _read_json(run_dir / "tables" / "policy_drift" / "policy_drift.json")
    rows = {0: {"top1_agreement": 1.0, "pairwise_agreement": 1.0,
                "mean_absolute_normalized_score_drift": 0.0}}
    for report in artifact["versus_baseline"]:
        rows[_cycle(report["to"])] = report["aggregate"]
    fig, axis = plt.subplots(figsize=(7.2, 4.2))
    cycles = sorted(rows)
    axis.plot(cycles, [rows[index]["top1_agreement"] for index in cycles], marker="o",
              label="Top-1 agreement")
    axis.plot(cycles, [rows[index]["pairwise_agreement"] for index in cycles], marker="s",
              label="Pairwise agreement")
    axis.set(xlabel="PPO fine-tuning cycle", ylabel="Agreement with PPO0", xticks=range(11),
             ylim=(-.02, 1.02))
    axis.grid(alpha=.25)
    axis.legend()
    _save(fig, output, "04_ppo0_agreement_vs_cycle")
    return rows


def _complexity(rows: Sequence[dict[str, str]], output: Path) -> None:
    fig, axis = plt.subplots(figsize=(7.2, 4.5))
    for model_type in sorted({row["model_type"] for row in rows}):
        selected = [row for row in rows if row["model_type"] == model_type]
        axis.scatter([float(row["complexity"]) for row in selected],
                     [float(row["pairwise"]) for row in selected], s=34,
                     label=MODEL_LABELS.get(model_type, model_type), alpha=.8)
    axis.set(xlabel="Surrogate complexity", ylabel="Final-test pairwise fidelity")
    axis.grid(alpha=.25)
    axis.legend(ncol=2, fontsize=8)
    _save(fig, output, "05_complexity_vs_fidelity")


def _antecedent_trajectories(run_dir: Path, output: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), sharex=True)
    found = False
    for family, linestyle in (("mamdani_adaptive", "-"), ("tsk0_adaptive", "--")):
        root = run_dir / "models" / family
        artifacts = []
        if root.is_dir():
            for folder in sorted(root.glob("ppo*"), key=lambda path: _cycle(path.name)):
                files = list(folder.glob("*.json"))
                if files:
                    artifacts.append((_cycle(folder.name), _read_json(files[0])))
        for feature_index, feature in enumerate(FEATURE_NAMES):
            for term in TERM_NAMES[feature_index]:
                values = [(cycle, model["antecedents"][feature]["terms"][term]["center"])
                          for cycle, model in artifacts]
                if values:
                    found = True
                    axes[feature_index].plot(*zip(*values), linestyle=linestyle, marker="o",
                                             label=f"{MODEL_LABELS[family]}: {term}")
            axes[feature_index].set_title(feature.replace("_", " "))
            axes[feature_index].set_xlabel("PPO cycle")
            axes[feature_index].grid(alpha=.25)
    axes[0].set_ylabel("Membership center")
    if found:
        handles, labels = axes[-1].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=7)
        fig.subplots_adjust(top=.78)
    else:
        axes[1].text(.5, .5, "No adaptive fuzzy artifacts", ha="center")
    _save(fig, output, "06_antecedent_center_trajectories")


def _rule_heatmap(run_dir: Path, output: Path) -> None:
    paths = [run_dir / "tables" / f"{family}_drift" / "rule_consequent_delta.csv"
             for family in ("mamdani_adaptive", "tsk0_adaptive")]
    path = next((candidate for candidate in paths if candidate.is_file()), None)
    fig, axis = plt.subplots(figsize=(8.2, 6.2))
    if path is None:
        axis.text(.5, .5, "No adaptive fuzzy artifacts", ha="center")
        axis.axis("off")
    else:
        rows = _rows(path)
        labels = [key for key in rows[0] if key != "rule"]
        matrix = np.asarray([[float(row[label]) for label in labels] for row in rows])
        image = axis.imshow(matrix, aspect="auto", cmap="magma")
        axis.set(xlabel="PPO version", ylabel="Rule index", xticks=range(len(labels)),
                 xticklabels=[label.upper() for label in labels])
        fig.colorbar(image, ax=axis, label="Absolute consequent drift from PPO0")
    _save(fig, output, "07_rule_drift_heatmap")


def _ebm_functions(run_dir: Path, output: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), sharex=True)
    colors = {"ppo0": "#1f77b4", "ppo5": "#ff7f0e", "ppo10": "#2ca02c"}
    found = False
    for label, color in colors.items():
        path = run_dir / "models" / "ebm" / label / "ebm.json"
        if not path.is_file():
            continue
        found = True
        functions = _read_json(path)["feature_functions"]
        for axis, (name, values) in zip(axes, functions.items()):
            axis.plot(values["x"], values["score"], color=color, label=label.upper())
            axis.set_title(name.replace("_scaled", "").replace("_", " "))
            axis.grid(alpha=.25)
    axes[0].set_ylabel("Centered EBM contribution")
    for axis in axes:
        axis.set_xlabel("Normalized feature")
    if found:
        axes[-1].legend()
    else:
        axes[1].text(.5, .5, "InterpretML unavailable", ha="center")
    _save(fig, output, "08_ebm_feature_functions")


def _text_comparison(run_dir: Path, output: Path, kind: str) -> None:
    if kind == "tree":
        paths = [run_dir / "models" / "decision_tree" / label / "rules.txt"
                 for label in ("ppo0", "ppo10")]
        texts = [path.read_text(encoding="utf-8") if path.is_file() else "Unavailable"
                 for path in paths]
        title, name = "Decision-tree rules", "09_tree_rules_ppo0_vs_ppo10"
    else:
        paths = [run_dir / "models" / "symbolic" / label / "symbolic.json"
                 for label in ("ppo0", "ppo10")]
        texts = [(_read_json(path)["formula"] if path.is_file() else "Unavailable")
                 for path in paths]
        title, name = "Symbolic equations", "10_symbolic_equations_ppo0_vs_ppo10"
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    for axis, label, content in zip(axes, ("PPO0", "PPO10"), texts):
        axis.set_title(label)
        axis.axis("off")
        lines = content.splitlines()
        shown = "\n".join(lines[:18]) + ("\n…" if len(lines) > 18 else "")
        axis.text(.01, .98, shown, va="top", family="monospace", fontsize=7, wrap=True)
    fig.suptitle(title)
    _save(fig, output, name)


def _drift_relationship(policy: dict[int, dict[str, float]], semantic: dict[str, dict[int, float]], output: Path) -> None:
    fig, axis = plt.subplots(figsize=(6.2, 4.5))
    for family, values in semantic.items():
        cycles = sorted(set(values) & set(policy) - {0})
        if cycles:
            x = [policy[index]["mean_absolute_normalized_score_drift"] for index in cycles]
            y = [values[index] for index in cycles]
            axis.plot(x, y, marker="o", label=MODEL_LABELS[family])
            for a, b, cycle in zip(x, y, cycles):
                axis.annotate(str(cycle), (a, b), fontsize=7)
    axis.set(xlabel="PPO decision drift (mean absolute normalized score)",
             ylabel="Coverage-weighted fuzzy semantic drift")
    axis.grid(alpha=.25)
    if semantic:
        axis.legend()
    _save(fig, output, "11_policy_vs_fuzzy_semantic_drift")


def generate(run_directory: str | Path) -> list[str]:
    run_dir = Path(run_directory)
    output = run_dir / "plots"
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 120})
    rows = _rows(run_dir / "tables" / "final_comparison.csv")
    _line_by_model(rows, "top1", "Final-test top-1 fidelity", output,
                   "01_fidelity_vs_cycle")
    _line_by_model(rows, "pairwise", "Final-test pairwise fidelity", output,
                   "02_pairwise_fidelity_vs_cycle")
    semantic = _semantic_drift(run_dir, output)
    policy = _policy_drift(run_dir, output)
    _complexity(rows, output)
    _antecedent_trajectories(run_dir, output)
    _rule_heatmap(run_dir, output)
    _ebm_functions(run_dir, output)
    _text_comparison(run_dir, output, "tree")
    _text_comparison(run_dir, output, "symbolic")
    _drift_relationship(policy, semantic, output)
    return sorted(path.name for path in output.glob("*.png"))


def _fuzzy_line(
    rows: Sequence[dict[str, str]], field: str, ylabel: str, output: Path,
    name: str, caption: str,
) -> None:
    fig, axis = plt.subplots(figsize=(7.2, 4.2))
    for model_type in ("mamdani_adaptive", "tsk0_fixed", "tsk1_fixed", "tsk2_fixed"):
        selected = sorted(
            (row for row in rows if row["model_type"] == model_type),
            key=lambda row: _cycle(row["ppo_version"]),
        )
        axis.plot(
            [_cycle(row["ppo_version"]) for row in selected],
            [float(row[field]) for row in selected], marker="o", linewidth=1.6,
            label=MODEL_LABELS[model_type],
        )
    axis.set(xlabel="PPO fine-tuning cycle", ylabel=ylabel, xticks=range(11))
    axis.set_title(name.replace("_", " ").title())
    axis.grid(alpha=.25)
    axis.legend(ncol=2, fontsize=8)
    _save(fig, output, name, caption)


def _single_policy_drift(
    artifact: dict[str, Any], field: str, ylabel: str, output: Path,
    name: str, caption: str,
) -> None:
    values = {0: 1.0}
    values.update({_cycle(row["to"]): float(row["aggregate"][field])
                   for row in artifact["versus_baseline"]})
    fig, axis = plt.subplots(figsize=(7.2, 4.2))
    cycles = sorted(values)
    axis.plot(
        cycles, [values[cycle] for cycle in cycles], marker="o", linewidth=1.8,
        label=ylabel,
    )
    axis.set(
        xlabel="PPO fine-tuning cycle", ylabel=ylabel, xticks=range(11), ylim=(-.02, 1.02),
    )
    axis.set_title(name.replace("_", " ").title())
    axis.grid(alpha=.25)
    axis.legend()
    _save(fig, output, name, caption)


def _drift_artifact(run_dir: Path, family: str) -> dict[str, Any]:
    return _read_json(run_dir / "tables" / "drift" / family / "fuzzy_drift.json")


def _drift_lines(
    comparisons: Sequence[dict[str, Any]], fields: Sequence[tuple[str, str]], ylabel: str,
    output: Path, name: str, caption: str,
) -> None:
    fig, axis = plt.subplots(figsize=(7.2, 4.2))
    cycles = [_cycle(item["ppo_version"]) for item in comparisons]
    for field, label in fields:
        axis.plot(cycles, [float(item[field]) for item in comparisons], marker="o", label=label)
    axis.set(xlabel="PPO fine-tuning cycle", ylabel=ylabel, xticks=range(11))
    axis.set_title(name.replace("_", " ").title())
    axis.grid(alpha=.25)
    axis.legend()
    _save(fig, output, name, caption)


def _capacity_selected(rows: Sequence[dict[str, str]], output: Path) -> None:
    fig, axis = plt.subplots(figsize=(7.2, 4.5))
    markers = {0: "o", 5: "s", 10: "^"}
    for cycle, marker in markers.items():
        selected = sorted(
            (row for row in rows if _cycle(row["ppo_version"]) == cycle),
            key=lambda row: float(row["trainable_parameters"]),
        )
        if not selected:
            continue
        axis.plot(
            [float(row["trainable_parameters"]) for row in selected],
            [float(row["pairwise"]) for row in selected], marker=marker,
            linewidth=1.2, label=f"PPO{cycle}",
        )
        for row in selected:
            axis.annotate(
                MODEL_LABELS[row["model_type"]].replace(" fixed", "").replace(" adaptive", ""),
                (float(row["trainable_parameters"]), float(row["pairwise"])),
                xytext=(3, 3), textcoords="offset points", fontsize=7,
            )
    axis.set(xlabel="Trainable parameters", ylabel="Final-test pairwise fidelity")
    axis.set_title("Capacity versus fidelity")
    axis.grid(alpha=.25)
    axis.legend()
    _save(
        fig, output, "capacity_vs_fidelity",
        "Final-test pairwise fidelity versus trainable parameter count for PPO0, PPO5 and PPO10.",
    )


def _rule_heatmap_fuzzy(
    comparisons: Sequence[dict[str, Any]], value: str, title: str,
    output: Path, name: str, caption: str,
) -> None:
    matrix = np.asarray([
        [
            detail["absolute_delta"]["consequent"] if value == "consequent"
            else detail["parameter_rms"]
            for detail in comparison["rule_details"]
        ]
        for comparison in comparisons
    ]).T
    fig, axis = plt.subplots(figsize=(8.2, 6.2))
    image = axis.imshow(matrix, aspect="auto", cmap="magma")
    axis.set(
        title=title, xlabel="PPO version", ylabel="Rule index",
        xticks=range(len(comparisons)),
        xticklabels=[item["ppo_version"].upper() for item in comparisons],
    )
    fig.colorbar(image, ax=axis, label="Drift from PPO0")
    _save(fig, output, name, caption)


def _coverage_weighted_rules(
    drifts: dict[str, dict[str, Any]], output: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    for axis, family in zip(axes.flat, ("mamdani_adaptive", "tsk0_fixed", "tsk1_fixed", "tsk2_fixed")):
        comparison = drifts[family]["comparisons"][-1]
        active = sorted(
            (rule for rule in comparison["rule_details"] if rule["active"]),
            key=lambda rule: rule["coverage_weighted_drift"], reverse=True,
        )[:10]
        active.reverse()
        axis.barh(
            [str(rule["index"]) for rule in active],
            [rule["coverage_weighted_drift"] for rule in active],
            label="Active rules",
        )
        axis.set(title=MODEL_LABELS[family], xlabel="Coverage × mean parameter drift", ylabel="Rule")
        axis.grid(axis="x", alpha=.25)
        axis.legend(fontsize=7)
    fig.suptitle("Coverage-weighted rule drift")
    _save(
        fig, output, "coverage_weighted_rule_drift",
        "Ten active rules per surrogate with the largest final-test-coverage-weighted parameter drift from PPO0.",
    )


def _fidelity_complexity(rows: Sequence[dict[str, str]], output: Path) -> None:
    fig, axis = plt.subplots(figsize=(7.2, 4.5))
    for family in ("mamdani_adaptive", "tsk0_fixed", "tsk1_fixed", "tsk2_fixed"):
        selected = [row for row in rows if row["model_type"] == family]
        x = float(selected[0]["trainable_parameters"])
        y = np.asarray([float(row["pairwise"]) for row in selected])
        axis.errorbar(x, y.mean(), yerr=y.std(), marker="o", capsize=4, label=MODEL_LABELS[family])
    axis.set(xlabel="Trainable parameters", ylabel="Mean final-test pairwise fidelity")
    axis.set_title("Fidelity versus complexity")
    axis.grid(alpha=.25)
    axis.legend()
    _save(
        fig, output, "fidelity_vs_complexity",
        "Mean and standard deviation across PPO cycles of final-test pairwise fidelity versus trainable parameters.",
    )


def generate_fuzzy_explainability(run_directory: str | Path) -> list[str]:
    """Generate the focused fuzzy figures without reading training data."""
    run_dir = Path(run_directory)
    output = run_dir / "plots"
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
        "figure.dpi": 120, "savefig.facecolor": "white",
    })
    rows = _rows(run_dir / "tables" / "fuzzy_capacity_ablation.csv")
    policy = _read_json(run_dir / "tables" / "policy_drift" / "policy_drift.json")
    drifts = {family: _drift_artifact(run_dir, family) for family in (
        "mamdani_adaptive", "tsk0_fixed", "tsk1_fixed", "tsk2_fixed",
    )}
    captions = {
        "policy_drift_top1": "Top-1 agreement between PPO0 and each HITL fine-tuning cycle on identical final-test fronts.",
        "policy_drift_pairwise": "Pairwise ranking agreement between PPO0 and each HITL fine-tuning cycle on identical final-test routes.",
        "surrogate_top1_by_cycle": "Final-test top-1 fidelity of the four fuzzy surrogates across PPO cycles.",
        "surrogate_pairwise_by_cycle": "Final-test pairwise fidelity of the four fuzzy surrogates across PPO cycles.",
        "mamdani_semantic_drift": "Mamdani antecedent, consequent and coverage-weighted structural drift relative to PPO0.",
        "tsk_consequent_drift_by_cycle": "Cross-model-comparable mean absolute parameter drift relative to PPO0; each parameter receives equal weight.",
        "tsk1_feature_drift": "Final-test-coverage-weighted absolute drift of TSK1 local linear coefficients relative to PPO0.",
        "tsk2_component_drift": "Final-test-coverage-weighted TSK2 drift separated into linear, quadratic and interaction coefficients.",
        "tsk2_feature_drift": "Final-test-coverage-weighted TSK2 drift grouped by involved feature.",
        "rule_drift_heatmap_mamdani": "Per-rule absolute Mamdani consequent drift relative to PPO0.",
        "rule_drift_heatmap_tsk1": "Per-rule RMS drift of the four TSK1 consequent coefficients relative to PPO0.",
        "rule_drift_heatmap_tsk2": "Per-rule RMS drift of the ten TSK2 consequent coefficients relative to PPO0.",
    }
    _single_policy_drift(
        policy, "top1_agreement", "Top-1 agreement with PPO0", output,
        "policy_drift_top1", captions["policy_drift_top1"],
    )
    _single_policy_drift(
        policy, "pairwise_agreement", "Pairwise agreement with PPO0", output,
        "policy_drift_pairwise", captions["policy_drift_pairwise"],
    )
    _fuzzy_line(
        rows, "top1", "Final-test top-1 fidelity", output,
        "surrogate_top1_by_cycle", captions["surrogate_top1_by_cycle"],
    )
    _fuzzy_line(
        rows, "pairwise", "Final-test pairwise fidelity", output,
        "surrogate_pairwise_by_cycle", captions["surrogate_pairwise_by_cycle"],
    )
    _capacity_selected(rows, output)
    mamdani = drifts["mamdani_adaptive"]["comparisons"]
    _drift_lines(mamdani, (
        ("antecedent_center_drift", "Antecedent centers"),
        ("antecedent_width_drift", "Antecedent widths"),
        ("consequent_drift", "Consequents"),
        ("behavioral_weighted_drift", "Behavioral weighted"),
    ), "Mean absolute drift", output, "mamdani_semantic_drift", captions["mamdani_semantic_drift"])

    fig, axis = plt.subplots(figsize=(7.2, 4.2))
    for family in ("tsk0_fixed", "tsk1_fixed", "tsk2_fixed"):
        comparisons = drifts[family]["comparisons"]
        axis.plot(
            [_cycle(item["ppo_version"]) for item in comparisons],
            [item["mean_abs_parameter_drift"] for item in comparisons], marker="o",
            label=MODEL_LABELS[family],
        )
    axis.set(xlabel="PPO fine-tuning cycle", ylabel="Mean absolute parameter drift", xticks=range(11))
    axis.set_title("TSK consequent drift")
    axis.grid(alpha=.25)
    axis.legend()
    _save(fig, output, "tsk_consequent_drift_by_cycle", captions["tsk_consequent_drift_by_cycle"])

    _drift_lines(drifts["tsk1_fixed"]["comparisons"], (
        ("weighted_drift_x1", "path_ratio"),
        ("weighted_drift_x2", "horizontal target error"),
        ("weighted_drift_x3", "final bearing error"),
    ), "Coverage-weighted coefficient drift", output, "tsk1_feature_drift", captions["tsk1_feature_drift"])
    _drift_lines(drifts["tsk2_fixed"]["comparisons"], (
        ("weighted_linear_drift", "Linear"),
        ("weighted_quadratic_drift", "Quadratic"),
        ("weighted_interactions_drift", "Interactions"),
    ), "Coverage-weighted coefficient drift", output, "tsk2_component_drift", captions["tsk2_component_drift"])
    _drift_lines(drifts["tsk2_fixed"]["comparisons"], (
        ("weighted_feature_drift_x1", "path_ratio"),
        ("weighted_feature_drift_x2", "horizontal target error"),
        ("weighted_feature_drift_x3", "final bearing error"),
    ), "Coverage-weighted feature drift", output, "tsk2_feature_drift", captions["tsk2_feature_drift"])
    _rule_heatmap_fuzzy(
        mamdani, "consequent", "Mamdani rule drift", output,
        "rule_drift_heatmap_mamdani", captions["rule_drift_heatmap_mamdani"],
    )
    _rule_heatmap_fuzzy(
        drifts["tsk1_fixed"]["comparisons"], "rms", "TSK1 rule drift", output,
        "rule_drift_heatmap_tsk1", captions["rule_drift_heatmap_tsk1"],
    )
    _rule_heatmap_fuzzy(
        drifts["tsk2_fixed"]["comparisons"], "rms", "TSK2 rule drift", output,
        "rule_drift_heatmap_tsk2", captions["rule_drift_heatmap_tsk2"],
    )
    _coverage_weighted_rules(drifts, output)
    _fidelity_complexity(rows, output)
    captions.update({
        "capacity_vs_fidelity": "Final-test pairwise fidelity versus trainable parameter count for PPO0, PPO5 and PPO10.",
        "coverage_weighted_rule_drift": "Largest active-rule parameter drifts weighted by common final-test coverage.",
        "fidelity_vs_complexity": "Mean final-test pairwise fidelity across cycles versus trainable parameter count.",
    })
    with (output / "figure_metadata.json").open("x", encoding="utf-8") as handle:
        json.dump(captions, handle, indent=2, ensure_ascii=False)
    return sorted(path.name for path in output.glob("*.png"))


def _pilot_lambda_line(
    rows: Sequence[dict[str, str]], field: str, ylabel: str, output: Path,
    name: str, caption: str,
) -> None:
    fig, axis = plt.subplots(figsize=(7.2, 4.2))
    for label, marker in (("ppo0", "o"), ("ppo5", "s"), ("ppo10", "^")):
        selected = sorted(
            (row for row in rows if row["ppo_version"] == label),
            key=lambda row: float(row["lambda_reg"]),
        )
        axis.plot(
            [float(row["lambda_reg"]) for row in selected],
            [float(row[field]) for row in selected], marker=marker, label=label.upper(),
        )
    ticks = sorted({float(row["lambda_reg"]) for row in rows})
    axis.set(
        title=name.replace("_", " ").upper().replace("LAMBDA", r"$\lambda$"),
        xlabel=r"Regularization $\lambda_{reg}$", ylabel=ylabel, xticks=ticks,
    )
    axis.tick_params(axis="x", labelrotation=35)
    axis.grid(alpha=.25)
    axis.legend()
    _save(fig, output, name, caption)


def _pilot_component_magnitude(
    rows: Sequence[dict[str, str]], output: Path, caption: str,
) -> None:
    fig, axis = plt.subplots(figsize=(7.2, 4.2))
    lambdas = sorted({float(row["lambda_reg"]) for row in rows})
    for field, label, marker in (
        ("linear_mean_abs", "Linear", "o"),
        ("quadratic_mean_abs", "Quadratic", "s"),
        ("interaction_mean_abs", "Interactions", "^"),
    ):
        values = [
            np.mean([float(row[field]) for row in rows if float(row["lambda_reg"]) == value])
            for value in lambdas
        ]
        axis.plot(lambdas, values, marker=marker, label=label)
    axis.set(
        title="TSK2 component magnitude", xlabel=r"Regularization $\lambda_{reg}$",
        ylabel="Mean absolute coefficient", xticks=lambdas,
    )
    axis.tick_params(axis="x", labelrotation=35)
    axis.grid(alpha=.25)
    axis.legend()
    _save(fig, output, "tsk2_component_magnitude_vs_lambda", caption)


def _pilot_selection_summary(
    rows: Sequence[dict[str, str]], output: Path, caption: str,
) -> None:
    fig, axis = plt.subplots(figsize=(6.8, 4.2))
    models = ("tsk1_fixed", "tsk2_fixed")
    positions = np.arange(len(models), dtype=float)
    offsets = {"ppo0": -.18, "ppo5": -.06, "ppo10": .06, "global": .18}
    markers = {"ppo0": "o", "ppo5": "s", "ppo10": "^", "global": "D"}
    for label in ("ppo0", "ppo5", "ppo10", "global"):
        values = []
        for model in models:
            match = next(row for row in rows if row["model_type"] == model and (
                row["selection_scope"] == "global" if label == "global"
                else row["selection_scope"] == "per_ppo" and row["ppo_version"] == label
            ))
            values.append(float(match["selected_lambda"]))
        axis.scatter(
            positions + offsets[label], values, marker=markers[label], s=50,
            label=label.upper(),
        )
    axis.set(
        title="Selected regularization", xlabel="Surrogate", ylabel=r"Selected $\lambda_{reg}$",
        xticks=positions, xticklabels=("TSK1", "TSK2"),
    )
    axis.grid(axis="y", alpha=.25)
    axis.legend(ncol=2)
    _save(fig, output, "selected_lambda_summary", caption)


def generate_tsk_regularization_pilot(run_directory: str | Path) -> list[str]:
    """Generate validation-only TSK regularization pilot figures."""
    run_dir = Path(run_directory)
    output = run_dir / "plots"
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
        "figure.dpi": 120, "savefig.facecolor": "white",
    })
    tsk1 = _rows(run_dir / "tables" / "tsk1_lambda_sweep.csv")
    tsk2 = _rows(run_dir / "tables" / "tsk2_lambda_sweep.csv")
    selection = _rows(run_dir / "tables" / "tsk_regularization_selection.csv")
    captions = {
        "tsk1_lambda_vs_pairwise": "TSK1 validation pairwise fidelity over regularization strength for PPO0, PPO5 and PPO10.",
        "tsk1_lambda_vs_top1": "TSK1 validation top-1 fidelity over regularization strength for PPO0, PPO5 and PPO10.",
        "tsk1_lambda_vs_regret": "TSK1 validation normalized regret over regularization strength for PPO0, PPO5 and PPO10.",
        "tsk2_lambda_vs_pairwise": "TSK2 validation pairwise fidelity over regularization strength for PPO0, PPO5 and PPO10.",
        "tsk2_lambda_vs_top1": "TSK2 validation top-1 fidelity over regularization strength for PPO0, PPO5 and PPO10.",
        "tsk2_lambda_vs_regret": "TSK2 validation normalized regret over regularization strength for PPO0, PPO5 and PPO10.",
        "tsk1_lambda_vs_coefficient_norm": "Mean TSK1 non-intercept coefficient RMS across restarts, computed without final-test data.",
        "tsk2_lambda_vs_coefficient_norm": "Mean TSK2 non-intercept coefficient RMS across restarts, computed without final-test data.",
        "tsk2_component_magnitude_vs_lambda": "Mean absolute TSK2 linear, quadratic and interaction coefficients averaged over the three pilot PPOs.",
        "selected_lambda_summary": "Per-PPO and global validation-only regularization selections for TSK1 and TSK2.",
    }
    for model, rows in (("tsk1", tsk1), ("tsk2", tsk2)):
        for suffix, field, ylabel in (
            ("pairwise", "validation_pairwise", "Validation pairwise fidelity"),
            ("top1", "validation_top1", "Validation top-1 fidelity"),
            ("regret", "validation_regret", "Validation normalized regret"),
        ):
            name = f"{model}_lambda_vs_{suffix}"
            _pilot_lambda_line(rows, field, ylabel, output, name, captions[name])
        name = f"{model}_lambda_vs_coefficient_norm"
        _pilot_lambda_line(
            rows, "coefficient_norm_mean", "Coefficient RMS across restarts",
            output, name, captions[name],
        )
    _pilot_component_magnitude(tsk2, output, captions["tsk2_component_magnitude_vs_lambda"])
    _pilot_selection_summary(selection, output, captions["selected_lambda_summary"])
    with (output / "pilot_figure_metadata.json").open("x", encoding="utf-8") as handle:
        json.dump(captions, handle, indent=2, ensure_ascii=False)
    return sorted(path.name for path in output.glob("*.png"))


def _top_region_line(
    rows: Sequence[dict[str, str]], model: str, fields: Sequence[tuple[str, str]],
    ylabel: str, output: Path, name: str, caption: str,
) -> None:
    fig, axis = plt.subplots(figsize=(7.2, 4.2))
    selected = sorted((row for row in rows if row["model_type"] == model),
                      key=lambda row: _cycle(row["ppo_version"]))
    for field, label in fields:
        axis.plot([_cycle(row["ppo_version"]) for row in selected],
                  [float(row[field]) for row in selected], marker="o", label=label)
    axis.set(title=name.replace("_", " ").title(), xlabel="PPO fine-tuning cycle",
             ylabel=ylabel, xticks=range(11), ylim=(-.02, 1.02))
    axis.grid(alpha=.25)
    axis.legend()
    _save(fig, output, name, caption)


def _margin_panels(
    rows: Sequence[dict[str, str]], field: str, output: Path, name: str, caption: str,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.7), sharey=True)
    for axis, ppo in zip(axes, ("ppo0", "ppo5", "ppo10")):
        for model, marker in (("mamdani_adaptive", "o"), ("tsk1_fixed", "s")):
            selected = [row for row in rows if row["ppo_version"] == ppo
                        and row["model_type"] == model]
            x = [int(row["bin"][1:]) for row in selected]
            y = [float(row[field]) if row.get(field, "") != "" else np.nan for row in selected]
            axis.plot(x, y,
                      marker=marker, label=MODEL_LABELS[model])
        n_bins = max((int(row["bin"][1:]) for row in rows if row["ppo_version"] == ppo), default=0)
        axis.set(title=ppo.upper(), xlabel="Margin bin", xticks=range(1, n_bins + 1))
        axis.grid(alpha=.25)
    axes[0].set_ylabel("Top-1 fidelity")
    axes[-1].legend(fontsize=8)
    fig.suptitle(name.replace("_", " ").title())
    _save(fig, output, name, caption)


def generate_top_region_analysis(run_directory: str | Path) -> list[str]:
    """Generate post-hoc top-region figures from frozen-analysis tables."""
    run_dir, output = Path(run_directory), Path(run_directory) / "plots"
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
        "figure.dpi": 120, "savefig.facecolor": "white",
    })
    topk = _rows(run_dir / "tables" / "topk_fidelity.csv")
    pairwise = _rows(run_dir / "tables" / "pairwise_topk.csv")
    quantiles = _rows(run_dir / "tables" / "margin_quantile_analysis.csv")
    fixed = _rows(run_dir / "tables" / "margin_fixed_bins.csv")
    ambiguity = _rows(run_dir / "tables" / "top_region_ambiguity.csv")
    severity = _rows(run_dir / "tables" / "top1_error_severity.csv")
    longitudinal = _rows(run_dir / "tables" / "longitudinal_top_region.csv")
    captions: dict[str, str] = {}
    for model, short in (("mamdani_adaptive", "mamdani"), ("tsk1_fixed", "tsk1")):
        name = f"topk_containment_by_cycle_{short}"
        captions[name] = f"PPO top-1 containment in {MODEL_LABELS[model]} top-k; k_eff=min(k, front size)."
        _top_region_line(topk, model, tuple((f"top{k}_containment", f"Top-{k}")
                                           for k in (1, 2, 3, 5)),
                         "Containment fidelity", output, name, captions[name])
        name = f"pairwise_topk_by_cycle_{short}"
        captions[name] = f"Global versus PPO-defined top-region pairwise fidelity for {MODEL_LABELS[model]}."
        _top_region_line(pairwise, model, (
            ("global_pairwise", "Global"), ("pairwise_top10", "Top-10"),
            ("pairwise_top5", "Top-5"), ("pairwise_top3", "Top-3"),
        ), "Pairwise fidelity", output, name, captions[name])

    for rows, name in ((quantiles, "top1_vs_margin_quantiles"),
                       (fixed, "top1_vs_margin_fixed_bins")):
        captions[name] = "Top-1 fidelity by predefined PPO normalized-margin bins for the two primary surrogates."
        _margin_panels(rows, "top1_fidelity", output, name, captions[name])

    margins: dict[int, list[float]] = {cycle: [] for cycle in range(11)}
    with (run_dir / "tables" / "per_front_top_region.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["model_type"] == "mamdani_adaptive" and row["margin_norm"] is not None:
                margins[_cycle(row["ppo_version"])].append(float(row["margin_norm"]))
    name = "margin_distribution_by_cycle"
    captions[name] = "Distribution of PPO normalized top-two margins; singleton fronts are excluded."
    fig, axis = plt.subplots(figsize=(7.4, 4.2))
    axis.boxplot([margins[cycle] for cycle in range(11)], positions=range(11), showfliers=False)
    axis.set(title="PPO top-two margin distribution", xlabel="PPO fine-tuning cycle",
             ylabel="Normalized PPO margin", xticks=range(11))
    axis.grid(axis="y", alpha=.25)
    _save(fig, output, name, captions[name])

    name = "ambiguity_by_cycle"
    captions[name] = "Mean number of routes within 5% of the PPO top score; model lines overlap by construction."
    fig, axis = plt.subplots(figsize=(7.2, 4.2))
    for model in ("mamdani_adaptive", "tsk1_fixed"):
        selected = sorted((row for row in ambiguity if row["model_type"] == model),
                          key=lambda row: _cycle(row["ppo_version"]))
        axis.plot(range(11), [float(row["mean_n_close_5pct"]) for row in selected], marker="o",
                  label=MODEL_LABELS[model])
    axis.set(title="Top-region ambiguity by cycle", xlabel="PPO fine-tuning cycle",
             ylabel="Mean n_close(5%)", xticks=range(11))
    axis.grid(alpha=.25)
    axis.legend()
    _save(fig, output, name, captions[name])

    name = "top1_error_selected_rank"
    captions[name] = "PPO-rank distribution of surrogate-selected routes conditional on Top-1 error."
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.8), sharey=True)
    fields = (("error_selected_rank2_fraction", "2"), ("error_selected_rank3_fraction", "3"),
              ("error_selected_rank4_fraction", "4"), ("error_selected_rank5_fraction", "5"),
              ("error_selected_rank_gt5_fraction", ">5"))
    for axis, ppo in zip(axes, ("ppo0", "ppo5", "ppo10")):
        bottom = np.zeros(2)
        selected = [next(row for row in severity if row["ppo_version"] == ppo
                         and row["model_type"] == model)
                    for model in ("mamdani_adaptive", "tsk1_fixed")]
        for field, label in fields:
            values = np.asarray([float(row[field]) for row in selected])
            axis.bar((0, 1), values, bottom=bottom, label=label)
            bottom += values
        axis.set(title=ppo.upper(), xticks=(0, 1), xticklabels=("Mamdani", "TSK1"), xlabel="Surrogate")
    axes[0].set_ylabel("Fraction of Top-1 errors")
    axes[-1].legend(title="PPO rank", fontsize=8)
    fig.suptitle("Selected PPO rank when Top-1 is wrong")
    _save(fig, output, name, captions[name])

    name = "error_score_loss_by_cycle"
    captions[name] = "Mean normalized PPO score loss conditional on surrogate Top-1 error."
    fig, axis = plt.subplots(figsize=(7.2, 4.2))
    for model in ("mamdani_adaptive", "tsk1_fixed"):
        selected = sorted((row for row in severity if row["model_type"] == model),
                          key=lambda row: _cycle(row["ppo_version"]))
        axis.plot(range(11), [float(row["mean_normalized_score_loss"]) for row in selected],
                  marker="o", label=MODEL_LABELS[model])
    axis.set(title="Top-1 error score loss", xlabel="PPO fine-tuning cycle",
             ylabel="Mean normalized PPO score loss", xticks=range(11))
    axis.grid(alpha=.25)
    axis.legend()
    _save(fig, output, name, captions[name])

    name = "pairwise_global_vs_top3"
    captions[name] = "Global and PPO-top-3 pairwise fidelity for the two primary frozen surrogates."
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8), sharey=True)
    for axis, model in zip(axes, ("mamdani_adaptive", "tsk1_fixed")):
        selected = sorted((row for row in pairwise if row["model_type"] == model),
                          key=lambda row: _cycle(row["ppo_version"]))
        for field, label in (("global_pairwise", "Global"), ("pairwise_top3", "Top-3")):
            axis.plot(range(11), [float(row[field]) for row in selected], marker="o", label=label)
        axis.set(title=MODEL_LABELS[model], xlabel="PPO cycle", xticks=range(11))
        axis.grid(alpha=.25)
    axes[0].set_ylabel("Pairwise fidelity")
    axes[-1].legend()
    fig.suptitle("Global versus top-region pairwise fidelity")
    _save(fig, output, name, captions[name])

    name = "local_explainability_summary"
    captions[name] = "Primary-surrogate local metrics for PPO0, PPO5 and PPO10; score loss is conditional on error."
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9), sharey=True)
    fields = (("global_top1", "Top-1"), ("top3_containment", "Top-3"),
              ("global_pairwise", "Global pair"), ("pairwise_top3", "Top-3 pair"),
              ("mean_normalized_score_loss_when_wrong", "Error loss"))
    for axis, ppo in zip(axes, ("ppo0", "ppo5", "ppo10")):
        x = np.arange(len(fields)); width = .36
        for offset, model in ((-.5, "mamdani_adaptive"), (.5, "tsk1_fixed")):
            row = next(item for item in longitudinal if item["ppo_version"] == ppo
                       and item["model_type"] == model)
            axis.bar(x + offset * width, [float(row[field]) for field, _ in fields], width,
                     label=MODEL_LABELS[model])
        axis.set(title=ppo.upper(), xticks=x, xticklabels=[label for _, label in fields], ylim=(0, 1))
        axis.tick_params(axis="x", labelrotation=55)
    axes[0].set_ylabel("Metric value")
    axes[-1].legend(fontsize=8)
    fig.suptitle("Local explainability summary")
    _save(fig, output, name, captions[name])

    with (output / "top_region_figure_metadata.json").open("x", encoding="utf-8") as handle:
        json.dump(captions, handle, indent=2, ensure_ascii=False)
    return sorted(path.name for path in output.glob("*.png"))
