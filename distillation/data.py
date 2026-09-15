"""Canonical Pareto-front loading and direct PPO route-score extraction."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Iterable, Sequence

import numpy as np

from hitl.scenarios import _direct_distance, _features, _metrics, is_conflicting
from recommender.policy_contract import MAX_PARETO_SIZE, PADDING_VALUE, ROUTE_FEATURES


FRONT_RE = re.compile(r"((?:exp_)?\d+)_pareto_front_(\d+)_pruned\.json$")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_files(paths: Sequence[Path], root: Path) -> str:
    """Hash both relative names and bytes, in deterministic path order."""
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def load_fronts(folder: str | Path) -> list[dict[str, Any]]:
    root = Path(folder)
    paths = sorted(root.glob("*_pareto_front_*_pruned.json"))
    if not paths:
        raise ValueError(f"Nessun fronte Pareto pruned in {root}")
    fronts: list[dict[str, Any]] = []
    for path in paths:
        match = FRONT_RE.fullmatch(path.name)
        if match is None:
            continue
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
            direct_distance = _direct_distance(document)
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            raise ValueError(f"Fronte non valido {path}: {exc}") from exc
        routes: list[dict[str, Any]] = []
        for source_idx, solution in enumerate(document.get("population") or []):
            try:
                metrics = _metrics(solution)
            except (TypeError, ValueError):
                continue
            conflicting = is_conflicting(solution)
            features = (
                np.ones(len(ROUTE_FEATURES), dtype=np.float32)
                if conflicting else _features(metrics, direct_distance)
            )
            source_solution_index = solution.get("source_solution_index")
            if source_solution_index is None:
                source_solution_index = solution.get("solution_index", source_idx)
            routes.append({
                "route_index": len(routes),
                "source_idx": source_idx,
                "source_solution_index": int(source_solution_index),
                "path_length": metrics[0],
                "horizontal_target_error_nm": metrics[1],
                "final_bearing_error_deg": metrics[2],
                "direct_distance": direct_distance,
                "policy_features": features,
                "conflicting": conflicting,
            })
        if not routes:
            raise ValueError(f"Fronte senza rotte valide: {path}")
        if len(routes) > MAX_PARETO_SIZE:
            raise ValueError(
                f"{path.name}: {len(routes)} rotte oltre la capacita {MAX_PARETO_SIZE}"
            )
        fronts.append({
            "filename": path.name,
            "front_id": path.stem,
            "group_id": match.group(1),
            "generation": int(match.group(2)),
            "path": path,
            "routes": routes,
        })
    if not fronts:
        raise ValueError(f"Nessun fronte canonico in {root}")
    return fronts


def group_ids(fronts: Sequence[dict[str, Any]]) -> set[str]:
    return {str(front["group_id"]) for front in fronts}


def assert_disjoint_groups(*partitions: Sequence[dict[str, Any]]) -> None:
    seen: set[str] = set()
    for partition in partitions:
        current = group_ids(partition)
        overlap = sorted(seen & current)
        if overlap:
            raise ValueError(f"Data leakage tra split: {', '.join(overlap[:10])}")
        seen.update(current)


def split_train_validation(
    fronts: Sequence[dict[str, Any]], validation_groups: Sequence[str] | None, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    available = sorted(group_ids(fronts))
    if len(available) < 2:
        raise ValueError("Servono almeno due group_id per train e validation")
    selected = set(map(str, validation_groups or ()))
    missing = sorted(selected - set(available))
    if missing:
        raise ValueError(
            f"Il model_contract contiene gruppi validation assenti: {', '.join(missing[:10])}"
        )
    if not selected:
        shuffled = np.random.default_rng(seed).permutation(available)
        selected = set(shuffled[:max(1, round(0.2 * len(available)))])
    train = [front for front in fronts if front["group_id"] not in selected]
    validation = [front for front in fronts if front["group_id"] in selected]
    if not train or not validation:
        raise ValueError("Split train/validation vuoto")
    assert_disjoint_groups(train, validation)
    return train, validation, sorted(selected)


def model_contract(model_path: str | Path) -> dict[str, Any]:
    path = Path(model_path)
    contract_path = path.parent / "model_contract.json"
    if not contract_path.is_file():
        raise FileNotFoundError(f"model_contract.json mancante accanto a {path}")
    try:
        contract = json.loads(contract_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"model_contract non valido {contract_path}: {exc}") from exc
    expected = {
        "problem": "contextual_bandit",
        "max_pareto_size": MAX_PARETO_SIZE,
        "route_features": list(ROUTE_FEATURES),
        "padding": PADDING_VALUE,
        "action_shuffling": True,
    }
    for key, value in expected.items():
        if contract.get(key) != value:
            raise ValueError(
                f"Contratto incompatibile per {path}: {key}={contract.get(key)!r}, atteso {value!r}"
            )
    if not math.isclose(float(contract.get("gamma", 1.0)), 0.0):
        raise ValueError(f"{path} non dichiara gamma=0")
    return contract


def discover_models(
    ppo0: str | Path,
    models_dir: str | Path,
    last_ppo: int = 10,
) -> list[tuple[str, Path, dict[str, Any]]]:
    if last_ppo < 0:
        raise ValueError("last_ppo deve essere non negativo")
    paths = [("ppo0", Path(ppo0))]
    paths.extend(
        (f"ppo{index}", Path(models_dir) / f"ppo_{index}" / "model.zip")
        for index in range(1, last_ppo + 1)
    )
    result = []
    for label, path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint {label} non trovato: {path}")
        result.append((label, path.resolve(), model_contract(path)))
    signatures = {
        (
            item[2]["contract_version"], item[2]["problem"], float(item[2]["gamma"]),
            item[2]["max_pareto_size"], tuple(item[2]["route_features"]),
            float(item[2]["padding"]), item[2]["action_shuffling"],
        )
        for item in result
    }
    if len(signatures) != 1:
        raise ValueError("I checkpoint PPO non condividono lo stesso model_contract")
    return result


def load_policy(path: str | Path, device: str = "cpu") -> Any:
    import torch
    from sb3_contrib import MaskablePPO
    import recommender.rlfuzzy  # noqa: F401 - registra ParetoSetPolicy per deserializzare

    contract = model_contract(path)
    model = MaskablePPO.load(str(path), device=device)
    if int(getattr(model.action_space, "n", -1)) != int(contract["max_pareto_size"]):
        raise ValueError(f"Action space incompatibile per {path}")
    extractor = getattr(model.policy, "mlp_extractor", None)
    if (
        extractor is None
        or not hasattr(extractor, "route_encoder")
        or not hasattr(extractor, "route_scorer")
        or not isinstance(model.policy.action_net, torch.nn.Identity)
    ):
        raise TypeError(f"{path} non usa ParetoSetExtractor con action_net Identity")
    return model


def front_features(front: dict[str, Any]) -> np.ndarray:
    return np.asarray(
        [route["policy_features"] for route in front["routes"]], dtype=np.float32
    )


def direct_route_scores(
    model: Any, features: np.ndarray, batch_size: int = 8192
) -> np.ndarray:
    """Run the serialized shared route_encoder -> route_scorer, without predict()."""
    import torch

    values = np.asarray(features, dtype=np.float32).reshape(-1, len(ROUTE_FEATURES))
    if not len(values):
        return np.empty(0, dtype=np.float64)
    if batch_size <= 0:
        raise ValueError("batch_size deve essere positivo")
    extractor = model.policy.mlp_extractor
    outputs = []
    for start in range(0, len(values), batch_size):
        tensor = torch.as_tensor(values[start:start + batch_size], device=model.device)
        with torch.no_grad():
            encoded = extractor.route_encoder(tensor)
            scores = extractor.route_scorer(encoded).squeeze(-1)
        outputs.append(scores.detach().cpu().numpy().astype(np.float64, copy=False))
    return np.concatenate(outputs)


def score_fronts(
    model: Any, fronts: Sequence[dict[str, Any]], batch_size: int = 8192
) -> list[np.ndarray]:
    sizes = [len(front["routes"]) for front in fronts]
    flat = np.concatenate([front_features(front) for front in fronts])
    scores = direct_route_scores(model, flat, batch_size)
    offsets = np.cumsum([0, *sizes])
    return [scores[offsets[index]:offsets[index + 1]] for index in range(len(fronts))]


def softmax(scores: Sequence[float], temperature: float) -> np.ndarray:
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError("temperature deve essere finita e positiva")
    values = np.asarray(scores, dtype=np.float64) / temperature
    values -= values.max()
    weights = np.exp(values)
    return weights / weights.sum()


def descending_ranks(scores: Sequence[float], tolerance: float) -> np.ndarray:
    if tolerance < 0.0:
        raise ValueError("tolerance deve essere non negativa")
    values = np.asarray(scores, dtype=np.float64)
    return np.asarray([
        1 + int(np.count_nonzero(values > value + tolerance)) for value in values
    ], dtype=np.int64)


def rows_for_split(
    split: str,
    fronts: Sequence[dict[str, Any]],
    model_scores: dict[str, Sequence[np.ndarray]],
    temperature: float,
    rank_tolerance: float,
) -> Iterable[dict[str, Any]]:
    if any(len(scores) != len(fronts) for scores in model_scores.values()):
        raise ValueError("Numero di fronti e score PPO disallineato")
    for front_index, front in enumerate(fronts):
        per_model = {}
        for label, scores in model_scores.items():
            values = np.asarray(scores[front_index], dtype=np.float64)
            if len(values) != len(front["routes"]):
                raise ValueError(f"Score {label} disallineati in {front['filename']}")
            per_model[label] = (
                values,
                descending_ranks(values, rank_tolerance),
                softmax(values, temperature),
                int(np.argmax(values)),
            )
        for route in front["routes"]:
            route_index = int(route["route_index"])
            features = np.asarray(route["policy_features"], dtype=np.float64)
            row = {
                "schema_version": 1,
                "split": split,
                "group_id": front["group_id"],
                "filename": front["filename"],
                "front_id": front["front_id"],
                "generation": front["generation"],
                "front_size": len(front["routes"]),
                "source_idx": int(route["source_idx"]),
                "source_solution_index": int(route["source_solution_index"]),
                "route_index": route_index,
                "path_length": float(route["path_length"]),
                "horizontal_target_error_nm": float(route["horizontal_target_error_nm"]),
                "final_bearing_error_deg": float(route["final_bearing_error_deg"]),
                "direct_distance": float(route["direct_distance"]),
                "x1": float(features[0]),
                "x2": float(features[1]),
                "x3": float(features[2]),
                "policy_features": features.tolist(),
                "conflicting": bool(route["conflicting"]),
            }
            for label, (scores, ranks, probabilities, selected) in per_model.items():
                row[f"{label}_raw_score"] = float(scores[route_index])
                row[f"{label}_rank"] = int(ranks[route_index])
                row[f"{label}_selected_top1"] = route_index == selected
                row[f"{label}_softmax_probability"] = float(probabilities[route_index])
            yield row


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> int:
    count = 0
    with Path(path).open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
            handle.write("\n")
            count += 1
    return count


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


@dataclass(frozen=True)
class DistillationData:
    split: str
    ppo_label: str
    front_ids: tuple[str, ...]
    group_ids: tuple[str, ...]
    features: np.ndarray
    raw_scores: np.ndarray
    normalized_scores: np.ndarray
    slices: tuple[tuple[int, int], ...]

    def by_front(self, values: Sequence[float]) -> list[np.ndarray]:
        array = np.asarray(values, dtype=np.float64).reshape(-1)
        if len(array) != len(self.features):
            raise ValueError("Predizioni e route del dataset sono disallineate")
        return [array[start:end] for start, end in self.slices]

    def sampled_pairs(
        self, *, seed: int, max_pairs_per_front: int = 512, tolerance: float = 1e-8
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if max_pairs_per_front <= 0:
            raise ValueError("max_pairs_per_front deve essere positivo")
        rng = np.random.default_rng(seed)
        first_all, second_all, sign_all = [], [], []
        for start, end in self.slices:
            first, second = np.triu_indices(end - start, 1)
            delta = self.normalized_scores[start:end][first] - self.normalized_scores[start:end][second]
            keep = np.flatnonzero(np.abs(delta) > tolerance)
            if len(keep) > max_pairs_per_front:
                keep = np.sort(rng.choice(keep, max_pairs_per_front, replace=False))
            first_all.append(first[keep] + start)
            second_all.append(second[keep] + start)
            sign_all.append(np.sign(delta[keep]))
        if not first_all or not any(len(values) for values in first_all):
            return (
                np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.float32),
            )
        return (
            np.concatenate(first_all).astype(np.int64),
            np.concatenate(second_all).astype(np.int64),
            np.concatenate(sign_all).astype(np.float32),
        )


def assert_fit_splits(train: DistillationData, validation: DistillationData) -> None:
    if train.split != "train" or validation.split != "validation":
        raise ValueError("Il fit accetta soltanto gli split train e validation")
    overlap = set(train.group_ids) & set(validation.group_ids)
    if overlap:
        raise ValueError(f"Leakage tra train e validation: {sorted(overlap)[:10]}")


def load_distillation(path: str | Path, ppo_label: str) -> DistillationData:
    score_key = f"{ppo_label}_raw_score"
    features, raw_scores, front_ids, group_ids, slices = [], [], [], [], []
    current_front: str | None = None
    current_start = 0
    expected_route_index = 0
    split: str | None = None
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                row_front = str(row["front_id"])
                row_split = str(row["split"])
                route_index = int(row["route_index"])
                feature = [float(row[name]) for name in ("x1", "x2", "x3")]
                raw_score = float(row[score_key])
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Record non valido in {path}:{line_number}: {exc}") from exc
            if split is None:
                split = row_split
            elif split != row_split:
                raise ValueError(f"Più split nello stesso file {path}")
            if row_front != current_front:
                if current_front is not None:
                    slices.append((current_start, len(features)))
                if row_front in front_ids:
                    raise ValueError(f"Fronte non contiguo o duplicato: {row_front}")
                current_front = row_front
                current_start = len(features)
                expected_route_index = 0
                front_ids.append(row_front)
                group_ids.append(str(row["group_id"]))
            if route_index != expected_route_index:
                raise ValueError(
                    f"route_index non contiguo in {row_front}: {route_index}!={expected_route_index}"
                )
            expected_route_index += 1
            if not all(math.isfinite(value) for value in (*feature, raw_score)):
                raise ValueError(f"Valori non finiti in {path}:{line_number}")
            features.append(feature)
            raw_scores.append(raw_score)
    if current_front is not None:
        slices.append((current_start, len(features)))
    if not features or split is None:
        raise ValueError(f"Dataset vuoto: {path}")
    raw = np.asarray(raw_scores, dtype=np.float64)
    normalized = np.empty_like(raw)
    for start, end in slices:
        values = raw[start:end]
        span = float(values.max() - values.min())
        normalized[start:end] = 0.0 if span <= 1e-12 else (values - values.min()) / span
    return DistillationData(
        split=split,
        ppo_label=ppo_label,
        front_ids=tuple(front_ids),
        group_ids=tuple(group_ids),
        features=np.asarray(features, dtype=np.float32),
        raw_scores=raw,
        normalized_scores=normalized.astype(np.float32),
        slices=tuple(slices),
    )
