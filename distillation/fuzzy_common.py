"""Shared 27-rule linguistic basis and constrained antecedent geometry."""

from __future__ import annotations

from itertools import product
import math
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn


FEATURE_NAMES = ("path_ratio", "horizontal_target_error", "final_bearing_error")
TERM_NAMES = (
    ("direct", "moderate", "long"),
    ("precise", "acceptable", "limit"),
    ("aligned", "deviated", "poor"),
)
KINDS = (
    ("trap", "tri", "trap"),
    ("trap", "tri", "trap"),
    ("trap", "tri", "trap"),
)

# Exact teacher breakpoints, expressed in the PPO-normalized [0, 1] universes.
BASE_POINTS = (
    (
        (0.0, 0.0, 0.02, 1.0 / 15.0),
        (1.0 / 30.0, 0.1, 0.2),
        (2.0 / 15.0, 4.0 / 15.0, 1.0, 1.0),
    ),
    (
        (0.0, 0.0, 0.05, 0.2),
        (0.1, 0.4, 0.75),
        (0.55, 0.85, 1.0, 1.0),
    ),
    (
        (0.0, 0.0, 1.0 / 180.0, 3.0 / 180.0),
        (2.0 / 180.0, 10.0 / 180.0, 30.0 / 180.0),
        (20.0 / 180.0, 45.0 / 180.0, 1.0, 1.0),
    ),
)
RULES = tuple(product(range(3), repeat=3))


def _warp(points: torch.Tensor, gamma: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    clipped = points.clamp(1e-7, 1.0 - 1e-7)
    warped = torch.sigmoid(gamma * torch.logit(clipped) + shift)
    return torch.where(points <= 0.0, torch.zeros_like(warped),
                       torch.where(points >= 1.0, torch.ones_like(warped), warped))


class ConstrainedAntecedents(nn.Module):
    """Monotone feature-wise warp: six parameters instead of free MF vertices."""

    def __init__(
        self,
        *,
        gamma_bounds: tuple[float, float] = (0.75, 1.25),
        max_shift: float = 0.10,
        min_overlap: float = 1e-3,
        max_overlap: float = 0.35,
        min_width: float = 2e-3,
    ) -> None:
        super().__init__()
        if not 0.0 < gamma_bounds[0] < 1.0 < gamma_bounds[1]:
            raise ValueError("gamma_bounds deve contenere 1 con estremi positivi")
        if max_shift <= 0.0 or min_overlap <= 0.0 or max_overlap <= min_overlap:
            raise ValueError("Vincoli overlap/shift non validi")
        if min_width <= 0.0:
            raise ValueError("min_width deve essere positiva")
        initial_fraction = (1.0 - gamma_bounds[0]) / (gamma_bounds[1] - gamma_bounds[0])
        initial_gamma = math.log(initial_fraction / (1.0 - initial_fraction))
        initial = torch.zeros((3, 2), dtype=torch.float32)
        initial[:, 0] = initial_gamma
        self.raw = nn.Parameter(initial)
        self.gamma_bounds = gamma_bounds
        self.max_shift = float(max_shift)
        self.min_overlap = float(min_overlap)
        self.max_overlap = float(max_overlap)
        self.min_width = float(min_width)
        validate_memberships(
            BASE_POINTS, min_overlap=min_overlap, max_overlap=max_overlap,
            min_width=min_width,
        )

    def warp_parameters(self) -> tuple[torch.Tensor, torch.Tensor]:
        lower, upper = self.gamma_bounds
        gamma = lower + (upper - lower) * torch.sigmoid(self.raw[:, 0])
        shift = self.max_shift * torch.tanh(self.raw[:, 1])
        return gamma, shift

    def points(self) -> tuple[tuple[torch.Tensor, ...], ...]:
        gamma, shift = self.warp_parameters()
        return tuple(
            tuple(
                _warp(
                    torch.as_tensor(points, dtype=self.raw.dtype, device=self.raw.device),
                    gamma[feature], shift[feature],
                )
                for points in BASE_POINTS[feature]
            )
            for feature in range(3)
        )

    def semantic_loss(self) -> torch.Tensor:
        warped = self.points()
        return sum(
            torch.sum((warped[feature][term] - torch.as_tensor(
                BASE_POINTS[feature][term], dtype=self.raw.dtype, device=self.raw.device
            )) ** 2)
            for feature in range(3) for term in range(3)
        )

    def assert_constraints(self) -> None:
        validate_memberships(
            to_numpy_points(self.points()), min_overlap=self.min_overlap,
            max_overlap=self.max_overlap, min_width=self.min_width,
        )


def fixed_points(device: torch.device | str = "cpu") -> tuple[tuple[torch.Tensor, ...], ...]:
    return tuple(
        tuple(torch.as_tensor(points, dtype=torch.float32, device=device) for points in feature)
        for feature in BASE_POINTS
    )


def to_numpy_points(
    points: Sequence[Sequence[Sequence[float] | torch.Tensor]],
) -> tuple[tuple[tuple[float, ...], ...], ...]:
    return tuple(
        tuple(tuple(float(value) for value in torch.as_tensor(term).detach().cpu()) for term in feature)
        for feature in points
    )


def _membership(values: torch.Tensor, kind: str, points: torch.Tensor) -> torch.Tensor:
    if kind == "tri":
        a, b, c = points
        left = (values - a) / (b - a).clamp_min(1e-8)
        right = (c - values) / (c - b).clamp_min(1e-8)
        return torch.minimum(left, right).clamp(0.0, 1.0)
    a, b, c, d = points
    left = torch.ones_like(values) if bool(torch.isclose(a, b)) else (values - a) / (b - a)
    right = torch.ones_like(values) if bool(torch.isclose(c, d)) else (d - values) / (d - c)
    return torch.minimum(left, right).clamp(0.0, 1.0)


def membership_degrees(
    features: torch.Tensor,
    points: Sequence[Sequence[torch.Tensor]],
) -> torch.Tensor:
    values = features.reshape(-1, 3).clamp(0.0, 1.0)
    return torch.stack([
        torch.stack([
            _membership(values[:, feature], KINDS[feature][term], points[feature][term])
            for term in range(3)
        ], dim=1)
        for feature in range(3)
    ], dim=1)


def rule_activations(
    features: torch.Tensor,
    points: Sequence[Sequence[torch.Tensor]],
    operator: str = "product",
) -> torch.Tensor:
    degrees = membership_degrees(features, points)
    terms = torch.stack([
        torch.stack([degrees[:, feature, rule[feature]] for feature in range(3)], dim=1)
        for rule in RULES
    ], dim=1)
    if operator == "product":
        return terms.prod(dim=-1)
    if operator == "min":
        return terms.min(dim=-1).values
    raise ValueError("operator deve essere product o min")


def validate_memberships(
    points: Sequence[Sequence[Sequence[float]]],
    *,
    min_overlap: float,
    max_overlap: float,
    min_width: float,
) -> None:
    for feature in range(3):
        terms = [tuple(map(float, term)) for term in points[feature]]
        for term, (kind, values) in enumerate(zip(KINDS[feature], terms)):
            if any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in values):
                raise ValueError(f"Membership fuori universo: feature={feature}, term={term}")
            if kind == "tri" and not values[0] < values[1] < values[2]:
                raise ValueError(f"Triangolo degenere: feature={feature}, term={term}")
            if kind == "trap" and not all(a <= b for a, b in zip(values, values[1:])):
                raise ValueError(f"Trapezio non ordinato: feature={feature}, term={term}")
            if values[-1] - values[0] < min_width:
                raise ValueError(f"Membership troppo stretta: feature={feature}, term={term}")
        centers = [
            values[1] if kind == "tri" else 0.5 * (values[1] + values[2])
            for kind, values in zip(KINDS[feature], terms)
        ]
        if not centers[0] < centers[1] < centers[2]:
            raise ValueError(f"Centri non ordinati per feature {feature}")
        overlaps = (terms[0][-1] - terms[1][0], terms[1][-1] - terms[2][0])
        if any(not min_overlap <= overlap <= max_overlap for overlap in overlaps):
            raise ValueError(f"Overlap non valido per feature {feature}: {overlaps}")


def antecedent_report(
    points: Sequence[Sequence[Sequence[float] | torch.Tensor]],
) -> dict[str, Any]:
    values = to_numpy_points(points)
    result: dict[str, Any] = {}
    for feature, feature_name in enumerate(FEATURE_NAMES):
        terms = {}
        for term, term_name in enumerate(TERM_NAMES[feature]):
            current = values[feature][term]
            base = BASE_POINTS[feature][term]
            kind = KINDS[feature][term]
            center = current[1] if kind == "tri" else 0.5 * (current[1] + current[2])
            base_center = base[1] if kind == "tri" else 0.5 * (base[1] + base[2])
            width, base_width = current[-1] - current[0], base[-1] - base[0]
            terms[term_name] = {
                "kind": kind,
                "initial_points": list(base),
                "final_points": list(current),
                "center": center,
                "width": width,
                "delta_center": center - base_center,
                "delta_width": width - base_width,
            }
        result[feature_name] = {
            "terms": terms,
            "semantic_drift": float(np.mean([
                (current - base) ** 2
                for term in terms.values()
                for current, base in zip(term["final_points"], term["initial_points"])
            ])),
        }
    return result


def coverage(
    features: np.ndarray,
    points: Sequence[Sequence[torch.Tensor]],
    operator: str,
) -> np.ndarray:
    with torch.no_grad():
        activations = rule_activations(
            torch.as_tensor(features, dtype=torch.float32, device=points[0][0].device),
            points, operator,
        )
    return activations.mean(dim=0).cpu().numpy().astype(np.float64)
