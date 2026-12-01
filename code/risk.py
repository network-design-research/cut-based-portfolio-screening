from __future__ import annotations

import math
from fractions import Fraction
from typing import Sequence


def tail_count(sample_size: int, tail_fraction: float) -> int:
    if sample_size <= 0:
        raise ValueError("empty scenario set")
    return max(1, int(math.ceil(float(tail_fraction) * sample_size - 1e-12)))


def empirical_cvar(losses: Sequence[float], tail_fraction: float) -> float:
    count = tail_count(len(losses), tail_fraction)
    ordered = sorted((float(value) for value in losses), reverse=True)
    return sum(ordered[:count]) / count


def risk_objective(
    flows: Sequence[float], target: float, risk_aversion: float, tail_fraction: float
) -> float:
    mean_flow = sum(float(value) for value in flows) / len(flows)
    losses = [max(0.0, float(target) - float(value)) for value in flows]
    return mean_flow - float(risk_aversion) * empirical_cvar(losses, tail_fraction)


def exact_risk_objective(
    integer_flows: Sequence[int],
    target: int,
    risk_aversion: float,
    tail_fraction: float,
) -> Fraction:
    count = tail_count(len(integer_flows), tail_fraction)
    mean_flow = Fraction(sum(int(value) for value in integer_flows), len(integer_flows))
    losses = sorted((max(0, int(target) - int(value)) for value in integer_flows), reverse=True)
    cvar = Fraction(sum(losses[:count]), count)
    return mean_flow - Fraction(str(risk_aversion)) * cvar
