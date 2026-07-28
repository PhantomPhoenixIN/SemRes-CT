from __future__ import annotations

import random
from collections.abc import Sequence

import numpy as np


def paired_bootstrap_ci(
    baseline: Sequence[float],
    proposed: Sequence[float],
    samples: int = 10_000,
    seed: int = 2026,
) -> tuple[float, float, float]:
    if len(baseline) != len(proposed) or not baseline:
        raise ValueError("Inputs must have equal non-zero length")
    differences = np.asarray(proposed, dtype=float) - np.asarray(baseline, dtype=float)
    generator = random.Random(seed)
    means = [
        float(np.mean([differences[generator.randrange(len(differences))] for _ in differences]))
        for _ in range(samples)
    ]
    return float(np.mean(differences)), float(np.percentile(means, 2.5)), float(
        np.percentile(means, 97.5)
    )


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    count = len(p_values)
    order = sorted(range(count), key=lambda index: p_values[index])
    adjusted = [0.0] * count
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (count - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted

