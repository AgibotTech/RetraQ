# Copyright 2026 RFPI (Riemannian Flow Policy Improvement)
# SPDX-License-Identifier: Apache-2.0
# Adapted for RetraQ.

"""Match the median incremental displacement on a fixed sample of actions."""

import math
from dataclasses import dataclass
from itertools import pairwise

import torch
from torch import Tensor, nn

from .target import direction, retract


@dataclass(frozen=True)
class Calibration:
    eta: float
    achieved: float
    converged: bool
    monotone: bool


@torch.no_grad()
def calibrate_eta(
    reference: nn.Module,
    critic: nn.Module,
    obs: Tensor,
    a: Tensor,
    *,
    exec_dim: int,
    t_g: float,
    d_target: float,
    bracket=(1e-6, 1e2),
    tol: float = 0.02,
) -> Calibration:
    """Match median ||R(a + eta*g) - R(a)|| by bisection in log space."""
    lo, hi = bracket
    if not (0 < lo < hi and 0 < d_target and 0 <= tol < 1):
        raise ValueError("Invalid search interval, target displacement or tolerance")
    g_geo = direction(reference, critic, obs, a, exec_dim, t_g)
    retracted = retract(reference, obs, a, t_g)

    def displacement(eta: float) -> float:
        target = retract(reference, obs, a + eta * g_geo, t_g)
        distance = float((target - retracted).norm(dim=-1).median())
        if not math.isfinite(distance):
            raise FloatingPointError("Non-finite calibration displacement")
        return distance

    # Check the ascending branch within one decade of the requested displacement.
    scan_points = 24
    scan = [displacement(lo * (hi / lo) ** (i / (scan_points - 1))) for i in range(scan_points)]
    start = scan.index(min(scan))
    band = [d for d in scan[start:] if 0.1 * d_target <= d <= 10 * d_target]
    monotone = all(x <= y for x, y in pairwise(band))
    if scan[-1] < (1 - tol) * d_target:
        return Calibration(hi, scan[-1], False, monotone)
    if scan[0] > (1 + tol) * d_target:
        return Calibration(lo, scan[0], False, monotone)

    left, right = math.log(lo), math.log(hi)
    for _ in range(40):
        mid = (left + right) / 2
        if displacement(math.exp(mid)) < d_target:
            left = mid
        else:
            right = mid
    eta = math.exp((left + right) / 2)
    achieved = displacement(eta)
    return Calibration(eta, achieved, abs(achieved / d_target - 1) <= tol, monotone)
