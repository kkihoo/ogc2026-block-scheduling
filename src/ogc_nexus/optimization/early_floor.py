"""기준 해를 만든 직후 작은 instance를 CP-SAT으로 한 번 더 줄인다."""

from __future__ import annotations

import time

from ogc_nexus.construction.insured import FloorResult
from ogc_nexus.optimization.small_cp import (
    MINIMUM_SECONDS,
    is_small_instance,
    refine_small_instance,
)
from ogc_nexus.search.prefix_race import build_race_floor
from ogc_nexus.validation.official import validate_solution


_SECONDS_CAP = 12.0


def build_floor(
    prob_info: dict,
    *,
    deadline: float,
    budget_seconds: float,
) -> FloorResult:
    """이후 단계가 넘어야 할 기준 해를 만든다."""
    base = build_race_floor(
        prob_info, deadline=deadline, budget_seconds=budget_seconds
    )
    if base.solution is None or not is_small_instance(prob_info):
        return base
    now = time.monotonic()
    if deadline - now < MINIMUM_SECONDS:
        return base
    refined, _ = refine_small_instance(
        prob_info, base.solution, deadline=min(deadline, now + _SECONDS_CAP)
    )
    outcome = validate_solution(prob_info, refined)
    if (
        not outcome.feasible
        or outcome.objective is None
        or outcome.objective >= base.objective
    ):
        return base
    return FloorResult("early_small_cp", refined, float(outcome.objective))
