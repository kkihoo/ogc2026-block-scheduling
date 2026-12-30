"""깊은 탐색 구성과 가벼운 구성을 함께 돌려 기준 해를 확보한다."""

from __future__ import annotations

import multiprocessing as mp
import os
import time
from dataclasses import dataclass
from typing import Any

from ogc_nexus.construction.kernel_builder import build_schedule
from ogc_nexus.construction.policy import select_policy
from ogc_nexus.domain.codec import placements_to_solution
from ogc_nexus.validation.official import validate_solution


@dataclass(frozen=True, slots=True)
class FloorResult:
    """이후 단계가 넘어야 할 기준 해."""

    source: str
    solution: dict | None
    objective: float | None


_FORK: dict[str, Any] = {}


def lower_priority() -> None:
    """보험용 process가 주 계산의 CPU를 빼앗지 않게 한다."""
    try:
        os.nice(19)
    except OSError:
        pass


def _build(prob_info: dict, options: dict[str, Any]) -> tuple[dict, float] | None:
    """일정을 만들고 공식 채점을 통과한 경우만 돌려준다."""
    try:
        solution = placements_to_solution(build_schedule(prob_info, **options))
    except Exception:
        return None
    outcome = validate_solution(prob_info, solution)
    if not outcome.feasible or outcome.objective is None:
        return None
    return solution, float(outcome.objective)


def _insurance_child(_: int) -> tuple[dict, float] | None:
    lower_priority()
    return _build(_FORK["prob_info"], _FORK["options"])


def build_with_insurance(
    prob_info: dict[str, Any],
    *,
    deadline: float,
    budget_seconds: float,
) -> FloorResult:
    """주 구성이 실패하면 다각형 탐색을 뺀 보험용 결과를 쓴다."""
    policy = select_policy(prob_info, budget_seconds)
    pool = None
    pending = None
    if policy.overflow_probes:
        _FORK.clear()
        _FORK.update(
            prob_info=prob_info,
            options=policy.build_options(deadline=deadline, overflow_probes=0),
        )
        try:
            pool = mp.get_context("fork").Pool(processes=1)
            pending = pool.apply_async(_insurance_child, (0,))
        except Exception:
            pending = None

    built = _build(prob_info, policy.build_options(deadline=deadline))
    if built is None and pending is not None:
        try:
            built = pending.get(timeout=max(0.0, deadline - time.monotonic()))
        except Exception:
            built = None
    if pool is not None:
        pool.terminate()
        pool.join()
    _FORK.clear()

    solution, objective = (None, None) if built is None else built
    return FloorResult("insured_build", solution, objective)
