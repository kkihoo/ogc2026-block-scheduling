"""늦은 블록을 앞으로 당기며 배치 순서를 반복해서 고치는 탐색.

squeaky-wheel optimization 방식이다. 일정을 끝까지 만들어 보고, 납기를 넘긴 블록의
순위를 늦은 날수만큼 올린 뒤 처음부터 다시 만든다.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from dataclasses import dataclass

from ogc_nexus.construction.kernel_builder import build_schedule
from ogc_nexus.construction.policy import BuildPolicy
from ogc_nexus.domain.codec import placements_to_solution, solution_to_placements
from ogc_nexus.domain.objective import objective_components
from ogc_nexus.validation.official import validate_solution


_LATE_STEP = 1.0
_ON_TIME_DRIFT = 0.02
_MAX_ITERATIONS = 400


@dataclass(frozen=True, slots=True)
class Finalist:
    """탐색이 끝났을 때 남은 상위 후보."""

    iteration: int
    objective: float
    obj1: float
    ranks: dict[int, int]
    solution: dict


@dataclass(frozen=True, slots=True)
class PrioritySearchResult:
    """순서 탐색 한 번의 결과. 첫 일정부터 실패하면 solution이 None이다."""

    solution: dict | None = None
    objective: float | None = None
    obj1: float | None = None
    best_ranks: dict[int, int] | None = None
    iterations: int = 0
    finalists: tuple[Finalist, ...] = ()


def _initial_priority(
    placements: dict,
    initial_ranks: dict[int, int] | None,
    *,
    seed: int,
    jitter: float,
    lexical_jitter: bool,
) -> dict[int, float]:
    if initial_ranks is None:
        order = sorted(
            placements, key=lambda block: (placements[block].entry_time, block)
        )
        priority = {block_id: float(rank) for rank, block_id in enumerate(order)}
    else:
        priority = {
            block_id: float(rank) for block_id, rank in initial_ranks.items()
        }
    if jitter > 0.0:
        rng = random.Random(seed)
        span = jitter * max(1, len(priority))
        for block_id in sorted(priority, key=str) if lexical_jitter else list(priority):
            priority[block_id] += rng.uniform(-span, span)
    return priority


def search_priority_order(
    prob_info: dict,
    *,
    policy: BuildPolicy,
    deadline: float,
    reserve_seconds: float,
    probes: int,
    orientation_limit: int,
    finalist_count: int = 1,
    screen_objective: bool = False,
    initial_ranks: dict[int, int] | None = None,
    seed: int = 0,
    initial_jitter: float = 0.0,
    lexical_jitter: bool = False,
    builder: Callable[..., tuple] = build_schedule,
) -> PrioritySearchResult:
    """마감보다 ``reserve_seconds`` 먼저 멈출 때까지 일정 생성과 순위 조정을 반복한다.

    ``screen_objective``를 켜면 반복 중에는 목적함수만 계산하고, 마지막에 남은
    후보만 공식 함수로 채점한다.
    """
    n_blocks = len(prob_info["blocks"])
    if initial_ranks is not None and (
        set(initial_ranks) != set(range(n_blocks))
        or set(initial_ranks.values()) != set(range(n_blocks))
    ):
        raise ValueError("initial_ranks must be a complete rank permutation")
    search_deadline = deadline - reserve_seconds
    options = policy.build_options(
        deadline=search_deadline,
        overflow_probes=probes,
        orientation_limit=orientation_limit,
    )
    if orientation_limit != policy.orientation_limit:
        options["third_orientation_max_aspect"] = None

    def build(ranks: dict[int, int] | None) -> dict:
        return placements_to_solution(
            builder(prob_info, dispatch_ranks=ranks, **options)
        )

    try:
        base_solution = build(initial_ranks)
    except Exception:
        return PrioritySearchResult()
    base_outcome = validate_solution(prob_info, base_solution)
    if not base_outcome.feasible or base_outcome.objective is None:
        return PrioritySearchResult()

    placements = solution_to_placements(base_solution)
    best_solution = base_solution
    best_objective = float(base_outcome.objective)
    best_obj1 = float((base_outcome.result or {}).get("obj1", 0.0))
    best_ranks = None if initial_ranks is None else dict(initial_ranks)
    if screen_objective:
        predicted = objective_components(prob_info, placements)["objective"]
        screen_objective = predicted == best_objective

    priority = _initial_priority(
        placements,
        initial_ranks,
        seed=seed,
        jitter=initial_jitter,
        lexical_jitter=lexical_jitter,
    )
    due_dates = [int(block["due_date"]) for block in prob_info["blocks"]]
    shortlist: list[Finalist] = []
    iterations = 0
    while iterations < _MAX_ITERATIONS and time.monotonic() < search_deadline:
        iterations += 1
        any_late = False
        for block_id, placement in placements.items():
            late = placement.exit_time - due_dates[block_id]
            if late > 0:
                priority[block_id] -= _LATE_STEP * late
                any_late = True
            else:
                priority[block_id] += _ON_TIME_DRIFT
        if not any_late:
            break

        ranks = {
            block_id: rank
            for rank, block_id in enumerate(
                sorted(priority, key=lambda block: (priority[block], block))
            )
        }
        try:
            candidate = build(ranks)
        except Exception:
            continue
        candidate_placements = solution_to_placements(candidate)
        if screen_objective:
            components = objective_components(prob_info, candidate_placements)
            objective = components["objective"]
        else:
            outcome = validate_solution(prob_info, candidate)
            if not outcome.feasible or outcome.objective is None:
                continue
            components = outcome.result or {}
            objective = float(outcome.objective)
        obj1 = float(components.get("obj1", 0.0))
        placements = candidate_placements
        shortlist.append(Finalist(iterations, objective, obj1, ranks, candidate))
        shortlist.sort(key=lambda row: row.objective)
        del shortlist[max(1, finalist_count) :]
        if not screen_objective and objective < best_objective:
            best_solution = candidate
            best_objective = objective
            best_obj1 = obj1
            best_ranks = ranks

    if screen_objective:
        verified: list[Finalist] = []
        for row in shortlist:
            if time.monotonic() >= deadline:
                break
            outcome = validate_solution(prob_info, row.solution)
            if not outcome.feasible or outcome.objective is None:
                continue
            row = Finalist(
                row.iteration,
                float(outcome.objective),
                float((outcome.result or {}).get("obj1", 0.0)),
                row.ranks,
                row.solution,
            )
            verified.append(row)
            if row.objective < best_objective:
                best_solution = row.solution
                best_objective = row.objective
                best_obj1 = row.obj1
                best_ranks = row.ranks
        shortlist = verified

    return PrioritySearchResult(
        solution=best_solution,
        objective=best_objective,
        obj1=best_obj1,
        best_ranks=best_ranks,
        iterations=iterations,
        finalists=tuple(
            sorted(
                shortlist, key=lambda row: (row.objective, row.obj1, row.iteration)
            )
        ),
    )
