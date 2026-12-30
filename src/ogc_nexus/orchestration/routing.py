"""기준 해의 비용 구성을 보고 순서 탐색과 조합 탐색 중 하나를 고른다."""

from __future__ import annotations

import time

from ogc_nexus.config import SolverConfig
from ogc_nexus.construction.insured import FloorResult
from ogc_nexus.construction.policy import select_policy
from ogc_nexus.domain.codec import solution_to_placements
from ogc_nexus.domain.objective import objective_components
from ogc_nexus.optimization.small_cp import is_small_instance
from ogc_nexus.search.funnel import run_funnel
from ogc_nexus.search.portfolio import PortfolioResult, build_portfolio
from ogc_nexus.validation.official import validate_solution


def tardiness_share(prob_info: dict, floor: FloorResult) -> float:
    """기준 해의 목적함수에서 납기 지연 비용이 차지하는 비율."""
    if floor.solution is None or not floor.objective:
        return 0.0
    components = objective_components(
        prob_info, solution_to_placements(floor.solution)
    )
    return float(prob_info["weights"]["w1"]) * components["obj1"] / floor.objective


def run_search(
    prob_info: dict,
    floor: FloorResult,
    config: SolverConfig,
    *,
    deadline: float,
    budget_seconds: float,
) -> PortfolioResult:
    """블록이 많고 지연 비용이 지배적이며 시간이 남으면 순서 탐색을 돌린다."""
    reserve = min(
        config.downstream_reserve_cap,
        config.downstream_reserve_fraction * budget_seconds,
    )
    search_deadline = deadline - reserve
    if (
        len(prob_info["blocks"]) >= config.funnel_min_blocks
        and tardiness_share(prob_info, floor) >= config.funnel_min_tardiness_share
        and search_deadline - time.monotonic() >= config.funnel_min_seconds
    ):
        # 순서 탐색 뒤에는 수리 단계가 없으므로 남겨 둔 시간까지 쓴다.
        return _run_funnel(
            prob_info,
            config,
            deadline=search_deadline if is_small_instance(prob_info) else deadline,
            budget_seconds=budget_seconds,
        )
    return build_portfolio(
        prob_info,
        deadline=search_deadline,
        budget_seconds=budget_seconds,
        workers=config.workers,
        assignment_seconds=config.assignment_seconds,
        assignment_seconds_floor=config.assignment_seconds_floor,
    )


def _run_funnel(
    prob_info: dict,
    config: SolverConfig,
    *,
    deadline: float,
    budget_seconds: float,
) -> PortfolioResult:
    result = run_funnel(
        prob_info,
        deadline=deadline,
        policy=select_policy(
            prob_info, max(config.funnel_policy_budget, budget_seconds)
        ),
        steady_reserve_cap=config.steady_reserve_cap,
    )
    solution = result.solution
    objective = None
    if solution is not None:
        outcome = validate_solution(prob_info, solution)
        if outcome.feasible and outcome.objective is not None:
            objective = float(outcome.objective)
    return PortfolioResult(
        source="order_search",
        solution=None if objective is None else solution,
        objective=objective,
        label=result.winner,
        guided=(),
        completed_arms=len(result.trajectories),
    )
