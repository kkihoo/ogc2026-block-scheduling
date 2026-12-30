"""시간 예산을 나누고 단계 순서대로 해를 개선한다.

어느 단계가 실패해도 그때까지 공식 채점을 통과한 가장 좋은 해를 돌려준다.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

from ogc_nexus.config import SolverConfig
from ogc_nexus.construction.fallback import build_safe_fallback
from ogc_nexus.construction.insured import FloorResult
from ogc_nexus.optimization.early_floor import build_floor
from ogc_nexus.optimization.small_cp import (
    MINIMUM_SECONDS,
    is_small_instance,
    refine_small_instance,
)
from ogc_nexus.orchestration.routing import run_search
from ogc_nexus.repair.screened import repair_target_misplacements
from ogc_nexus.search.portfolio import PortfolioResult, select_repair_candidates
from ogc_nexus.validation.official import validate_solution


_CP_SECONDS_CAP = 12.0
_CP_FRACTION = 0.30
_REPAIR_MINIMUM_SECONDS = 3.0


@dataclass(frozen=True, slots=True)
class Budget:
    """계산에 쓸 수 있는 시간과 멈춰야 하는 시각."""

    seconds: float
    deadline: float


@dataclass(slots=True)
class Incumbent:
    """지금까지 찾은 가장 좋은 해와 그 해를 만든 단계."""

    solution: dict
    objective: float
    source: str

    def replace(self, solution: dict, objective: float, source: str) -> None:
        """비교하지 않고 바꾼다."""
        self.solution = solution
        self.objective = objective
        self.source = source

    def improve(self, solution: dict, objective: float, source: str) -> None:
        """목적함수가 줄어든 경우에만 바꾼다."""
        if objective < self.objective:
            self.replace(solution, objective, source)


def make_budget(timelimit: float, started: float) -> Budget:
    """해를 돌려줄 시간과 마지막 검증 시간을 제한 시간에서 미리 뺀다."""
    total = float(timelimit)
    if not math.isfinite(total) or total <= 0.0:
        total = 0.1
    return_guard = min(2.0, max(0.06, 0.035 * total))
    verify_reserve = min(0.15 * total, max(0.02 * total, 0.25))
    seconds = max(0.0, total - return_guard - verify_reserve)
    return Budget(seconds=seconds, deadline=started + seconds)


def run_pipeline(
    prob_info: dict,
    timelimit: float,
    config: SolverConfig,
) -> tuple[dict, dict[str, Any]]:
    """해와 단계별 실행 기록을 돌려준다."""
    budget = make_budget(timelimit, time.monotonic())
    report: dict[str, Any] = {}

    fallback = build_safe_fallback(prob_info)
    checked = validate_solution(prob_info, fallback)
    if not checked.feasible or checked.objective is None:
        raise RuntimeError(f"fallback schedule is invalid: {checked.error}")
    best = Incumbent(fallback, float(checked.objective), "serial_fallback")

    if time.monotonic() < budget.deadline:
        _improve(prob_info, best, budget, config, report)
    report.update(source=best.source, objective=best.objective)
    return best.solution, report


def _improve(
    prob_info: dict,
    best: Incumbent,
    budget: Budget,
    config: SolverConfig,
    report: dict[str, Any],
) -> None:
    try:
        floor = build_floor(
            prob_info, deadline=budget.deadline, budget_seconds=budget.seconds
        )
    except Exception:
        floor = FloorResult("failed", None, None)
    report["floor"] = {"source": floor.source, "objective": floor.objective}
    if floor.solution is not None:
        best.replace(floor.solution, floor.objective, floor.source)

    try:
        portfolio = run_search(
            prob_info,
            floor,
            config,
            deadline=budget.deadline,
            budget_seconds=budget.seconds,
        )
    except Exception:
        return
    report["search"] = {
        "source": portfolio.source,
        "objective": portfolio.objective,
        "label": portfolio.label,
        "completed": portfolio.completed_arms,
    }
    if portfolio.solution is None:
        return
    if floor.solution is None or portfolio.objective <= floor.objective:
        best.replace(portfolio.solution, portfolio.objective, portfolio.source)

    before_repair = best.solution
    report["repair"] = _repair(prob_info, best, portfolio, budget, config)
    if is_small_instance(prob_info):
        starts = [best.solution]
        if before_repair is not best.solution:
            starts.append(before_repair)
        report["proven_optimal"] = _solve_small(prob_info, best, starts, budget)


def _cp_seconds(budget: Budget) -> float:
    remaining = budget.deadline - time.monotonic()
    return min(_CP_SECONDS_CAP, _CP_FRACTION * max(0.0, remaining))


def _repair(
    prob_info: dict,
    best: Incumbent,
    portfolio: PortfolioResult,
    budget: Budget,
    config: SolverConfig,
) -> list[dict[str, Any]]:
    """목표 bay를 따라 만든 일정들을 차례로 수리한다."""
    deadline = budget.deadline
    if is_small_instance(prob_info):
        deadline -= _cp_seconds(budget)
    attempts: list[dict[str, Any]] = []
    slowest = 0.0
    for row in select_repair_candidates(portfolio, config.repair_candidates):
        if deadline - time.monotonic() < max(_REPAIR_MINIMUM_SECONDS, slowest):
            break
        try:
            repaired = repair_target_misplacements(
                prob_info,
                row.solution,
                dict(enumerate(row.assignment)),
                deadline=deadline,
            )
        except Exception:
            continue
        slowest = max(slowest, repaired.elapsed)
        attempts.append(
            {
                "label": row.label,
                "objective": repaired.objective,
                "moves": repaired.moves,
            }
        )
        best.improve(repaired.solution, repaired.objective, "repair")
    return attempts


def _solve_small(
    prob_info: dict,
    best: Incumbent,
    starts: list[dict],
    budget: Budget,
) -> bool:
    """수리한 해와 수리 전 해에서 각각 출발해 전체 CP-SAT을 푼다."""
    for start in starts:
        lease = _cp_seconds(budget)
        if lease < MINIMUM_SECONDS:
            return False
        refined, proven = refine_small_instance(
            prob_info, start, deadline=time.monotonic() + lease
        )
        outcome = validate_solution(prob_info, refined)
        if outcome.feasible and outcome.objective is not None:
            best.improve(refined, float(outcome.objective), "small_cp")
        if proven:
            return True
    return False
