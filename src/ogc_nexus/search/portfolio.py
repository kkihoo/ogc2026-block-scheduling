"""bay 배정 목표와 배치 순서를 바꿔 가며 여러 일정을 동시에 만든다."""

from __future__ import annotations

import multiprocessing as mp
import time
from dataclasses import dataclass
from typing import Any

from ogc_nexus.construction.kernel_builder import build_schedule
from ogc_nexus.construction.policy import BuildPolicy, select_policy
from ogc_nexus.domain.codec import placements_to_solution, solution_to_placements
from ogc_nexus.optimization.assignment import solve_assignment_target
from ogc_nexus.repair.target import misplaced_blocks
from ogc_nexus.search.priority import search_priority_order
from ogc_nexus.validation.official import validate_solution


_POOL_HEADROOM = 1.6


@dataclass(frozen=True, slots=True)
class Arm:
    """일정 하나를 만드는 조합.

    target이 ``off``면 bay 목표 없이, ``search``면 순서 탐색으로 만든다.
    """

    target: str
    order_policy: str | None = None

    @property
    def label(self) -> str:
        """보고와 순위 결정에 쓰는 이름."""
        if self.order_policy is None:
            return self.target
        return f"{self.target}/{self.order_policy}"


def _arm(label: str) -> Arm:
    target, _, order_policy = label.partition("/")
    return Arm(target, order_policy or None)


_TARGETS = (
    "off",
    "capacity",
    "pure",
    "balance@0.05",
    "balance@0.1",
    "balance@0.15",
    "balance@0.25",
    "balance@0.35",
    "balance@0.5",
    "balance@0.75",
    "balance@1.0",
)
_ORDERS = (None, "edd", "slack", "mdd", "spt")

# 제한 시간이 짧으면 뒤쪽 조합은 실행되지 못하므로 자주 이긴 조합을 앞에 둔다.
_FIRST_ARMS = tuple(
    _arm(label)
    for label in (
        "off",
        "search",
        "capacity",
        "balance@0.1",
        "balance@0.05",
        "off/mdd",
        "balance@0.5/spt",
        "balance@0.1/slack",
        "capacity/edd",
        "balance@0.5/edd",
        "balance@0.25/edd",
        "balance@0.15/edd",
        "balance@0.5/slack",
        "capacity/spt",
        "balance@0.05/spt",
        "balance@0.75/edd",
        "balance@0.25",
        "balance@0.35",
        "balance@0.75",
        "balance@0.5",
        "balance@0.25/slack",
        "capacity/slack",
        "pure/edd",
        "off/spt",
        "pure",
        "off/slack",
    )
)
ARMS = _FIRST_ARMS + tuple(
    arm
    for order in _ORDERS
    for target in _TARGETS
    if (arm := Arm(target, order)) not in _FIRST_ARMS
)

_CORE_LABELS = frozenset(
    (
        "off",
        "off/edd",
        "off/slack",
        "off/mdd",
        "off/spt",
        "pure",
        "capacity",
        "capacity/edd",
        "balance@0.05",
        "balance@0.1",
        "balance@0.1/edd",
        "balance@0.1/slack",
        "balance@0.15",
        "balance@0.25",
        "balance@0.25/edd",
        "balance@0.25/slack",
        "balance@0.35",
        "balance@0.5",
        "balance@0.75",
        "balance@1.0",
    )
)


@dataclass(frozen=True, slots=True)
class GuidedCandidate:
    """bay 목표를 따라 만든 일정. 수리 단계의 입력이 된다."""

    objective: float
    label: str
    solution: dict
    assignment: tuple[int, ...]
    recoverable: float


@dataclass(frozen=True, slots=True)
class PortfolioResult:
    """가장 좋은 일정과 수리 후보."""

    source: str
    solution: dict | None
    objective: float | None
    label: str | None
    guided: tuple[GuidedCandidate, ...]
    completed_arms: int


_FORK: dict[str, Any] = {}


def _run_search_arm(prob_info: dict, policy: BuildPolicy, deadline: float):
    window = deadline - time.monotonic()
    result = search_priority_order(
        prob_info,
        policy=policy,
        deadline=deadline - max(2.0, window * 0.08),
        reserve_seconds=2.0,
        probes=policy.overflow_probes,
        orientation_limit=policy.orientation_limit,
    )
    return result.objective, result.solution


def _run_arm(index: int) -> tuple[int, float | None, dict | None]:
    """fork된 worker에서 조합 하나를 실행한다."""
    prob_info: dict = _FORK["prob_info"]
    policy: BuildPolicy = _FORK["policy"]
    deadline: float = _FORK["deadline"]
    arm = ARMS[index]
    try:
        if arm.target == "search":
            return index, *_run_search_arm(
                prob_info, policy, _FORK["search_deadline"]
            )
        options = policy.build_options(deadline=deadline)
        if arm.order_policy is not None:
            options["order_policy"] = arm.order_policy
        if arm.target != "off":
            options["target_bay_ids"] = dict(
                enumerate(_FORK["assignments"][arm.target])
            )
        solution = placements_to_solution(build_schedule(prob_info, **options))
    except Exception:
        return index, None, None
    outcome = validate_solution(prob_info, solution)
    if not outcome.feasible or outcome.objective is None:
        return index, None, None
    return index, float(outcome.objective), solution


def _solve_assignments(
    prob_info: dict,
    *,
    deadline: float,
    total_seconds: float,
    minimum_seconds: float,
) -> dict[str, tuple[int, ...]]:
    targets = sorted({arm.target for arm in ARMS} - {"off", "search"})
    budget = min(total_seconds, max(0.0, (deadline - time.monotonic()) * 0.3))
    solved: dict[str, tuple[int, ...]] = {}
    for target in targets:
        if time.monotonic() >= deadline:
            break
        assignment = solve_assignment_target(
            prob_info,
            target=target,
            time_limit=max(minimum_seconds, budget / len(targets)),
        ).assignment
        if assignment is not None:
            solved[target] = assignment
    return solved


def build_portfolio(
    prob_info: dict[str, Any],
    *,
    deadline: float,
    budget_seconds: float,
    workers: int,
    assignment_seconds: float,
    assignment_seconds_floor: float,
) -> PortfolioResult:
    """기본 일정을 하나 만든 뒤 남은 시간에 나머지 조합을 process pool로 돌린다."""
    policy = select_policy(prob_info, budget_seconds)
    best: tuple[float, str, dict] | None = None
    guided: list[tuple[float, str, dict, tuple[int, ...]]] = []
    completed = 0

    first_started = time.monotonic()
    _FORK.clear()
    _FORK.update(prob_info=prob_info, policy=policy, deadline=deadline)
    _, objective, solution = _run_arm(0)
    first_seconds = time.monotonic() - first_started
    if solution is not None:
        best = (objective, ARMS[0].label, solution)
        completed += 1

    def finish() -> PortfolioResult:
        _FORK.clear()
        return PortfolioResult(
            source="portfolio",
            solution=None if best is None else best[2],
            objective=None if best is None else best[0],
            label=None if best is None else best[1],
            guided=tuple(
                GuidedCandidate(*row, _recoverable(prob_info, row[2], row[3]))
                for row in sorted(guided, key=lambda row: row[0])
            ),
            completed_arms=completed,
        )

    def has_room() -> bool:
        return deadline - time.monotonic() > first_seconds * _POOL_HEADROOM

    if not has_room():
        return finish()
    assignments = _solve_assignments(
        prob_info,
        deadline=deadline,
        total_seconds=assignment_seconds,
        minimum_seconds=assignment_seconds_floor,
    )
    pending = [
        index
        for index, arm in enumerate(ARMS)
        if index > 0
        and (arm.target in ("off", "search") or arm.target in assignments)
    ]
    if not has_room():
        return finish()

    # 순서 탐색은 스스로 끝나지 않으므로 나머지 조합이 끝날 무렵에 멈추게 한다.
    rounds = -(-len(pending) // workers)
    search_end = time.monotonic() + first_seconds * max(rounds, _POOL_HEADROOM)
    _FORK.update(
        assignments=assignments,
        search_deadline=min(deadline, search_end),
    )
    pool = mp.get_context("fork").Pool(processes=workers)
    try:
        rows = pool.imap_unordered(_run_arm, pending)
        while (remaining := deadline - time.monotonic()) > 0.0:
            try:
                index, objective, solution = rows.next(timeout=remaining)
            except (mp.TimeoutError, StopIteration):
                break
            if solution is None:
                continue
            completed += 1
            arm = ARMS[index]
            if best is None or objective < best[0]:
                best = (objective, arm.label, solution)
            if arm.target in assignments:
                guided.append(
                    (objective, arm.label, solution, assignments[arm.target])
                )
    except Exception:
        # process 하나가 죽어도 그때까지 모은 일정은 쓸 수 있다.
        pass
    finally:
        pool.terminate()
        pool.join()
    return finish()


def _recoverable(
    prob_info: dict,
    solution: dict,
    assignment: tuple[int, ...],
) -> float:
    """목표 bay에서 벗어난 블록을 모두 되돌리면 줄어들 선호 손실."""
    rows = misplaced_blocks(
        prob_info, solution_to_placements(solution), dict(enumerate(assignment))
    )
    return float(sum(loss for loss, _ in rows))


def select_repair_candidates(
    portfolio: PortfolioResult,
    count: int,
) -> tuple[GuidedCandidate, ...]:
    """현재 값과 줄일 여지를 함께 보며 서로 다른 목표를 가진 후보를 앞에 둔다."""
    rows = portfolio.guided

    def upside(row: GuidedCandidate) -> float:
        return row.objective - row.recoverable

    ordered: list[GuidedCandidate] = []
    for group in (
        [row for row in rows if row.label in _CORE_LABELS],
        [row for row in rows if row.label not in _CORE_LABELS],
    ):
        if group:
            ordered.append(min(group, key=lambda row: (row.objective, row.label)))
    ordered.sort(key=lambda row: (upside(row), row.objective, row.label))
    ordered.extend(_alternate(rows, sorted(rows, key=upside)))
    return tuple({row.label: row for row in ordered}.values())[: max(0, count)]


def _alternate(by_objective, by_upside) -> list[GuidedCandidate]:
    """두 순위를 번갈아 읽되 같은 bay 목표가 반복되면 뒤로 미룬다."""
    merged: list[GuidedCandidate] = []
    labels: set[str] = set()
    families: set[str] = set()
    for allow_repeat in (False, True):
        for pair in zip(by_objective, by_upside, strict=True):
            for row in pair:
                family = row.label.split("/", 1)[0]
                if row.label in labels or (family in families and not allow_repeat):
                    continue
                labels.add(row.label)
                families.add(family)
                merged.append(row)
    return merged
