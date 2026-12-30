"""순서 탐색을 서로 다른 출발점에서 여러 process로 돌린다."""

from __future__ import annotations

import concurrent.futures
import functools
from collections.abc import Iterable
from dataclasses import dataclass, replace

from ogc_nexus.construction.kernel_builder import build_schedule
from ogc_nexus.construction.policy import BuildPolicy
from ogc_nexus.search.placement_keys import build_with_placement_keys
from ogc_nexus.search.priority import search_priority_order
from ogc_nexus.validation.official import validate_solution


_VERIFY_SECONDS = 1.0


@dataclass(frozen=True, slots=True)
class TrajectorySpec:
    """탐색 하나의 출발점과 설정."""

    name: str
    generation: int
    orientation_limit: int
    initial_ranks: dict[int, int] | None = None
    seed: int = 0
    initial_jitter: float = 0.0
    lexical_jitter: bool = True
    placement_keys: dict[int, float] | None = None


@dataclass(frozen=True, slots=True)
class Elite:
    """다음 세대의 부모가 될 수 있는 순서와 해."""

    iteration: int
    objective: float
    obj1: float
    ranks: dict[int, int]
    solution: dict
    orientation_limit: int


@dataclass(frozen=True, slots=True)
class TrajectoryOutcome:
    """탐색 하나의 결과. 실패하면 solution이 None이다."""

    name: str
    generation: int
    orientation_limit: int
    solution: dict | None = None
    objective: float | None = None
    obj1: float | None = None
    best_ranks: dict[int, int] | None = None
    iterations: int = 0
    elites: tuple[Elite, ...] = ()


def first_generation_specs(
    native_orientation: int,
    expanded_orientation: int,
) -> tuple[TrajectorySpec, ...]:
    """첫 세대. 방향을 더 보는 탐색 하나와 순서를 흔든 탐색 둘이다."""
    return tuple(
        TrajectorySpec(
            name=name,
            generation=1,
            orientation_limit=orientation,
            seed=seed,
            initial_jitter=jitter,
            lexical_jitter=False,
        )
        for name, orientation, seed, jitter in (
            ("expanded_j010_seed37", expanded_orientation, 37, 0.10),
            ("native_j010_seed37", native_orientation, 37, 0.10),
            ("native_j020_seed53", native_orientation, 53, 0.20),
        )
    )


def elite_restart_specs(
    elites: Iterable[Elite],
    generation: int,
) -> tuple[TrajectorySpec, ...]:
    """섞을 부모 쌍이 없을 때 상위 순서를 조금 흔들어 다시 출발한다."""
    parents = list(elites)[:3]
    if not parents:
        return ()
    while len(parents) < 3:
        parents.append(parents[0])
    plan = (
        ("elite0_j0005", parents[0], 17, 0.005),
        ("elite0_j005", parents[0], 37, 0.05),
        ("elite1_j000", parents[1], 0, 0.00),
        ("elite2_j005", parents[2], 37, 0.05),
    )
    return tuple(
        TrajectorySpec(
            name=name,
            generation=generation,
            orientation_limit=parent.orientation_limit,
            initial_ranks=dict(parent.ranks),
            seed=seed,
            initial_jitter=jitter,
        )
        for name, parent, seed, jitter in plan
    )


def run_trajectory(
    prob_info: dict,
    policy: BuildPolicy,
    spec: TrajectorySpec,
    *,
    deadline: float,
    probes: int,
    finalist_count: int = 1,
) -> TrajectoryOutcome:
    """worker process에서 탐색 하나를 끝까지 실행한다."""
    failed = TrajectoryOutcome(spec.name, spec.generation, spec.orientation_limit)
    builder = build_schedule
    if spec.placement_keys:
        builder = functools.partial(
            build_with_placement_keys,
            placement_keys=spec.placement_keys,
            builder=build_schedule,
        )
    try:
        result = search_priority_order(
            prob_info,
            policy=policy,
            deadline=deadline,
            reserve_seconds=_VERIFY_SECONDS,
            probes=probes,
            orientation_limit=spec.orientation_limit,
            finalist_count=finalist_count,
            screen_objective=True,
            initial_ranks=spec.initial_ranks,
            seed=spec.seed,
            initial_jitter=spec.initial_jitter,
            lexical_jitter=spec.lexical_jitter,
            builder=builder,
        )
    except Exception:
        return failed
    return replace(
        failed,
        solution=result.solution,
        objective=result.objective,
        obj1=result.obj1,
        best_ranks=result.best_ranks,
        iterations=result.iterations,
        elites=tuple(
            Elite(
                iteration=row.iteration,
                objective=row.objective,
                obj1=row.obj1,
                ranks=row.ranks,
                solution=row.solution,
                orientation_limit=spec.orientation_limit,
            )
            for row in result.finalists
        ),
    )


def execute_generation(
    executor: concurrent.futures.Executor,
    prob_info: dict,
    policy: BuildPolicy,
    specs: Iterable[TrajectorySpec],
    *,
    deadline: float,
    probes: int,
    finalist_count: int,
) -> tuple[TrajectoryOutcome, ...]:
    """한 세대를 동시에 돌리고 공식 채점을 통과한 결과를 이름 순으로 모은다."""
    futures = [
        executor.submit(
            run_trajectory,
            prob_info,
            policy,
            spec,
            deadline=deadline,
            probes=probes,
            finalist_count=finalist_count,
        )
        for spec in specs
    ]
    outcomes: list[TrajectoryOutcome] = []
    for future in concurrent.futures.as_completed(futures):
        try:
            outcomes.append(future.result())
        except Exception:
            continue
    outcomes.sort(key=lambda row: (row.generation, row.name))
    return recheck_trajectories(prob_info, outcomes)


def recheck_trajectories(
    prob_info: dict,
    trajectories: Iterable[TrajectoryOutcome],
) -> tuple[TrajectoryOutcome, ...]:
    """worker가 돌려준 해를 주 process에서 다시 채점하고 실패한 것은 버린다."""
    checked: list[TrajectoryOutcome] = []
    for row in trajectories:
        if row.solution is None:
            continue
        outcome = validate_solution(prob_info, row.solution)
        if not outcome.feasible or outcome.objective is None:
            continue
        checked.append(
            replace(
                row,
                objective=float(outcome.objective),
                obj1=float((outcome.result or {}).get("obj1", 0.0)),
            )
        )
    return tuple(checked)


def recheck_elites(
    prob_info: dict,
    elites: Iterable[Elite],
) -> tuple[Elite, ...]:
    """부모 후보를 다시 채점하고 실패한 것은 버린다."""
    checked: list[Elite] = []
    for elite in elites:
        outcome = validate_solution(prob_info, elite.solution)
        if not outcome.feasible or outcome.objective is None:
            continue
        checked.append(
            replace(
                elite,
                objective=float(outcome.objective),
                obj1=float((outcome.result or {}).get("obj1", 0.0)),
            )
        )
    return tuple(checked)


def select_best(
    trajectories: Iterable[TrajectoryOutcome],
) -> TrajectoryOutcome | None:
    """목적함수, 납기 지연, 세대, 이름 순으로 가장 좋은 결과를 고른다."""
    return min(
        trajectories,
        key=lambda row: (row.objective, row.obj1, row.generation, row.name),
        default=None,
    )


def select_restart_elites(
    trajectories: Iterable[TrajectoryOutcome],
    limit: int = 3,
) -> tuple[Elite, ...]:
    """서로 다른 순서를 가진 상위 후보를 고른다."""
    valid = sorted(
        (row for row in trajectories if row.elites),
        key=lambda row: (row.objective, row.name),
    )
    if not valid:
        return ()

    candidates: list[Elite] = []
    candidates.extend(valid[0].elites[:2])
    candidates.extend(row.elites[0] for row in valid[1:])
    candidates.extend(elite for row in valid for elite in row.elites[2:])

    selected: list[Elite] = []
    seen: set[tuple] = set()
    for elite in candidates:
        signature = tuple(sorted(elite.ranks.items()))
        if signature in seen:
            continue
        seen.add(signature)
        selected.append(elite)
        if len(selected) >= limit:
            break
    return tuple(selected)
