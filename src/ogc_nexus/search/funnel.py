"""지연 비용이 큰 instance를 위한 진화형 순서 탐색.

worker 셋은 얕은 탐색, 순서 섞기, 깊은 탐색을 차례로 거치며 후보를 좁힌다. 나머지
하나는 처음부터 깊은 탐색만 계속해 기준선을 지킨다.
"""

from __future__ import annotations

import concurrent.futures
import multiprocessing
import time
from collections.abc import Iterable
from dataclasses import dataclass

from ogc_nexus.construction.policy import BuildPolicy
from ogc_nexus.search.evolutionary import (
    breeding_specs,
    recheck_pairs,
    select_breeding_pairs,
)
from ogc_nexus.search.multistart import (
    TrajectoryOutcome,
    TrajectorySpec,
    elite_restart_specs,
    execute_generation,
    first_generation_specs,
    recheck_elites,
    recheck_trajectories,
    run_trajectory,
    select_best,
    select_restart_elites,
)
from ogc_nexus.search.placement_keys import sparse_placement_keys


_FUNNEL_WORKERS = 3
_BASE_FRACTION = 0.36
_BREEDING_FRACTION = 0.24
_MIN_BASE_SECONDS = 8.0
_MIN_BREEDING_SECONDS = 6.0
_MIN_DEEP_SECONDS = 9.0
_RETURN_MARGIN = 1.0


@dataclass(frozen=True, slots=True)
class FunnelResult:
    """탐색에서 얻은 가장 좋은 해와 세대별 탐색 이름."""

    solution: dict | None
    objective: float | None
    winner: str | None
    trajectories: tuple[str, ...]


def run_funnel(
    prob_info: dict,
    *,
    deadline: float,
    policy: BuildPolicy,
    steady_reserve_cap: float,
) -> FunnelResult:
    """process 4개로 단계별 탐색과 단일 깊은 탐색을 함께 돌린다."""
    deadline -= _RETURN_MARGIN
    # 구성 알고리즘이 모듈 전역 함수와 cache를 바꿔 쓰므로 깨끗한 process에서 시작한다.
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=_FUNNEL_WORKERS + 1,
        mp_context=multiprocessing.get_context("spawn"),
    ) as executor:
        steady = executor.submit(
            _run_steady_lane, prob_info, policy, deadline, steady_reserve_cap
        )
        staged = _run_stages(executor, prob_info, policy, deadline)
        try:
            steady_rows = recheck_trajectories(prob_info, steady.result())
        except Exception:
            steady_rows = ()
    winner = select_best(staged)
    steady_winner = select_best(steady_rows)
    if steady_winner is not None and (
        winner is None or steady_winner.objective < winner.objective
    ):
        winner = steady_winner
    return FunnelResult(
        solution=None if winner is None else winner.solution,
        objective=None if winner is None else winner.objective,
        winner=None if winner is None else winner.name,
        trajectories=tuple(row.name for row in (*staged, *steady_rows)),
    )


def _run_stages(
    executor: concurrent.futures.Executor,
    prob_info: dict,
    policy: BuildPolicy,
    deadline: float,
) -> tuple[TrajectoryOutcome, ...]:
    """얕은 탐색, 순서 섞기, 깊은 탐색 순서로 시간을 나눠 쓴다."""
    started = time.monotonic()
    available = max(0.0, deadline - started)
    if available < _MIN_BASE_SECONDS + _MIN_BREEDING_SECONDS + _MIN_DEEP_SECONDS:
        return ()
    base_seconds, breeding_seconds = _stage_seconds(available)

    base_specs = first_generation_specs(
        policy.orientation_limit, policy.expanded_orientation
    )
    base = execute_generation(
        executor,
        prob_info,
        policy,
        base_specs,
        deadline=min(deadline, started + base_seconds),
        probes=0,
        finalist_count=2,
    )

    breeding_deadline = min(deadline, time.monotonic() + breeding_seconds)
    specs = breeding_specs(
        recheck_pairs(prob_info, select_breeding_pairs(base)),
        generation=2,
        limit=_FUNNEL_WORKERS,
    )
    if not specs:
        parents = recheck_elites(prob_info, select_restart_elites(base))
        specs = elite_restart_specs(parents, generation=2)[:_FUNNEL_WORKERS]
    breeding: tuple[TrajectoryOutcome, ...] = ()
    if specs and breeding_deadline - time.monotonic() >= _MIN_BREEDING_SECONDS:
        breeding = execute_generation(
            executor,
            prob_info,
            policy,
            specs,
            deadline=breeding_deadline,
            probes=0,
            finalist_count=2,
        )

    deep: tuple[TrajectoryOutcome, ...] = ()
    if deadline - time.monotonic() >= _MIN_DEEP_SECONDS:
        deep = execute_generation(
            executor,
            prob_info,
            policy,
            _deep_specs(base_specs, base, breeding),
            deadline=deadline,
            probes=policy.overflow_probes,
            finalist_count=1,
        )
    return (*base, *breeding, *deep)


def _stage_seconds(available: float) -> tuple[float, float]:
    """깊은 탐색의 최소 시간이 남도록 앞 두 단계의 시간을 정한다."""
    base = max(_MIN_BASE_SECONDS, available * _BASE_FRACTION)
    breeding = max(_MIN_BREEDING_SECONDS, available * _BREEDING_FRACTION)
    excess = base + breeding + _MIN_DEEP_SECONDS - available
    if excess > 0.0:
        cut = min(excess, max(0.0, base - _MIN_BASE_SECONDS))
        base -= cut
        excess -= cut
        breeding -= min(excess, max(0.0, breeding - _MIN_BREEDING_SECONDS))
    return base, breeding


def _deep_specs(
    base_specs: tuple[TrajectorySpec, ...],
    base: Iterable[TrajectoryOutcome],
    breeding: Iterable[TrajectoryOutcome],
) -> tuple[TrajectorySpec, ...]:
    """깊은 탐색으로 넘길 출발점을 중복 없이 고른다."""
    selected: list[TrajectorySpec] = []
    seen: set[tuple] = set()

    def add(name: str, orientation_limit: int, ranks: dict[int, int] | None) -> None:
        signature = (
            orientation_limit,
            None if ranks is None else tuple(sorted(ranks.items())),
        )
        if signature in seen or len(selected) >= _FUNNEL_WORKERS:
            return
        seen.add(signature)
        selected.append(
            TrajectorySpec(
                name=name,
                generation=3,
                orientation_limit=orientation_limit,
                initial_ranks=ranks,
            )
        )

    # 앞 단계 결과가 나빠도 방향을 넓게 보는 기본 탐색 하나는 항상 넣는다.
    add("deep_expanded_baseline", base_specs[0].orientation_limit, None)

    ordered_base = sorted(base, key=lambda row: (row.objective, row.name))
    ordered_breeding = sorted(breeding, key=lambda row: (row.objective, row.name))
    if ordered_base:
        best = ordered_base[0]
        add(f"deep_base_{best.name}", best.orientation_limit, best.best_ranks)
    if ordered_breeding:
        best = ordered_breeding[0]
        add(f"deep_bred_{best.name}", best.orientation_limit, best.best_ranks)

    elites = sorted(
        (elite for row in (*ordered_breeding, *ordered_base) for elite in row.elites),
        key=lambda elite: (
            elite.objective,
            elite.obj1,
            elite.orientation_limit,
            elite.iteration,
        ),
    )
    # 1위는 위에서 이미 들어갔을 가능성이 높으므로 2위를 먼저 본다.
    order = (1, 0, *range(2, len(elites))) if len(elites) >= 2 else range(len(elites))
    for index in order:
        elite = elites[index]
        add(f"deep_elite_{index}", elite.orientation_limit, elite.ranks)

    for spec in base_specs:
        add(f"deep_baseline_{spec.name}", spec.orientation_limit, None)
    return tuple(selected)


def _run_steady_lane(
    prob_info: dict,
    policy: BuildPolicy,
    deadline: float,
    reserve_cap: float,
) -> tuple[TrajectoryOutcome, ...]:
    """깊은 탐색 하나를 오래 돌린 뒤 남은 시간에 자리 변형 둘을 시험한다."""
    total = max(0.0, deadline - time.monotonic())
    reserve = min(reserve_cap, max(15.0, total * 0.20), max(0.0, total - 25.0))

    def run(spec: TrajectorySpec, lane_deadline: float) -> TrajectoryOutcome:
        return run_trajectory(
            prob_info,
            policy,
            spec,
            deadline=lane_deadline,
            probes=policy.overflow_probes,
        )

    steady = run(
        TrajectorySpec("steady_native", 0, policy.orientation_limit),
        deadline - reserve,
    )
    outcomes = [steady]
    remaining = max(0.0, deadline - time.monotonic())
    if remaining < 4.0:
        return tuple(outcomes)

    n_blocks = len(prob_info["blocks"])
    keys = sparse_placement_keys(n_blocks, mutation_rate=0.01, seed=1006)
    outcomes.append(
        run(
            TrajectorySpec(
                "placement_first",
                1,
                policy.orientation_limit,
                placement_keys=keys,
            ),
            min(deadline, time.monotonic() + remaining * 0.44),
        )
    )
    if deadline - time.monotonic() < 3.0:
        return tuple(outcomes)

    outcomes.append(
        run(
            TrajectorySpec(
                "placement_second",
                2,
                policy.expanded_orientation
                if total >= 120.0
                else policy.orientation_limit,
                initial_ranks=steady.best_ranks,
                seed=17,
                initial_jitter=0.005,
                placement_keys={
                    **keys,
                    **sparse_placement_keys(
                        n_blocks, mutation_rate=0.005, seed=2017
                    ),
                },
            ),
            deadline,
        )
    )
    return tuple(outcomes)
