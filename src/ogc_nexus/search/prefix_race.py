"""첫 투입일의 순서, bay 배정, 탐색 깊이를 바꾼 일정 네 개를 경주시켜 기준 해를 고른다.

늦게 고치려 해도 초반에 써 버린 공간은 되돌릴 수 없다. 그래서 첫 묶음이 들어오는
날의 배치 순서를 바꾼 일정까지 함께 만들어 보고 가장 좋은 것을 남긴다.
"""

from __future__ import annotations

import math
import multiprocessing as mp
import time
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from ogc_nexus.construction import dense_bitset
from ogc_nexus.construction.insured import (
    FloorResult,
    build_with_insurance,
    lower_priority,
)
from ogc_nexus.construction.kernel_builder import build_schedule
from ogc_nexus.construction.policy import BuildPolicy, select_policy
from ogc_nexus.domain.codec import placements_to_solution
from ogc_nexus.optimization.assignment import footprint_area, solve_assignment_target
from ogc_nexus.optimization.small_cp import is_small_instance
from ogc_nexus.validation.official import validate_solution


_PRESSURE_THRESHOLD = 0.60
_ASSIGNMENT_SECONDS = 2.0
_FIRST_GROUP_SIZE = 3
_HEDGE_PREFERENCE_GAP = 5.0


@dataclass(frozen=True, slots=True)
class PrefixAction:
    """정해진 날짜의 배치 순서와, 필요하면 첫 블록의 bay를 바꾼다."""

    label: str
    day: int
    source: tuple[int, ...]
    target: tuple[int, ...]
    bay_fix: tuple[int, int] | None = None


@dataclass(frozen=True, slots=True)
class _Lane:
    label: str
    target: str | None = None
    action: PrefixAction | None = None
    insurance: bool = False


@dataclass(frozen=True, slots=True)
class _LaneOutcome:
    label: str
    solution: dict | None
    objective: float | None
    seconds: float


_FORK: dict[str, Any] = {}


def is_race_eligible(prob_info: dict) -> bool:
    """작업이 길고 지연 가중치가 큰 instance만 경주한다."""
    blocks = prob_info["blocks"]
    mean_processing = math.fsum(
        float(block["processing_time"]) for block in blocks
    ) / len(blocks)
    if mean_processing < 10.0 or prob_info["weights"]["w1"] < 1000.0:
        return False
    return not (len(blocks) >= 250 and mean_processing >= 15.0)


def _space_pressure(prob_info: dict) -> float:
    """블록이 필요로 하는 넓이와 일수를 bay가 줄 수 있는 양으로 나눈 값."""
    blocks = prob_info["blocks"]
    bays = prob_info["bays"]
    span = max(int(block["due_date"]) for block in blocks) - min(
        int(block["release_time"]) for block in blocks
    )
    capacity = math.fsum(float(bay["width"]) * float(bay["height"]) for bay in bays)
    demand = math.fsum(
        footprint_area(block) * int(block["processing_time"]) for block in blocks
    )
    return demand / (capacity * span)


def _first_group(prob_info: dict, policy: BuildPolicy) -> tuple[int, tuple[int, ...]]:
    """블록이 셋 이상 함께 풀리는 첫 날짜와 그날의 기본 배치 순서."""
    blocks = prob_info["blocks"]
    by_release: dict[int, list[int]] = {}
    for block_id, block in enumerate(blocks):
        by_release.setdefault(int(block["release_time"]), []).append(block_id)
    day = min(
        day for day, group in by_release.items() if len(group) >= _FIRST_GROUP_SIZE
    )
    boxes = tuple(
        dense_bitset._shape_boxes(block, include_geometry=False) for block in blocks
    )
    return day, tuple(
        sorted(
            by_release[day],
            key=lambda block_id: dense_bitset._order_key(
                blocks, boxes, block_id, policy.order_policy, day
            ),
        )
    )


def _root_hedge(prob_info: dict) -> tuple[int, int] | None:
    """첫날 블록이 하나뿐이고 손해가 작으면 두 번째로 선호하는 bay로 보낸다."""
    blocks = prob_info["blocks"]
    first_day = min(int(block["release_time"]) for block in blocks)
    roots = [
        block_id
        for block_id, block in enumerate(blocks)
        if int(block["release_time"]) == first_day
    ]
    if len(roots) != 1 or len(prob_info["bays"]) < 2:
        return None
    preferences = [float(value) for value in blocks[roots[0]]["bay_preferences"]]
    first, second = sorted(
        range(len(preferences)), key=lambda bay_id: (-preferences[bay_id], bay_id)
    )[:2]
    if preferences[first] - preferences[second] > _HEDGE_PREFERENCE_GAP:
        return None
    return roots[0], second


def _heavy_first_among_ties(
    prob_info: dict,
    order: Sequence[int],
) -> tuple[int, ...]:
    """작업일이 같은 블록끼리만 작업량이 큰 순서로 자리를 바꾼다."""
    blocks = prob_info["blocks"]
    result = list(order)
    positions: dict[int, list[int]] = {}
    for index, block_id in enumerate(order):
        processing = int(blocks[block_id]["processing_time"])
        positions.setdefault(processing, []).append(index)
    for indexes in positions.values():
        members = sorted(
            (order[index] for index in indexes),
            key=lambda block_id: (-int(blocks[block_id]["workload"]), block_id),
        )
        for index, block_id in zip(indexes, members, strict=True):
            result[index] = block_id
    return tuple(result)


def choose_action(
    prob_info: dict,
    day: int,
    source: tuple[int, ...],
) -> PrefixAction:
    """작업량이 가장 큰 블록 또는 가장 작은 블록을 맨 앞으로 옮긴다."""
    blocks = prob_info["blocks"]

    def front(block_id: int) -> tuple[int, ...]:
        return (block_id, *(value for value in source if value != block_id))

    heaviest = min(
        source, key=lambda block_id: (-int(blocks[block_id]["workload"]), block_id)
    )
    processing = {int(blocks[block_id]["processing_time"]) for block_id in source}
    hedge = _root_hedge(prob_info)
    if hedge is None and heaviest != source[0] and len(processing) == len(source):
        return PrefixAction("heaviest_first", day, source, front(heaviest))
    lightest = min(
        source, key=lambda block_id: (int(blocks[block_id]["workload"]), block_id)
    )
    return PrefixAction(
        "lightest_first",
        day,
        source,
        _heavy_first_among_ties(prob_info, front(lightest)),
        hedge,
    )


@contextmanager
def _applied(action: PrefixAction | None):
    """구성 알고리즘의 정렬 키와 자리 선택을 잠시 바꾼다."""
    order_key = dense_bitset._order_key
    choose = dense_bitset._choose_placement
    if action is not None:
        donors = dict(zip(action.target, action.source, strict=True))

        def fixed_order(blocks, boxes, block_id, order_policy, day):
            if day == action.day:
                block_id = donors.get(block_id, block_id)
            return order_key(blocks, boxes, block_id, order_policy, day)

        dense_bitset._order_key = fixed_order
        if action.bay_fix is not None:
            fixed_block, fixed_bay = action.bay_fix

            def fixed_choose(prob_info, block_id, *args, **kwargs):
                if block_id == fixed_block:
                    kwargs["target_bay_id"] = fixed_bay
                return choose(prob_info, block_id, *args, **kwargs)

            dense_bitset._choose_placement = fixed_choose
    try:
        yield
    finally:
        dense_bitset._order_key = order_key
        dense_bitset._choose_placement = choose


def _build_lane(lane: _Lane) -> tuple[dict, float] | None:
    prob_info = _FORK["prob_info"]
    options = _FORK["policy"].build_options(deadline=_FORK["deadline"])
    if lane.insurance:
        options["overflow_probes"] = 0
    if lane.target is not None:
        assigned = solve_assignment_target(
            prob_info, target=lane.target, time_limit=_ASSIGNMENT_SECONDS
        )
        if not assigned.proven_optimal:
            return None
        options["target_bay_ids"] = assigned.target_bay_ids()
    with _applied(lane.action):
        solution = placements_to_solution(build_schedule(prob_info, **options))
    outcome = validate_solution(prob_info, solution)
    if not outcome.feasible or outcome.objective is None:
        return None
    return solution, float(outcome.objective)


def _run_lane(lane: _Lane) -> _LaneOutcome:
    if lane.insurance:
        lower_priority()
    started = time.monotonic()
    try:
        built = _build_lane(lane)
    except Exception:
        built = None
    solution, objective = (None, None) if built is None else built
    return _LaneOutcome(lane.label, solution, objective, time.monotonic() - started)


def _race(
    lanes: Sequence[_Lane],
    *,
    deadline: float,
    grace_fraction: float,
    grace_cap: float,
) -> list[_LaneOutcome]:
    """기본 일정이 끝나면 나머지를 잠깐만 더 기다리고 멈춘다."""
    pool = mp.get_context("fork").Pool(processes=len(lanes))
    rows: list[_LaneOutcome] = []
    try:
        iterator = pool.imap_unordered(_run_lane, lanes)
        while len(rows) < len(lanes):
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                break
            try:
                row = iterator.next(timeout=remaining)
            except mp.TimeoutError:
                break
            rows.append(row)
            if row.label == "base":
                grace = min(max(1.0, grace_fraction * row.seconds), grace_cap)
                deadline = min(deadline, time.monotonic() + grace)
    finally:
        pool.terminate()
        pool.join()
    return rows


def _run_prefix_race(
    prob_info: dict,
    *,
    deadline: float,
    budget_seconds: float,
) -> FloorResult:
    policy = select_policy(prob_info, budget_seconds)
    day, source = _first_group(prob_info, policy)
    action = choose_action(prob_info, day, source)
    target = (
        "capacity"
        if len(prob_info["bays"]) <= 3
        or _space_pressure(prob_info) >= _PRESSURE_THRESHOLD
        else "balance@0.05"
    )
    combine = target != "capacity" and action.label == "heaviest_first"
    reordered = _Lane("reordered", action=action)
    guided = _Lane("guided", target=target, action=action if combine else None)
    # 목적함수가 같으면 앞에 있는 일정을 고른다.
    lanes = (
        _Lane("base"),
        *((guided, reordered) if combine else (reordered, guided)),
        _Lane("insurance", insurance=True),
    )
    _FORK.clear()
    _FORK.update(prob_info=prob_info, policy=policy, deadline=deadline)
    try:
        rows = _race(
            lanes,
            deadline=deadline,
            grace_fraction=0.12 if combine else 0.30,
            grace_cap=math.inf if combine else 7.0,
        )
    finally:
        _FORK.clear()

    labels = [lane.label for lane in lanes]
    winner = min(
        (row for row in rows if row.objective is not None),
        key=lambda row: (row.objective, labels.index(row.label)),
        default=None,
    )
    if winner is None:
        return FloorResult("prefix_race", None, None)
    return FloorResult(
        f"prefix_race/{winner.label}", winner.solution, winner.objective
    )


def build_race_floor(
    prob_info: dict,
    *,
    deadline: float,
    budget_seconds: float,
) -> FloorResult:
    """경주 대상이 아니거나 준비에 실패하면 보험이 딸린 단일 구성을 쓴다."""
    if not is_small_instance(prob_info) and is_race_eligible(prob_info):
        try:
            return _run_prefix_race(
                prob_info, deadline=deadline, budget_seconds=budget_seconds
            )
        except Exception:
            # 경주는 부가 시도이므로 실패하면 아래의 단일 구성으로 넘어간다.
            pass
    return build_with_insurance(
        prob_info, deadline=deadline, budget_seconds=budget_seconds
    )
