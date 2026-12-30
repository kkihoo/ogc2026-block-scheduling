"""선호하는 bay에서 밀려난 블록을 하나씩 목표 bay로 옮긴다."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, replace

from ogc_nexus.domain.codec import placements_to_solution, solution_to_placements
from ogc_nexus.domain.types import Placement
from ogc_nexus.geometry.candidates import integer_candidate_coordinates, shape_geometry
from utils import Bay, Block


_MAX_CHECKS = 400
_TIMES_PER_BLOCK = 6
_COORDINATES_PER_ORIENTATION = 24
_FITS_PER_TIME = 6
_ORIENTATION_LIMIT = 2
_SCAN_FITS = 3


@dataclass(frozen=True, slots=True)
class RepairResult:
    """수리한 해와 받아들인 이동 횟수."""

    solution: dict
    objective: float
    moves: int
    elapsed: float


def _preference_loss(prob_info: dict, block_id: int, bay_id: int) -> int:
    preferences = prob_info["blocks"][block_id]["bay_preferences"]
    return int(max(preferences) - preferences[bay_id])


def misplaced_blocks(
    prob_info: dict,
    placements: dict[int, Placement],
    target_bay_ids: dict[int, int],
) -> tuple[tuple[int, int], ...]:
    """목표 bay로 옮기면 선호 손실이 줄어드는 블록을 이득이 큰 순서로 돌려준다."""
    w3 = prob_info["weights"]["w3"]
    rows: list[tuple[int, int]] = []
    for block_id, target in target_bay_ids.items():
        placement = placements.get(block_id)
        if placement is None or placement.bay_id == target:
            continue
        recoverable = _preference_loss(
            prob_info, block_id, placement.bay_id
        ) - _preference_loss(prob_info, block_id, target)
        if recoverable > 0:
            rows.append((int(w3 * recoverable), block_id))
    rows.sort(key=lambda row: (-row[0], row[1]))
    return tuple(rows)


def _residents(
    prob_info: dict,
    placements: dict[int, Placement],
    *,
    bay_id: int,
    start: int,
    end: int,
    exclude: int,
) -> list[Block]:
    return [
        Block(
            block_id=block_id,
            block_data=prob_info["blocks"][block_id],
            x=placement.x,
            y=placement.y,
            orient_idx=placement.shape_idx,
        )
        for block_id, placement in placements.items()
        if block_id != exclude
        and placement.bay_id == bay_id
        and placement.entry_time < end
        and start < placement.exit_time
    ]


def _candidate_entry_times(
    prob_info: dict,
    placements: dict[int, Placement],
    *,
    block_id: int,
    target_bay: int,
) -> tuple[int, ...]:
    """원래 투입일, 그다음 목표 bay에서 다른 블록이 나가는 날을 시험한다."""
    placement = placements[block_id]
    block = prob_info["blocks"][block_id]
    release = int(block["release_time"])
    last_on_time = int(block["due_date"]) - (
        placement.exit_time - placement.entry_time
    )
    frees = sorted(
        {
            other.exit_time
            for other_id, other in placements.items()
            if other_id != block_id
            and other.bay_id == target_bay
            and other.exit_time > placement.entry_time
            and other.exit_time >= release
        }
    )
    times = [placement.entry_time] if placement.entry_time >= release else []
    times.extend(day for day in frees if day <= last_on_time)
    times.extend(day for day in frees if day > last_on_time)
    return tuple(times[:_TIMES_PER_BLOCK])


def _scan_fits(
    prob_info: dict,
    *,
    block_id: int,
    bay: Bay,
    residents: list[Block],
    deadline: float,
    check_entry: Callable[..., list],
) -> list[tuple[int, int, int]]:
    """모든 정수 좌표를 훑어 들어갈 자리를 찾는다."""
    block_data = prob_info["blocks"][block_id]
    found: list[tuple[int, int, int]] = []
    for shape_idx, shape in enumerate(block_data["shape"]):
        bounds = shape_geometry(shape).bounds
        x_lower = math.ceil(-bounds.min_x)
        x_upper = math.floor(bay.width - bounds.max_x)
        y_lower = math.ceil(-bounds.min_y)
        y_upper = math.floor(bay.height - bounds.max_y)
        for x in range(x_lower, x_upper + 1):
            if time.monotonic() >= deadline or len(found) >= _SCAN_FITS:
                return found
            for y in range(y_lower, y_upper + 1):
                block = Block(
                    block_id=block_id,
                    block_data=block_data,
                    x=x,
                    y=y,
                    orient_idx=shape_idx,
                )
                if _is_clear(check_entry, bay, residents, block):
                    found.append((x, y, shape_idx))
                    break
    return found


def _is_clear(check_entry, bay: Bay, residents: list[Block], block: Block) -> bool:
    try:
        return not check_entry(bay, residents, block, fast=True)
    except Exception:
        return False


def _find_fits(
    prob_info: dict,
    *,
    block_id: int,
    bay: Bay,
    residents: list[Block],
    check_entry: Callable[..., list],
) -> list[tuple[int, int, int]]:
    block_data = prob_info["blocks"][block_id]
    fits: list[tuple[int, int, int]] = []
    for shape_idx, shape in enumerate(block_data["shape"][:_ORIENTATION_LIMIT]):
        for x, y in integer_candidate_coordinates(
            shape, bay, residents, limit=_COORDINATES_PER_ORIENTATION
        ):
            block = Block(
                block_id=block_id,
                block_data=block_data,
                x=x,
                y=y,
                orient_idx=shape_idx,
            )
            if _is_clear(check_entry, bay, residents, block):
                fits.append((x, y, shape_idx))
                if len(fits) >= _FITS_PER_TIME:
                    return fits
    return fits


def relocate_to_targets(
    prob_info: dict,
    solution: dict,
    target_bay_ids: dict[int, int],
    *,
    deadline: float,
    validate: Callable[[dict, dict], object],
    check_entry: Callable[..., list],
) -> RepairResult:
    """블록을 하나씩 옮겨 보고 공식 목적함수가 줄어든 이동만 받아들인다."""
    started = time.monotonic()
    base = validate(prob_info, solution)
    if not base.feasible or base.objective is None:
        raise ValueError("repair needs a feasible solution")

    placements = solution_to_placements(solution)
    best_solution = solution
    best_objective = float(base.objective)
    checks = 1
    moves = 0
    bays = [Bay.from_dict(data, index) for index, data in enumerate(prob_info["bays"])]

    def exhausted() -> bool:
        return time.monotonic() >= deadline or checks >= _MAX_CHECKS

    def improve(block_id: int) -> tuple[dict, dict, float] | None:
        nonlocal checks
        target_bay = target_bay_ids[block_id]
        placement = placements[block_id]
        duration = placement.exit_time - placement.entry_time
        for entry_time in _candidate_entry_times(
            prob_info, placements, block_id=block_id, target_bay=target_bay
        ):
            if time.monotonic() >= deadline:
                return None
            residents = _residents(
                prob_info,
                placements,
                bay_id=target_bay,
                start=entry_time,
                end=entry_time + duration,
                exclude=block_id,
            )
            fits = _find_fits(
                prob_info,
                block_id=block_id,
                bay=bays[target_bay],
                residents=residents,
                check_entry=check_entry,
            )
            # 원래 투입일이면 지연이 늘지 않으므로 자리를 끝까지 찾아볼 가치가 있다.
            if not fits and entry_time == placement.entry_time:
                fits = _scan_fits(
                    prob_info,
                    block_id=block_id,
                    bay=bays[target_bay],
                    residents=residents,
                    deadline=deadline,
                    check_entry=check_entry,
                )
            for x, y, shape_idx in fits:
                if exhausted():
                    break
                trial = dict(placements)
                trial[block_id] = replace(
                    placement,
                    bay_id=target_bay,
                    x=x,
                    y=y,
                    shape_idx=shape_idx,
                    entry_time=entry_time,
                    exit_time=entry_time + duration,
                )
                candidate = placements_to_solution(trial.values())
                outcome = validate(prob_info, candidate)
                checks += 1
                if (
                    outcome.feasible
                    and outcome.objective is not None
                    and float(outcome.objective) < best_objective
                ):
                    return trial, candidate, float(outcome.objective)
        return None

    for _, block_id in misplaced_blocks(prob_info, placements, target_bay_ids):
        if exhausted():
            break
        improved = improve(block_id)
        if improved is not None:
            placements, best_solution, best_objective = improved
            moves += 1

    return RepairResult(
        solution=best_solution,
        objective=best_objective,
        moves=moves,
        elapsed=time.monotonic() - started,
    )
