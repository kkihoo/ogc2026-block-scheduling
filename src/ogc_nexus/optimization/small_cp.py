"""작은 instance 전체를 CP-SAT 하나로 푼다."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass

from ortools.sat.python import cp_model

from ogc_nexus.domain.codec import placements_to_solution, solution_to_placements
from ogc_nexus.domain.types import Placement
from ogc_nexus.validation.official import validate_solution


MINIMUM_SECONDS = 2.0
_WORKERS = 4
_ASSIGNMENT_SECONDS_CAP = 1.5
_ASSIGNMENT_FRACTION = 0.18
_RETURN_RESERVE = 0.35
_SCALE = 10_000


class SmallCpError(RuntimeError):
    """정수 모델로 옮길 수 없는 입력."""


class _DeadlineExpired(SmallCpError):
    pass


@dataclass(frozen=True, slots=True)
class _Mode:
    """블록 하나를 어느 bay에 어느 방향으로 둘지와 그때의 좌표 범위."""

    bay: int
    orient: int
    x_low: int
    x_high: int
    y_low: int
    y_high: int
    left_offset: int
    bottom_offset: int
    width: int
    height: int


@dataclass(frozen=True, slots=True)
class AssignmentCertificate:
    """최적으로 증명된 bay 배정과 전체 목적함수의 하한."""

    assignment: tuple[int, ...]
    lower_bound: float


def _remaining(deadline: float, reserve: float = 0.0) -> float:
    value = float(deadline) - time.monotonic() - float(reserve)
    if value <= 0.0:
        raise _DeadlineExpired("small-instance CP deadline expired")
    return value


def _exact_integer(value: object, name: str) -> int:
    if isinstance(value, bool):
        raise SmallCpError(f"{name} must not be boolean")
    try:
        floating = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise SmallCpError(f"{name} must be numeric") from exc
    if not math.isfinite(floating) or not floating.is_integer():
        raise SmallCpError(f"{name} must be a finite integer")
    return int(floating)


def _scaled_floor(value: float) -> int:
    return math.floor(float(value) * _SCALE + 1e-7)


def _scaled_ceil(value: float) -> int:
    return math.ceil(float(value) * _SCALE - 1e-7)


def _bbox(block: dict, orient: int) -> tuple[float, float, float, float]:
    xs: list[float] = []
    ys: list[float] = []
    for layer in block["shape"][orient]["layers"]:
        if layer is None:
            continue
        for x_value, y_value in layer:
            xs.append(float(x_value))
            ys.append(float(y_value))
    if not xs:
        raise SmallCpError(f"orientation {orient} has no polygon vertices")
    return min(xs), min(ys), max(xs), max(ys)


def _build_modes(prob_info: dict) -> tuple[tuple[_Mode, ...], ...]:
    """블록마다 가능한 (bay, 방향)을 모으고 더 큰 직사각형만 차지하는 방향은 뺀다."""
    all_modes: list[tuple[_Mode, ...]] = []
    for block_id, block in enumerate(prob_info["blocks"]):
        block_modes: list[_Mode] = []
        for bay_id, bay in enumerate(prob_info["bays"]):
            unique: dict[tuple[int, ...], _Mode] = {}
            for orient in range(len(block["shape"])):
                min_x, min_y, max_x, max_y = _bbox(block, orient)
                x_low = math.ceil(-min_x - 1e-9)
                x_high = math.floor(float(bay["width"]) - max_x + 1e-9)
                y_low = math.ceil(-min_y - 1e-9)
                y_high = math.floor(float(bay["height"]) - max_y + 1e-9)
                if x_low > x_high or y_low > y_high:
                    continue
                left_offset = _scaled_floor(min_x)
                bottom_offset = _scaled_floor(min_y)
                mode = _Mode(
                    bay=bay_id,
                    orient=orient,
                    x_low=int(x_low),
                    x_high=int(x_high),
                    y_low=int(y_low),
                    y_high=int(y_high),
                    left_offset=left_offset,
                    bottom_offset=bottom_offset,
                    width=max(1, _scaled_ceil(max_x) - left_offset),
                    height=max(1, _scaled_ceil(max_y) - bottom_offset),
                )
                signature = (
                    mode.x_low,
                    mode.x_high,
                    mode.y_low,
                    mode.y_high,
                    mode.left_offset,
                    mode.bottom_offset,
                    mode.width,
                    mode.height,
                )
                previous = unique.get(signature)
                if previous is None or mode.orient < previous.orient:
                    unique[signature] = mode
            candidates = sorted(
                unique.values(),
                key=lambda item: (item.width * item.height, item.width, item.orient),
            )
            kept = [
                mode
                for mode in candidates
                if not any(
                    other.width <= mode.width
                    and other.height <= mode.height
                    and (
                        other.width < mode.width
                        or other.height < mode.height
                    )
                    for other in candidates
                )
            ]
            block_modes.extend(kept or candidates[:1])
        if not block_modes:
            raise SmallCpError(f"block {block_id} has no integer-anchor fit")
        all_modes.append(tuple(block_modes))
    return tuple(all_modes)


def _assignment_inputs(
    prob_info: dict,
    modes: Sequence[Sequence[_Mode]],
) -> tuple[
    tuple[tuple[int, ...], ...],
    tuple[int, ...],
    tuple[tuple[int, ...], ...],
    tuple[int, ...],
    tuple[int, int, int],
]:
    blocks = prob_info["blocks"]
    compatible = tuple(
        tuple(sorted({mode.bay for mode in block_modes}))
        for block_modes in modes
    )
    workload = tuple(
        _exact_integer(block["workload"], f"block {block_id} workload")
        for block_id, block in enumerate(blocks)
    )
    preferences: list[tuple[int, ...]] = []
    maxima: list[int] = []
    for block_id, block in enumerate(blocks):
        values = tuple(
            _exact_integer(value, f"block {block_id} bay preference")
            for value in block["bay_preferences"]
        )
        if len(values) != len(prob_info["bays"]):
            raise SmallCpError(f"block {block_id} preference length mismatch")
        preferences.append(values)
        maxima.append(max(values))
    weights = prob_info.get("weights", {})
    weight_values = tuple(
        _exact_integer(weights.get(name, 1), name)
        for name in ("w1", "w2", "w3")
    )
    return (
        compatible,
        workload,
        tuple(preferences),
        tuple(maxima),
        weight_values,
    )


def certified_assignment_plan(
    prob_info: dict,
    modes: Sequence[Sequence[_Mode]],
    reference_assignment: Sequence[int],
    *,
    seconds: float,
) -> AssignmentCertificate | None:
    """부하와 선호 손실의 최솟값을 증명하고, 그중 현재 해와 가장 가까운 배정을 고른다.

    납기 지연은 아무리 잘해도 피할 수 없는 양을 더하므로 결과가 전체 하한이 된다.
    """
    started = time.monotonic()
    compatible, workload, preferences, pref_max, weights = _assignment_inputs(
        prob_info, modes
    )
    n_blocks = len(prob_info["blocks"])
    n_bays = len(prob_info["bays"])

    model = cp_model.CpModel()
    choose: dict[tuple[int, int], object] = {}
    for block_id, bays in enumerate(compatible):
        if not bays:
            raise SmallCpError(f"block {block_id} has no compatible bay")
        literals = []
        for bay_id in bays:
            literal = model.NewBoolVar(f"assign_{block_id}_{bay_id}")
            choose[(block_id, bay_id)] = literal
            literals.append(literal)
        model.AddExactlyOne(literals)

    if n_bays < 2:
        balance = model.NewConstant(0)
        balance_scale = 1
    else:
        bay_areas = [
            _exact_integer(bay["width"], f"bay {bay_id} width")
            * _exact_integer(bay["height"], f"bay {bay_id} height")
            for bay_id, bay in enumerate(prob_info["bays"])
        ]
        if any(area <= 0 for area in bay_areas):
            raise SmallCpError("bay areas must be positive")
        area_lcm = math.lcm(*bay_areas)
        area_sum = sum(bay_areas)
        balance_scale = n_bays * area_lcm
        coefficients = [area_sum * area_lcm // area for area in bay_areas]
        normalized_upper = max(coefficients) * sum(workload)
        normalized = []
        for bay_id in range(n_bays):
            variable = model.NewIntVar(
                0, normalized_upper, f"normalized_load_{bay_id}"
            )
            model.Add(
                variable
                == sum(
                    coefficients[bay_id]
                    * workload[block_id]
                    * choose[(block_id, bay_id)]
                    for block_id in range(n_blocks)
                    if (block_id, bay_id) in choose
                )
            )
            normalized.append(variable)
        maximum = model.NewIntVar(0, normalized_upper, "load_max")
        minimum = model.NewIntVar(0, normalized_upper, "load_min")
        model.AddMaxEquality(maximum, normalized)
        model.AddMinEquality(minimum, normalized)
        scaled_range = model.NewIntVar(0, normalized_upper, "scaled_range")
        model.Add(scaled_range == maximum - minimum)
        balance = model.NewIntVar(
            0, normalized_upper // balance_scale + 1, "official_balance"
        )
        model.Add(scaled_range >= balance * balance_scale)
        model.Add(
            scaled_range <= balance * balance_scale + balance_scale - 1
        )

    preference_upper = sum(
        pref_max[block_id]
        - min(preferences[block_id][bay] for bay in compatible[block_id])
        for block_id in range(n_blocks)
    )
    preference = model.NewIntVar(
        0, max(0, preference_upper), "preference_loss"
    )
    model.Add(
        preference
        == sum(
            (
                pref_max[block_id]
                - preferences[block_id][bay_id]
            )
            * choose[(block_id, bay_id)]
            for block_id in range(n_blocks)
            for bay_id in compatible[block_id]
        )
    )
    _w1, w2, w3 = weights
    assignment_objective = w2 * balance + w3 * preference
    model.Minimize(assignment_objective)

    primary = cp_model.CpSolver()
    primary.parameters.max_time_in_seconds = max(0.05, 0.65 * seconds)
    primary.parameters.num_search_workers = 1
    primary.parameters.random_seed = 20266721
    if primary.Solve(model) != cp_model.OPTIMAL:
        return None
    optimum = int(round(primary.ObjectiveValue()))
    primary_assignment = tuple(
        next(
            bay_id
            for bay_id in compatible[block_id]
            if primary.Value(choose[(block_id, bay_id)])
        )
        for block_id in range(n_blocks)
    )

    selected_assignment = primary_assignment
    elapsed = time.monotonic() - started
    if seconds - elapsed >= 0.05:
        model.Add(assignment_objective == optimum)
        moves = []
        for block_id, raw_bay in enumerate(reference_assignment):
            bay_id = int(raw_bay)
            variable = choose.get((block_id, bay_id))
            moves.append(1 if variable is None else 1 - variable)
        hamming = sum(moves)
        model.Minimize(hamming)
        for block_id, bay_id in enumerate(primary_assignment):
            for candidate_bay in compatible[block_id]:
                model.AddHint(
                    choose[(block_id, candidate_bay)],
                    int(candidate_bay == bay_id),
                )
        nearest = cp_model.CpSolver()
        nearest.parameters.max_time_in_seconds = max(
            0.05, seconds - elapsed
        )
        nearest.parameters.num_search_workers = 1
        nearest.parameters.random_seed = 20267721
        if nearest.Solve(model) in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            selected_assignment = tuple(
                next(
                    bay_id
                    for bay_id in compatible[block_id]
                    if nearest.Value(choose[(block_id, bay_id)])
                )
                for block_id in range(n_blocks)
            )

    blocks = prob_info["blocks"]
    unavoidable = sum(
        max(
            0,
            _exact_integer(block["release_time"], "release_time")
            + _exact_integer(block["processing_time"], "processing_time")
            - _exact_integer(block["due_date"], "due_date"),
        )
        for block in blocks
    )
    return AssignmentCertificate(
        assignment=selected_assignment,
        lower_bound=float(weights[0] * unavoidable + optimum),
    )


def _mode_for_hint(
    choices: Sequence[_Mode],
    placement: Placement,
) -> tuple[_Mode, int, int]:
    exact = next(
        (
            mode
            for mode in choices
            if mode.orient == placement.shape_idx
            and mode.x_low <= placement.x <= mode.x_high
            and mode.y_low <= placement.y <= mode.y_high
        ),
        None,
    )
    mode = exact if exact is not None else min(
        choices,
        key=lambda item: (
            item.width * item.height,
            item.width,
            item.height,
            item.orient,
        ),
    )
    x = min(max(placement.x, mode.x_low), mode.x_high)
    y = min(max(placement.y, mode.y_low), mode.y_high)
    return mode, x, y


def _whole_instance_cp(
    prob_info: dict,
    placements: dict[int, Placement],
    modes: Sequence[Sequence[_Mode]],
    certificate: AssignmentCertificate,
    *,
    deadline: float,
) -> tuple[Placement, ...] | None:
    """bay 배정을 고정하고 좌표, 방향, 날짜를 한 모델에서 정해 지연을 줄인다.

    같은 bay의 두 블록은 외접 사각형이 떨어져 있거나 머무는 기간이 겹치지 않아야 한다.
    """
    blocks = prob_info["blocks"]
    n_blocks = len(blocks)
    horizon = max(
        max((int(block["due_date"]) for block in blocks), default=0),
        max((int(block["release_time"]) for block in blocks), default=0),
    ) + sum(int(block["processing_time"]) for block in blocks)
    model = cp_model.CpModel()
    starts: list[object] = []
    ends: list[object] = []
    tardy: list[object] = []
    origins_x: list[object] = []
    origins_y: list[object] = []
    lefts: list[object] = []
    rights: list[object] = []
    bottoms: list[object] = []
    tops: list[object] = []
    choose: dict[tuple[int, int], object] = {}
    target_modes: list[tuple[_Mode, ...]] = []
    hint_modes: list[_Mode] = []
    hint_xs: list[int] = []
    hint_ys: list[int] = []

    for block_id, block in enumerate(blocks):
        release = int(block["release_time"])
        processing = int(block["processing_time"])
        due = int(block["due_date"])
        target_bay = certificate.assignment[block_id]
        choices = tuple(
            mode for mode in modes[block_id] if mode.bay == target_bay
        )
        if not choices:
            return None
        target_modes.append(choices)
        start_var = model.NewIntVar(
            release, horizon - processing, f"entry_{block_id}"
        )
        end_var = model.NewIntVar(
            release + processing, horizon, f"exit_{block_id}"
        )
        model.Add(end_var >= start_var + processing)
        late_var = model.NewIntVar(
            0, max(0, horizon - due), f"tardy_{block_id}"
        )
        model.AddMaxEquality(late_var, [0, end_var - due])
        placement = placements[block_id]
        model.AddHint(start_var, placement.entry_time)
        model.AddHint(end_var, placement.exit_time)
        starts.append(start_var)
        ends.append(end_var)
        tardy.append(late_var)

        x_low = min(mode.x_low for mode in choices)
        x_high = max(mode.x_high for mode in choices)
        y_low = min(mode.y_low for mode in choices)
        y_high = max(mode.y_high for mode in choices)
        x_var = model.NewIntVar(x_low, x_high, f"x_{block_id}")
        y_var = model.NewIntVar(y_low, y_high, f"y_{block_id}")
        left_low = min(
            mode.x_low * _SCALE + mode.left_offset for mode in choices
        )
        left_high = max(
            mode.x_high * _SCALE + mode.left_offset for mode in choices
        )
        right_low = min(
            mode.x_low * _SCALE + mode.left_offset + mode.width
            for mode in choices
        )
        right_high = max(
            mode.x_high * _SCALE + mode.left_offset + mode.width
            for mode in choices
        )
        bottom_low = min(
            mode.y_low * _SCALE + mode.bottom_offset for mode in choices
        )
        bottom_high = max(
            mode.y_high * _SCALE + mode.bottom_offset for mode in choices
        )
        top_low = min(
            mode.y_low * _SCALE + mode.bottom_offset + mode.height
            for mode in choices
        )
        top_high = max(
            mode.y_high * _SCALE + mode.bottom_offset + mode.height
            for mode in choices
        )
        left_var = model.NewIntVar(left_low, left_high, f"left_{block_id}")
        right_var = model.NewIntVar(right_low, right_high, f"right_{block_id}")
        bottom_var = model.NewIntVar(
            bottom_low, bottom_high, f"bottom_{block_id}"
        )
        top_var = model.NewIntVar(top_low, top_high, f"top_{block_id}")
        origins_x.append(x_var)
        origins_y.append(y_var)
        lefts.append(left_var)
        rights.append(right_var)
        bottoms.append(bottom_var)
        tops.append(top_var)

        hint_mode, hint_x, hint_y = _mode_for_hint(
            choices, placement
        )
        hint_modes.append(hint_mode)
        hint_xs.append(hint_x)
        hint_ys.append(hint_y)
        model.AddHint(x_var, hint_x)
        model.AddHint(y_var, hint_y)
        literals = []
        for mode_index, mode in enumerate(choices):
            active = model.NewBoolVar(
                f"mode_{block_id}_{target_bay}_{mode.orient}_{mode_index}"
            )
            choose[(block_id, mode_index)] = active
            literals.append(active)
            model.Add(x_var >= mode.x_low).OnlyEnforceIf(active)
            model.Add(x_var <= mode.x_high).OnlyEnforceIf(active)
            model.Add(y_var >= mode.y_low).OnlyEnforceIf(active)
            model.Add(y_var <= mode.y_high).OnlyEnforceIf(active)
            model.Add(
                left_var == x_var * _SCALE + mode.left_offset
            ).OnlyEnforceIf(active)
            model.Add(right_var == left_var + mode.width).OnlyEnforceIf(active)
            model.Add(
                bottom_var == y_var * _SCALE + mode.bottom_offset
            ).OnlyEnforceIf(active)
            model.Add(top_var == bottom_var + mode.height).OnlyEnforceIf(active)
            model.AddHint(active, int(mode == hint_mode))
        model.AddExactlyOne(literals)

    for first in range(n_blocks):
        for second in range(first + 1, n_blocks):
            if certificate.assignment[first] != certificate.assignment[second]:
                continue
            first_left = model.NewBoolVar(f"left_{first}_{second}")
            second_left = model.NewBoolVar(f"left_{second}_{first}")
            first_below = model.NewBoolVar(f"below_{first}_{second}")
            second_below = model.NewBoolVar(f"below_{second}_{first}")
            first_time = model.NewBoolVar(f"time_{first}_{second}")
            second_time = model.NewBoolVar(f"time_{second}_{first}")
            model.Add(rights[first] <= lefts[second]).OnlyEnforceIf(first_left)
            model.Add(rights[second] <= lefts[first]).OnlyEnforceIf(second_left)
            model.Add(tops[first] <= bottoms[second]).OnlyEnforceIf(first_below)
            model.Add(tops[second] <= bottoms[first]).OnlyEnforceIf(second_below)
            model.Add(ends[first] <= starts[second]).OnlyEnforceIf(first_time)
            model.Add(ends[second] <= starts[first]).OnlyEnforceIf(second_time)
            alternatives = (
                first_left,
                second_left,
                first_below,
                second_below,
                first_time,
                second_time,
            )
            model.AddBoolOr(alternatives)

            first_mode = hint_modes[first]
            second_mode = hint_modes[second]
            first_box = (
                hint_xs[first] * _SCALE + first_mode.left_offset,
                hint_ys[first] * _SCALE + first_mode.bottom_offset,
            )
            second_box = (
                hint_xs[second] * _SCALE + second_mode.left_offset,
                hint_ys[second] * _SCALE + second_mode.bottom_offset,
            )
            hints = (
                first_box[0] + first_mode.width <= second_box[0],
                second_box[0] + second_mode.width <= first_box[0],
                first_box[1] + first_mode.height <= second_box[1],
                second_box[1] + second_mode.height <= first_box[1],
                placements[first].exit_time <= placements[second].entry_time,
                placements[second].exit_time <= placements[first].entry_time,
            )
            if any(hints):
                selected = hints.index(True)
                for index, variable in enumerate(alternatives):
                    model.AddHint(variable, int(index == selected))

    incumbent_tardiness = sum(
        max(0, placements[block_id].exit_time - int(blocks[block_id]["due_date"]))
        for block_id in range(n_blocks)
    )
    model.Add(sum(tardy) <= incumbent_tardiness)
    model.Minimize(sum(tardy))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = max(
        0.05, _remaining(deadline, _RETURN_RESERVE)
    )
    solver.parameters.num_search_workers = _WORKERS
    solver.parameters.random_seed = 20260721
    if solver.Solve(model) not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None

    decisions: list[Placement] = []
    for block_id, choices in enumerate(target_modes):
        selected_mode = next(
            (
                mode
                for mode_index, mode in enumerate(choices)
                if solver.Value(choose[(block_id, mode_index)])
            ),
            None,
        )
        if selected_mode is None:
            return None
        decisions.append(
            Placement(
                block_id=block_id,
                bay_id=selected_mode.bay,
                x=int(solver.Value(origins_x[block_id])),
                y=int(solver.Value(origins_y[block_id])),
                shape_idx=selected_mode.orient,
                entry_time=int(solver.Value(starts[block_id])),
                exit_time=int(solver.Value(ends[block_id])),
            )
        )
    return tuple(decisions)


def is_small_instance(prob_info: dict) -> bool:
    """평균 작업일이 짧고 블록 쌍이 적어 전체를 한 모델로 풀 수 있는지 본다."""
    blocks = prob_info["blocks"]
    if not blocks:
        return False
    average_processing = sum(
        float(block["processing_time"]) for block in blocks
    ) / len(blocks)
    if average_processing >= 10.0:
        return False
    return len(blocks) <= 100 or (
        len(blocks) == 150 and len(prob_info["bays"]) == 2
    )


def refine_small_instance(
    prob_info: dict,
    incumbent: dict,
    *,
    deadline: float,
) -> tuple[dict, bool]:
    """전체 CP-SAT으로 개선한 해와 최적 증명 여부를 돌려준다.

    개선하지 못했거나 시간이 모자라면 받은 해를 그대로 돌려준다.
    """
    try:
        return _refine(prob_info, incumbent, deadline)
    except Exception:
        return incumbent, False


def _refine(
    prob_info: dict,
    incumbent: dict,
    deadline: float,
) -> tuple[dict, bool]:
    if _remaining(deadline) < MINIMUM_SECONDS:
        return incumbent, False
    checked = validate_solution(prob_info, incumbent)
    if not checked.feasible or checked.objective is None:
        return incumbent, False
    old_objective = float(checked.objective)
    placements = solution_to_placements(incumbent)

    modes = _build_modes(prob_info)
    certificate = certified_assignment_plan(
        prob_info,
        modes,
        tuple(placements[index].bay_id for index in range(len(placements))),
        seconds=min(
            _ASSIGNMENT_SECONDS_CAP,
            max(
                0.10,
                _ASSIGNMENT_FRACTION * _remaining(deadline, _RETURN_RESERVE),
            ),
        ),
    )
    if certificate is None:
        return incumbent, False
    if abs(old_objective - certificate.lower_bound) <= 1e-9:
        return incumbent, True
    if _remaining(deadline, _RETURN_RESERVE) < 0.20:
        return incumbent, False

    decisions = _whole_instance_cp(
        prob_info, placements, modes, certificate, deadline=deadline
    )
    if decisions is None:
        return incumbent, False
    candidate = placements_to_solution(decisions)
    outcome = validate_solution(prob_info, candidate)
    if not outcome.feasible or outcome.objective is None:
        return incumbent, False
    objective = float(outcome.objective)
    if objective >= old_objective - 1e-9:
        return incumbent, False
    return candidate, abs(objective - certificate.lower_bound) <= 1e-9
