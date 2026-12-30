"""좌표를 무시하고 어느 블록을 어느 bay에 둘지만 푸는 CP-SAT 모델."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from ortools.sat.python import cp_model


_LOAD_SCALE = 10_000
_MODES = ("pure", "capacity", "balance")


@dataclass(frozen=True, slots=True)
class AssignmentTarget:
    """블록별 목표 bay. 시간 안에 못 풀면 assignment가 None이다."""

    status: str
    proven_optimal: bool
    assignment: tuple[int, ...] | None

    def target_bay_ids(self) -> dict[int, int] | None:
        """블록 번호별 목표 bay."""
        if self.assignment is None:
            return None
        return {index: bay for index, bay in enumerate(self.assignment)}


def _polygon_area(points: list[list[float]]) -> float:
    total = 0.0
    count = len(points)
    for index in range(count):
        x1, y1 = points[index]
        x2, y2 = points[(index + 1) % count]
        total += float(x1) * float(y2) - float(x2) * float(y1)
    return abs(total) / 2.0


def footprint_area(block: dict[str, Any]) -> float:
    """바닥층 넓이. 여러 방향 가운데 가장 작은 값을 쓴다."""
    areas = [
        _polygon_area(shape["layers"][0])
        for shape in block["shape"]
        if shape.get("layers")
    ]
    if not areas:
        raise ValueError("block has no layer-0 polygon")
    return min(areas)


def solve_assignment_target(
    prob_info: dict[str, Any],
    *,
    target: str,
    time_limit: float,
) -> AssignmentTarget:
    """부하 균형과 선호도만 보고 블록을 bay에 나눈다.

    ``target``은 용량 제약의 종류다. ``pure``는 제약 없음, ``capacity``는 bay 넓이와
    전체 기간의 곱, ``balance@e``는 넓이 비율로 나눈 몫의 (1 + e)배까지 허용한다.
    """
    mode, _, raw_slack = target.partition("@")
    if mode not in _MODES or (mode == "balance") != bool(raw_slack):
        raise ValueError(f"unsupported assignment target {target!r}")

    blocks = prob_info["blocks"]
    bays = prob_info["bays"]
    weights = prob_info["weights"]
    n_blocks = len(blocks)
    n_bays = len(bays)
    if n_blocks == 0 or n_bays == 0:
        raise ValueError("prob_info must contain blocks and bays")

    areas = [bay["width"] * bay["height"] for bay in bays]
    avg_area = sum(areas) / n_bays
    u_scaled = [int(round(_LOAD_SCALE * avg_area / area)) for area in areas]

    model = cp_model.CpModel()
    x = [
        [model.NewBoolVar(f"x_{i}_{j}") for j in range(n_bays)]
        for i in range(n_blocks)
    ]
    for row in x:
        model.AddExactlyOne(row)

    scaled_loads = [
        sum(
            int(blocks[i]["workload"]) * u_scaled[j] * x[i][j]
            for i in range(n_blocks)
        )
        for j in range(n_bays)
    ]
    max_scaled = max(u_scaled) * sum(int(block["workload"]) for block in blocks)
    imbalance = model.NewIntVar(0, max(1, max_scaled), "imbalance")
    for j in range(n_bays):
        for k in range(n_bays):
            if j != k:
                model.Add(imbalance >= scaled_loads[j] - scaled_loads[k])

    preference_loss = sum(
        (max(blocks[i]["bay_preferences"]) - blocks[i]["bay_preferences"][j])
        * x[i][j]
        for i in range(n_blocks)
        for j in range(n_bays)
    )

    if mode != "pure":
        demands = [
            int(math.floor(footprint_area(block) * int(block["processing_time"])))
            for block in blocks
        ]
        if mode == "capacity":
            horizon = max(int(block["due_date"]) for block in blocks)
            capacities = [int(math.floor(area * horizon)) for area in areas]
        else:
            total_demand = sum(demands)
            total_area = sum(areas)
            slack = 1.0 + float(raw_slack)
            capacities = [
                int(math.floor(total_demand * area / total_area * slack))
                for area in areas
            ]
        for j in range(n_bays):
            model.Add(
                sum(demands[i] * x[i][j] for i in range(n_blocks))
                <= capacities[j]
            )

    model.Minimize(
        weights["w2"] * imbalance + weights["w3"] * _LOAD_SCALE * preference_loss
    )

    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = 0
    solver.parameters.max_time_in_seconds = time_limit
    status = solver.Solve(model)
    status_name = solver.StatusName(status)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return AssignmentTarget(status_name, False, None)

    assignment = tuple(
        next(j for j in range(n_bays) if solver.Value(x[i][j]) == 1)
        for i in range(n_blocks)
    )
    return AssignmentTarget(status_name, status == cp_model.OPTIMAL, assignment)
