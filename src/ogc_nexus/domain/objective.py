"""충돌 검사 없이 목적함수만 계산한다."""

from __future__ import annotations

import math
from collections.abc import Mapping


def objective_components(
    prob_info: dict,
    placements: Mapping[int, object],
) -> dict[str, float]:
    """공식 채점식과 같은 순서로 납기 지연, 부하 불균형, 선호 손실을 더한다."""
    blocks = prob_info["blocks"]
    bays = prob_info["bays"]
    n_bays = len(bays)
    if set(placements) != set(range(len(blocks))):
        raise ValueError("every block must be placed exactly once")

    obj1 = 0.0
    bay_loads = [0.0] * n_bays
    obj3 = 0.0
    for block_id in sorted(placements):
        placement = placements[block_id]
        block = blocks[block_id]
        obj1 += max(0.0, placement.exit_time - block["due_date"])
        bay_loads[placement.bay_id] += block["workload"]
        obj3 += (
            max(block["bay_preferences"])
            - block["bay_preferences"][placement.bay_id]
        )

    bay_areas = [bay["width"] * bay["height"] for bay in bays]
    average_area = sum(bay_areas) / n_bays
    normalizers = [average_area / area for area in bay_areas]
    if n_bays >= 2:
        obj2 = math.floor(
            max(
                abs(
                    normalizers[left] * bay_loads[left]
                    - normalizers[right] * bay_loads[right]
                )
                for left in range(n_bays)
                for right in range(n_bays)
                if left != right
            )
        )
    else:
        obj2 = 0.0
    weights = prob_info.get("weights", {})
    objective = float(
        weights.get("w1", 1.0) * obj1
        + weights.get("w2", 1.0) * obj2
        + weights.get("w3", 1.0) * obj3
    )
    return {
        "obj1": float(obj1),
        "obj2": float(obj2),
        "obj3": float(obj3),
        "objective": objective,
    }
