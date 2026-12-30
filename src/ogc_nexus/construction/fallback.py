"""한 번에 블록 하나만 두는 순차 일정. 제한 시간 안에 반드시 낼 해를 확보한다."""

from __future__ import annotations

import math
from collections.abc import Iterable

from ogc_nexus.domain.codec import placements_to_solution
from ogc_nexus.domain.types import IndividualFit, Placement
from ogc_nexus.validation.official import individually_fits


class NoIndividualFitError(RuntimeError):
    """빈 bay에도 들어가지 않는 블록이 있는 경우."""

    def __init__(self, block_id: int) -> None:
        super().__init__(f"block {block_id} does not fit in any empty bay")
        self.block_id = block_id


def _axis_candidates(lower: int, upper: int) -> tuple[int, ...]:
    if lower > upper:
        return ()
    midpoint = (lower + upper) // 2
    return tuple(
        dict.fromkeys((midpoint, lower, upper, lower + 1, upper - 1))
    )


def _candidate_coordinates(shape: dict, bay: dict) -> Iterable[tuple[int, int]]:
    layers = [layer for layer in shape.get("layers", []) if layer]
    if not layers:
        return

    ref_x, ref_y = layers[0][0]
    vertices = [vertex for layer in layers for vertex in layer]
    min_x = min(vertex[0] for vertex in vertices)
    max_x = max(vertex[0] for vertex in vertices)
    min_y = min(vertex[1] for vertex in vertices)
    max_y = max(vertex[1] for vertex in vertices)

    x_lower = math.ceil(ref_x - min_x)
    x_upper = math.floor(ref_x + bay["width"] - max_x)
    y_lower = math.ceil(ref_y - min_y)
    y_upper = math.floor(ref_y + bay["height"] - max_y)

    for x in _axis_candidates(x_lower, x_upper):
        for y in _axis_candidates(y_lower, y_upper):
            yield x, y


def find_individual_fits(prob_info: dict, block_id: int) -> list[IndividualFit]:
    """bay와 방향마다 공식 진입 규칙을 통과하는 좌표를 하나씩 찾는다."""
    block = prob_info["blocks"][block_id]
    fits: list[IndividualFit] = []
    for bay_id, bay in enumerate(prob_info["bays"]):
        for shape_idx, shape in enumerate(block["shape"]):
            for x, y in _candidate_coordinates(shape, bay):
                fit = IndividualFit(
                    block_id=block_id,
                    bay_id=bay_id,
                    x=x,
                    y=y,
                    shape_idx=shape_idx,
                )
                if individually_fits(prob_info, fit):
                    fits.append(fit)
                    break
    return fits


def _normalized_imbalance(
    prob_info: dict,
    workloads: list[float],
    candidate_bay: int,
    candidate_workload: float,
) -> float:
    areas = [bay["width"] * bay["height"] for bay in prob_info["bays"]]
    if len(areas) < 2:
        return 0.0
    average_area = sum(areas) / len(areas)
    factors = [average_area / area for area in areas]
    projected = list(workloads)
    projected[candidate_bay] += candidate_workload
    normalized = [factors[j] * projected[j] for j in range(len(areas))]
    return max(normalized) - min(normalized)


def _release_order_key(blocks: list[dict], block_id: int) -> tuple:
    block = blocks[block_id]
    release = int(block["release_time"])
    due = int(block["due_date"])
    processing = max(int(block["processing_time"]), 1)
    return release, due, processing, due - release - processing, block_id


def build_safe_fallback(prob_info: dict) -> dict:
    """블록이 서로 만나지 않는 순차 일정을 만든다."""
    bays = prob_info["bays"]
    blocks = prob_info["blocks"]
    if not bays:
        raise ValueError("at least one bay is required")

    weights = prob_info.get("weights", {})
    w1 = float(weights.get("w1", 1.0))
    w2 = float(weights.get("w2", 1.0))
    w3 = float(weights.get("w3", 1.0))

    available = 0
    workloads = [0.0] * len(bays)
    placements: list[Placement] = []
    for block_id in sorted(
        range(len(blocks)), key=lambda index: _release_order_key(blocks, index)
    ):
        block = blocks[block_id]
        fits = find_individual_fits(prob_info, block_id)
        if not fits:
            raise NoIndividualFitError(block_id)

        workload = float(block["workload"])
        preferences = block["bay_preferences"]
        max_preference = max(preferences)
        entry_time = max(int(block["release_time"]), available)
        exit_time = entry_time + max(int(block["processing_time"]), 1)
        tardiness = max(0, exit_time - int(block["due_date"]))

        def fit_key(fit: IndividualFit) -> tuple:
            imbalance = _normalized_imbalance(
                prob_info, workloads, fit.bay_id, workload
            )
            preference_loss = max_preference - preferences[fit.bay_id]
            return (
                w1 * tardiness + w2 * imbalance + w3 * preference_loss,
                preference_loss,
                fit.bay_id,
                fit.shape_idx,
                fit.x,
                fit.y,
            )

        chosen = min(fits, key=fit_key)
        placements.append(
            Placement(
                block_id=block_id,
                bay_id=chosen.bay_id,
                x=chosen.x,
                y=chosen.y,
                shape_idx=chosen.shape_idx,
                entry_time=entry_time,
                exit_time=exit_time,
            )
        )
        workloads[chosen.bay_id] += workload
        available = exit_time

    return placements_to_solution(placements)
