"""날짜 순서로 블록을 넣고 빼며 일정을 만드는 구성 알고리즘.

bay의 정수 좌표를 행별 bitset으로 두고, 외접 사각형이 겹치지 않는 첫 자리를 찾는다.
그런 자리가 없으면 실제 다각형끼리 겹치지 않는 자리를 한 번 더 찾는다.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

from shapely.affinity import translate
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from ogc_nexus.domain.types import Placement
from ogc_nexus.geometry.candidates import shape_geometry


_EPSILON = 1e-9
_ATC_DECAY = 2.0
_ORDER_POLICIES = ("edd", "slack", "mdd", "spt", "atc")


class DenseBitsetError(RuntimeError):
    """어떤 블록도 놓을 수 없어 일정을 완성하지 못한 경우."""


class DenseBitsetTimeout(DenseBitsetError):
    """마감 시각을 넘긴 경우."""


@dataclass(frozen=True, slots=True)
class _ShapeBox:
    """한 방향의 외접 사각형과 모든 층을 합친 다각형."""

    shape_idx: int
    min_x: float
    min_y: float
    max_x: float
    max_y: float
    geometry: BaseGeometry | None

    @property
    def width(self) -> float:
        return self.max_x - self.min_x

    @property
    def height(self) -> float:
        return self.max_y - self.min_y

    @property
    def area(self) -> float:
        return self.width * self.height


@dataclass(frozen=True, slots=True)
class _Bounds:
    left: float
    bottom: float
    right: float
    top: float

    @property
    def area(self) -> float:
        return (self.right - self.left) * (self.top - self.bottom)


@dataclass(frozen=True, slots=True)
class _Packed:
    """현재 bay에 놓여 있는 블록."""

    bay_id: int
    bounds: _Bounds
    exit_time: int
    geometry: BaseGeometry | None


def build_dense_bitset_schedule(
    prob_info: dict,
    *,
    deadline: float | None = None,
    order_policy: str = "edd",
    overflow_probes: int = 0,
    orientation_limit: int = 1,
    target_bay_ids: dict[int, int] | None = None,
    dispatch_ranks: dict[int, int] | None = None,
) -> tuple[Placement, ...]:
    """모든 블록의 자리와 날짜를 정한다.

    ``overflow_probes``는 다각형으로 확인할 후보 수, ``dispatch_ranks``는 정렬 규칙
    대신 쓸 블록 순서다.
    """
    blocks = prob_info.get("blocks")
    bays = prob_info.get("bays")
    if not isinstance(blocks, list):
        raise TypeError("prob_info['blocks'] must be a list")
    if not isinstance(bays, list) or not bays:
        raise ValueError("prob_info['bays'] must be a non-empty list")
    if order_policy not in _ORDER_POLICIES:
        raise ValueError(f"unsupported order_policy: {order_policy!r}")
    if type(overflow_probes) is not int or overflow_probes < 0:
        raise ValueError("overflow_probes must be a nonnegative int")
    if type(orientation_limit) is not int or orientation_limit < 1:
        raise ValueError("orientation_limit must be a positive int")
    _check_deadline(deadline)
    if not blocks:
        return ()

    bay_sizes = tuple(
        (float(bay["width"]), float(bay["height"]))
        for bay in bays
    )
    if any(width <= 0.0 or height <= 0.0 for width, height in bay_sizes):
        raise ValueError("bay extents must be positive")
    shape_boxes = tuple(
        _shape_boxes(block, include_geometry=overflow_probes > 0)
        for block in blocks
    )
    for block_id, boxes in enumerate(shape_boxes):
        if not any(
            _anchor_domain(box, width, height) is not None
            for box in boxes
            for width, height in bay_sizes
        ):
            raise DenseBitsetError(f"block {block_id} does not fit in any bay")

    remaining = set(range(len(blocks)))
    active: list[_Packed] = []
    placements: list[Placement] = []
    bay_loads = [0.0] * len(bays)
    current_time = min(int(block["release_time"]) for block in blocks)

    while remaining or active:
        _check_deadline(deadline)
        active = [item for item in active if item.exit_time > current_time]
        residents_by_bay: list[list[_Packed]] = [[] for _ in bays]
        resident_area = [0.0] * len(bays)
        for item in active:
            residents_by_bay[item.bay_id].append(item)
            resident_area[item.bay_id] += item.bounds.area

        eligible = [
            block_id
            for block_id in remaining
            if int(blocks[block_id]["release_time"]) <= current_time
        ]
        ordered = sorted(
            eligible,
            key=lambda block_id: _order_key(
                blocks,
                shape_boxes,
                block_id,
                order_policy,
                current_time,
            ),
        )
        if dispatch_ranks is not None:
            ordered.sort(
                key=lambda block_id: dispatch_ranks.get(block_id, 10**12)
            )

        entered = False
        for scan_index, block_id in enumerate(ordered):
            if scan_index % 8 == 0:
                _check_deadline(deadline)
            choice = _choose_placement(
                prob_info,
                block_id,
                shape_boxes[block_id],
                bay_sizes,
                residents_by_bay,
                resident_area,
                bay_loads,
                overflow_probes=overflow_probes,
                orientation_limit=orientation_limit,
                target_bay_id=(
                    None
                    if target_bay_ids is None
                    else target_bay_ids.get(block_id)
                ),
            )
            if choice is None:
                continue
            bay_id, x, y, box, bounds, world_geometry = choice
            duration = max(int(blocks[block_id]["processing_time"]), 1)
            item = _Packed(
                bay_id=bay_id,
                bounds=bounds,
                exit_time=current_time + duration,
                geometry=world_geometry,
            )
            active.append(item)
            residents_by_bay[bay_id].append(item)
            resident_area[bay_id] += bounds.area
            bay_loads[bay_id] += float(blocks[block_id]["workload"])
            placements.append(
                Placement(
                    block_id=block_id,
                    bay_id=bay_id,
                    x=x,
                    y=y,
                    shape_idx=box.shape_idx,
                    entry_time=current_time,
                    exit_time=item.exit_time,
                )
            )
            remaining.remove(block_id)
            entered = True

        if not remaining and not active:
            break
        if remaining and not active and eligible and not entered:
            raise DenseBitsetError("a released block does not fit in empty bays")

        next_times = [
            item.exit_time for item in active if item.exit_time > current_time
        ]
        next_times.extend(
            int(blocks[block_id]["release_time"])
            for block_id in remaining
            if int(blocks[block_id]["release_time"]) > current_time
        )
        if not next_times:
            raise DenseBitsetError("no later event to advance to")
        current_time = min(next_times)

    return tuple(placements)


def _shape_boxes(
    block_data: dict,
    *,
    include_geometry: bool,
) -> tuple[_ShapeBox, ...]:
    boxes: list[_ShapeBox] = []
    for shape_idx, shape in enumerate(block_data.get("shape", [])):
        raw = shape_geometry(shape).bounds
        box = _ShapeBox(
            shape_idx=shape_idx,
            min_x=float(raw.min_x),
            min_y=float(raw.min_y),
            max_x=float(raw.max_x),
            max_y=float(raw.max_y),
            geometry=_shape_union(shape) if include_geometry else None,
        )
        if box.width > 0.0 and box.height > 0.0:
            boxes.append(box)
    if not boxes:
        raise DenseBitsetError("block has no positive-area orientation")
    boxes.sort(
        key=lambda box: (
            box.area,
            max(box.width, box.height),
            box.shape_idx,
        )
    )
    return tuple(boxes)


def _shape_union(shape: dict) -> BaseGeometry:
    """모든 층의 합집합.

    합집합끼리 겹치지 않으면 어느 층도 다른 블록 위를 막지 않으므로, 나중에 어떤
    순서로 꺼내도 크레인 제약을 지킨다.
    """
    layers = [layer for layer in shape.get("layers", []) if len(layer) >= 3]
    if not layers:
        return Polygon(((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)))
    reference_x, reference_y = layers[0][0]
    polygons: list[BaseGeometry] = []
    for layer in layers:
        polygon = Polygon(
            (
                float(vertex[0] - reference_x),
                float(vertex[1] - reference_y),
            )
            for vertex in layer
        )
        if not polygon.is_valid:
            polygon = polygon.buffer(0)
        if not polygon.is_empty and polygon.area > _EPSILON:
            polygons.append(polygon)
    if not polygons:
        raise DenseBitsetError("orientation has no valid positive-area layer")
    return unary_union(polygons)


def _choose_placement(
    prob_info: dict,
    block_id: int,
    boxes: tuple[_ShapeBox, ...],
    bay_sizes: tuple[tuple[float, float], ...],
    residents_by_bay: list[list[_Packed]],
    resident_area: list[float],
    bay_loads: list[float],
    *,
    overflow_probes: int,
    orientation_limit: int,
    target_bay_id: int | None = None,
) -> tuple[int, int, int, _ShapeBox, _Bounds, BaseGeometry | None] | None:
    """목표 bay, 선호도와 부하, 채움률 순서로 가장 좋은 자리를 고른다."""
    for overflow_only in (False,) if overflow_probes == 0 else (False, True):
        best: tuple[tuple, tuple] | None = None
        for box in boxes[:orientation_limit] if overflow_only else boxes:
            for bay_id, (width, height) in enumerate(bay_sizes):
                anchor = _first_free_anchor(
                    box,
                    width,
                    height,
                    residents_by_bay[bay_id],
                    overflow_probes=overflow_probes,
                    overflow_only=overflow_only,
                )
                if anchor is None:
                    continue
                x, y, world_geometry = anchor
                bounds = _Bounds(
                    left=x + box.min_x,
                    bottom=y + box.min_y,
                    right=x + box.max_x,
                    top=y + box.max_y,
                )
                projected_fill = (resident_area[bay_id] + box.area) / (
                    width * height
                )
                key = (
                    target_bay_id is not None and bay_id != target_bay_id,
                    *_bay_objective_key(prob_info, block_id, bay_id, bay_loads),
                    projected_fill,
                    bounds.top / height,
                    bounds.right / width,
                    box.area,
                    bay_id,
                    box.shape_idx,
                    y,
                    x,
                )
                if world_geometry is None and box.geometry is not None:
                    world_geometry = translate(box.geometry, xoff=x, yoff=y)
                if best is None or key < best[0]:
                    best = (key, (bay_id, x, y, box, bounds, world_geometry))
        if best is not None:
            return best[1]
    return None


def _first_free_anchor(
    box: _ShapeBox,
    bay_width: float,
    bay_height: float,
    residents: list[_Packed],
    *,
    overflow_probes: int,
    overflow_only: bool,
) -> tuple[int, int, BaseGeometry | None] | None:
    """가장 아래, 그다음 가장 왼쪽의 빈 좌표를 찾는다."""
    domain = _anchor_domain(box, bay_width, bay_height)
    if domain is None:
        return None
    if overflow_only:
        if overflow_probes <= 0 or not residents:
            return None
        return _polygon_overflow_anchor(
            box,
            residents,
            domain,
            probe_limit=overflow_probes,
        )
    x_lower, _, y_lower, _ = domain
    for row_index, available in enumerate(_free_rows(box, residents, domain)):
        if not available:
            continue
        first_bit = available & -available
        return x_lower + first_bit.bit_length() - 1, y_lower + row_index, None
    return None


def _free_rows(
    box: _ShapeBox,
    residents: list[_Packed],
    domain: tuple[int, int, int, int],
) -> list[int]:
    """행마다 외접 사각형이 겹치지 않는 x 좌표를 bit로 표시한다."""
    x_lower, x_upper, y_lower, y_upper = domain
    full_mask = (1 << (x_upper - x_lower + 1)) - 1
    forbidden = [0] * (y_upper - y_lower + 1)

    for resident in residents:
        x_first = max(
            x_lower,
            math.floor(resident.bounds.left - box.max_x + _EPSILON) + 1,
        )
        x_last = min(
            x_upper,
            math.ceil(resident.bounds.right - box.min_x - _EPSILON) - 1,
        )
        y_first = max(
            y_lower,
            math.floor(resident.bounds.bottom - box.max_y + _EPSILON) + 1,
        )
        y_last = min(
            y_upper,
            math.ceil(resident.bounds.top - box.min_y - _EPSILON) - 1,
        )
        if x_first > x_last or y_first > y_last:
            continue
        width = x_last - x_first + 1
        mask = ((1 << width) - 1) << (x_first - x_lower)
        for y_value in range(y_first, y_last + 1):
            forbidden[y_value - y_lower] |= mask

    return [full_mask & ~row_mask for row_mask in forbidden]


def _polygon_overflow_anchor(
    box: _ShapeBox,
    residents: list[_Packed],
    domain: tuple[int, int, int, int],
    *,
    probe_limit: int,
) -> tuple[int, int, BaseGeometry] | None:
    """외접 사각형은 겹쳐도 실제 다각형은 겹치지 않는 자리를 찾는다.

    Cython 커널과 같은 결과를 내는 Python 기준 구현이다. 커널이 예외를 내면 이
    함수를 대신 쓴다.
    """
    ranked = _rank_candidates(
        box,
        _select_candidates(box, residents, domain, probe_limit),
        residents,
    )
    ranked.sort(key=lambda item: item[0])
    for _, x_value, y_value, overlaps in ranked[:probe_limit]:
        candidate = translate(box.geometry, xoff=x_value, yoff=y_value)
        try:
            collision = any(
                candidate.intersection(residents[index].geometry).area > _EPSILON
                for index in overlaps
            )
        except Exception:
            collision = True
        if not collision:
            return x_value, y_value, candidate
    return None


def _select_candidates(
    box: _ShapeBox,
    residents: list[_Packed],
    domain: tuple[int, int, int, int],
    probe_limit: int,
) -> set[tuple[int, int]]:
    """이웃 블록이나 벽에 닿는 좌표를 네 가지 순서로 정렬해 앞부분만 남긴다."""
    x_lower, x_upper, y_lower, y_upper = domain
    candidates = {
        (x_lower, y_lower),
        (x_lower, y_upper),
        (x_upper, y_lower),
        (x_upper, y_upper),
    }
    for resident in residents:
        x_contacts = {
            value
            for target in (
                resident.bounds.left - box.max_x,
                resident.bounds.right - box.min_x,
            )
            for value in (math.floor(target), math.ceil(target))
            if x_lower <= value <= x_upper
        }
        y_contacts = {
            value
            for target in (
                resident.bounds.bottom - box.max_y,
                resident.bounds.top - box.min_y,
            )
            for value in (math.floor(target), math.ceil(target))
            if y_lower <= value <= y_upper
        }
        candidates.update(
            (x_value, y_value)
            for x_value in x_contacts
            for y_value in (*y_contacts, y_lower, y_upper)
        )
        candidates.update(
            (x_value, y_value)
            for x_value in (x_lower, x_upper)
            for y_value in y_contacts
        )

    quota = max(8, 4 * probe_limit)
    center_x = 0.5 * (x_lower + x_upper)
    center_y = 0.5 * (y_lower + y_upper)
    selected: set[tuple[int, int]] = set()
    for key in (
        lambda point: (point[1], point[0]),
        lambda point: (point[0], point[1]),
        lambda point: (point[0] + point[1], point[1], point[0]),
        lambda point: (
            abs(point[0] - center_x) + abs(point[1] - center_y),
            point[1],
            point[0],
        ),
    ):
        selected.update(sorted(candidates, key=key)[:quota])
    return selected


def _rank_candidates(
    box: _ShapeBox,
    candidates,
    residents: list[_Packed],
) -> list[tuple[tuple, int, int, tuple[int, ...]]]:
    """외접 사각형이 적게 겹치는 후보일수록 앞에 오도록 정렬 키를 만든다."""
    ranked = []
    for x_value, y_value in candidates:
        bottom = y_value + box.min_y
        top = y_value + box.max_y
        left = x_value + box.min_x
        right = x_value + box.max_x
        overlaps: list[int] = []
        total_overlap = 0.0
        maximum_overlap = 0.0
        for index, resident in enumerate(residents):
            overlap_width = min(right, resident.bounds.right) - max(
                left, resident.bounds.left
            )
            overlap_height = min(top, resident.bounds.top) - max(
                bottom, resident.bounds.bottom
            )
            if overlap_width <= 0.0 or overlap_height <= 0.0:
                continue
            overlap_area = overlap_width * overlap_height
            if overlap_area <= _EPSILON:
                continue
            overlaps.append(index)
            total_overlap += overlap_area
            maximum_overlap = max(maximum_overlap, overlap_area)
        if overlaps:
            ranked.append(
                (
                    (total_overlap, maximum_overlap, top, right, y_value, x_value),
                    x_value,
                    y_value,
                    tuple(overlaps),
                )
            )
    return ranked


def _anchor_domain(
    box: _ShapeBox,
    bay_width: float,
    bay_height: float,
) -> tuple[int, int, int, int] | None:
    x_lower = math.ceil(-box.min_x - _EPSILON)
    x_upper = math.floor(bay_width - box.max_x + _EPSILON)
    y_lower = math.ceil(-box.min_y - _EPSILON)
    y_upper = math.floor(bay_height - box.max_y + _EPSILON)
    if x_lower > x_upper or y_lower > y_upper:
        return None
    return x_lower, x_upper, y_lower, y_upper


def _order_key(
    blocks: list[dict],
    shape_boxes: tuple[tuple[_ShapeBox, ...], ...],
    block_id: int,
    order_policy: str,
    reference_time: int,
) -> tuple:
    """배치 순서. 작을수록 먼저 놓는다."""
    block = blocks[block_id]
    release = int(block["release_time"])
    processing = max(int(block["processing_time"]), 1)
    due = int(block["due_date"])
    slack = due - release - processing
    area = min(box.area for box in shape_boxes[block_id])
    if order_policy == "slack":
        return slack, due, -area, release, block_id
    if order_policy == "mdd":
        return (
            max(due, reference_time + processing),
            processing,
            due,
            -area,
            block_id,
        )
    if order_policy == "spt":
        return processing, due, slack, area, release, block_id
    if order_policy == "atc":
        mean_processing = sum(
            max(int(candidate["processing_time"]), 1)
            for candidate in blocks
        ) / len(blocks)
        urgency = math.exp(
            -max(due - processing - reference_time, 0)
            / (_ATC_DECAY * mean_processing)
        )
        return -(urgency / processing), due, processing, -area, block_id
    return due, slack, -area, release, block_id


def _bay_objective_key(
    prob_info: dict,
    block_id: int,
    bay_id: int,
    bay_loads: list[float],
) -> tuple[float, float]:
    block = prob_info["blocks"][block_id]
    preferences = block["bay_preferences"]
    preference_loss = float(max(preferences) - preferences[bay_id])
    bay = prob_info["bays"][bay_id]
    area = float(bay["width"]) * float(bay["height"])
    normalized_load = (
        bay_loads[bay_id] + float(block["workload"])
    ) / area
    return preference_loss, normalized_load


def _check_deadline(deadline: float | None) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        raise DenseBitsetTimeout("dense bitset deadline reached")
