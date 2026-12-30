"""블록 모양의 좌표 계산과 후보 좌표 생성."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Bounds:
    """외접 사각형."""

    min_x: float
    min_y: float
    max_x: float
    max_y: float

    def __post_init__(self) -> None:
        values = (self.min_x, self.min_y, self.max_x, self.max_y)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("bounds must be finite")
        if self.min_x > self.max_x or self.min_y > self.max_y:
            raise ValueError("bounds are inverted")


@dataclass(frozen=True, slots=True)
class ShapeGeometry:
    """한 방향의 외접 사각형과 중복 없는 꼭짓점."""

    bounds: Bounds
    vertices: tuple[tuple[float, float], ...]


def shape_geometry(shape: dict) -> ShapeGeometry:
    """첫 층의 첫 꼭짓점을 원점으로 둔 외접 사각형과 꼭짓점을 구한다."""
    raw_layers = shape.get("layers", [])
    layers = [layer for layer in raw_layers if layer]
    if not layers:
        return ShapeGeometry(
            bounds=Bounds(0.0, 0.0, 1.0, 1.0),
            vertices=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
        )

    ref_x, ref_y = layers[0][0]
    relative: list[tuple[float, float]] = []
    seen: set[tuple[float, float]] = set()
    for layer in layers:
        for vertex in layer:
            if len(vertex) != 2:
                raise ValueError(f"invalid polygon vertex: {vertex!r}")
            point = (float(vertex[0] - ref_x), float(vertex[1] - ref_y))
            if not all(math.isfinite(value) for value in point):
                raise ValueError("shape vertices must be finite")
            if point not in seen:
                seen.add(point)
                relative.append(point)

    xs = [point[0] for point in relative]
    ys = [point[1] for point in relative]
    return ShapeGeometry(
        bounds=Bounds(min(xs), min(ys), max(xs), max(ys)),
        vertices=tuple(relative),
    )


def integer_candidate_coordinates(
    shape: dict,
    bay,
    resident_blocks: Iterable,
    *,
    limit: int,
) -> tuple[tuple[int, int], ...]:
    """벽, 이웃 블록, 꼭짓점 정렬선에 닿는 정수 좌표를 앞에서부터 고른다."""
    if type(limit) is not int or limit <= 0:
        raise ValueError("limit must be a positive Python int")

    geometry = shape_geometry(shape)
    bounds = geometry.bounds
    x_lower = math.ceil(-bounds.min_x)
    x_upper = math.floor(bay.width - bounds.max_x)
    y_lower = math.ceil(-bounds.min_y)
    y_upper = math.floor(bay.height - bounds.max_y)
    if x_lower > x_upper or y_lower > y_upper:
        return ()

    x_anchors = _axis_anchors(x_lower, x_upper)
    y_anchors = _axis_anchors(y_lower, y_upper)
    ranked: dict[tuple[int, int], tuple[int, int, int, int, int]] = {}

    def add(x: int, y: int, *, family: int, support: int = 0) -> None:
        if type(x) is not int or type(y) is not int:
            raise TypeError("candidate coordinates must be Python ints")
        if not (x_lower <= x <= x_upper and y_lower <= y <= y_upper):
            return
        coordinate = (x, y)
        priority = (family, -support, x + y, y, x)
        previous = ranked.get(coordinate)
        if previous is None or priority < previous:
            ranked[coordinate] = priority

    for x in x_anchors:
        for y in y_anchors:
            add(x, y, family=0)

    if len(ranked) >= limit:
        return _ranked_prefix(ranked, limit)

    residents = tuple(sorted(resident_blocks, key=lambda block: block.block_id))
    resident_geometries = [_world_geometry(block) for block in residents]
    for resident in resident_geometries:
        x_touch = _deduplicate_ints(
            value
            for raw in (
                resident.bounds.min_x - bounds.max_x,
                resident.bounds.max_x - bounds.min_x,
            )
            for value in _nearby_ints(raw)
        )
        x_align = _deduplicate_ints(
            value
            for raw in (
                resident.bounds.min_x - bounds.min_x,
                resident.bounds.max_x - bounds.max_x,
            )
            for value in _nearby_ints(raw)
        )
        y_touch = _deduplicate_ints(
            value
            for raw in (
                resident.bounds.min_y - bounds.max_y,
                resident.bounds.max_y - bounds.min_y,
            )
            for value in _nearby_ints(raw)
        )
        y_align = _deduplicate_ints(
            value
            for raw in (
                resident.bounds.min_y - bounds.min_y,
                resident.bounds.max_y - bounds.max_y,
            )
            for value in _nearby_ints(raw)
        )

        for x in x_touch:
            for y in _deduplicate_ints((*y_align, *y_touch, *y_anchors)):
                add(x, y, family=1)
        for y in y_touch:
            for x in _deduplicate_ints((*x_align, *x_touch, *x_anchors)):
                add(x, y, family=1)

    if len(ranked) >= limit:
        return _ranked_prefix(ranked, limit)

    x_lines: Counter[int] = Counter()
    y_lines: Counter[int] = Counter()
    new_x = _representative_axis_values(point[0] for point in geometry.vertices)
    new_y = _representative_axis_values(point[1] for point in geometry.vertices)
    for resident in resident_geometries:
        resident_x = _representative_axis_values(
            point[0] for point in resident.vertices
        )
        resident_y = _representative_axis_values(
            point[1] for point in resident.vertices
        )
        for resident_value in resident_x:
            for new_value in new_x:
                for candidate in _nearby_ints(resident_value - new_value):
                    if x_lower <= candidate <= x_upper:
                        x_lines[candidate] += 1
        for resident_value in resident_y:
            for new_value in new_y:
                for candidate in _nearby_ints(resident_value - new_value):
                    if y_lower <= candidate <= y_upper:
                        y_lines[candidate] += 1

    strongest_x = _strongest_lines(x_lines, maximum=48)
    strongest_y = _strongest_lines(y_lines, maximum=48)
    for x, x_support in strongest_x:
        for y, y_support in strongest_y:
            add(x, y, family=2, support=x_support + y_support)
    for x, support in strongest_x:
        for y in y_anchors:
            add(x, y, family=2, support=support)
    for y, support in strongest_y:
        for x in x_anchors:
            add(x, y, family=2, support=support)

    return _ranked_prefix(ranked, limit)


def _world_geometry(block) -> ShapeGeometry:
    layers = [layer for layer in block.layers_at_pos() if layer]
    if layers:
        vertices = _deduplicate_points(
            (float(vertex[0]), float(vertex[1]))
            for layer in layers
            for vertex in layer
        )
    else:
        min_x, min_y, max_x, max_y = block.bounding_rect()
        vertices = (
            (min_x, min_y),
            (max_x, min_y),
            (max_x, max_y),
            (min_x, max_y),
        )
    min_x, min_y, max_x, max_y = block.bounding_rect()
    return ShapeGeometry(Bounds(min_x, min_y, max_x, max_y), vertices)


def _axis_anchors(lower: int, upper: int) -> tuple[int, ...]:
    return _deduplicate_ints((lower, upper, (lower + upper) // 2))


def _nearby_ints(value: float) -> tuple[int, ...]:
    if not math.isfinite(value):
        return ()
    return _deduplicate_ints((math.floor(value), math.ceil(value)))


def _representative_axis_values(
    values: Iterable[float],
    maximum: int = 24,
) -> tuple[float, ...]:
    unique = sorted(set(float(value) for value in values))
    if len(unique) <= maximum:
        return tuple(unique)
    indices = {
        round(index * (len(unique) - 1) / (maximum - 1))
        for index in range(maximum)
    }
    return tuple(unique[index] for index in sorted(indices))


def _strongest_lines(
    counter: Counter[int],
    *,
    maximum: int,
) -> tuple[tuple[int, int], ...]:
    return tuple(
        sorted(counter.items(), key=lambda item: (-item[1], item[0]))[:maximum]
    )


def _ranked_prefix(
    ranked: dict[tuple[int, int], tuple[int, int, int, int, int]],
    limit: int,
) -> tuple[tuple[int, int], ...]:
    ordered = sorted(ranked, key=ranked.__getitem__)
    return tuple(ordered[:limit])


def _deduplicate_ints(values: Iterable[int]) -> tuple[int, ...]:
    result: list[int] = []
    seen: set[int] = set()
    for value in values:
        if type(value) is not int:
            raise TypeError(f"expected Python int, got {type(value).__name__}")
        if value not in seen:
            seen.add(value)
            result.append(value)
    return tuple(result)


def _deduplicate_points(
    values: Iterable[tuple[float, float]],
) -> tuple[tuple[float, float], ...]:
    result: list[tuple[float, float]] = []
    seen: set[tuple[float, float]] = set()
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return tuple(result)
