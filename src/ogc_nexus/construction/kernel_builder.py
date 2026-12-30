"""구성 알고리즘의 다각형 탐색을 Cython 커널로 바꿔 실행한다.

커널이 "겹침 없음" 또는 "겹침"을 확정하지 못한 경우만 Shapely로 넓이를 계산한다.
"""

from __future__ import annotations

from typing import Any

from shapely.affinity import translate

import ogc_nexus.construction.dense_bitset as _dense
from ogc_nexus.domain.types import Placement
from ogc_nexus.geometry.triangle_collision import (
    classify_area_threshold,
    make_triangle_union_meta,
)
from ogc_nexus.native import anchor, rank


_python_anchor = _dense._polygon_overflow_anchor
_LEAST_OVERLAP_FIRST = 2


class _BuildCache:
    """일정 하나를 만드는 동안만 쓰는 다각형 계산 결과.

    key에 ``id()``를 쓰므로 원본 객체도 함께 붙잡아 id가 재사용되지 않게 한다.
    """

    def __init__(self) -> None:
        self.translated: dict[tuple[int, int, int], Any] = {}
        self.collisions: dict[tuple[tuple[int, int, int], int], bool] = {}
        self.metas: dict[int, tuple[Any, Any]] = {}

    def meta(self, geometry):
        cached = self.metas.get(id(geometry))
        if cached is None:
            try:
                meta = make_triangle_union_meta(geometry)
            except Exception:
                meta = None
            cached = (geometry, meta)
            self.metas[id(geometry)] = cached
        return cached[1]

    def translate(self, key: tuple[int, int, int], geometry):
        moved = self.translated.get(key)
        if moved is None:
            moved = translate(geometry, xoff=key[1], yoff=key[2])
            self.translated[key] = moved
        return moved


_CACHE = _BuildCache()


def _kernel_overflow_anchor(
    box,
    residents,
    domain: tuple[int, int, int, int],
    *,
    probe_limit: int,
):
    """``_polygon_overflow_anchor``와 같은 자리를 커널로 찾는다."""
    cache = _CACHE
    try:
        candidates = anchor.selected_contact_candidates(
            box.min_x,
            box.max_x,
            box.min_y,
            box.max_y,
            residents,
            domain,
            probe_limit,
            None,
        )
        ranked = rank.rank_contact_candidates(
            box.min_x,
            box.max_x,
            box.min_y,
            box.max_y,
            candidates,
            residents,
            _LEAST_OVERLAP_FIRST,
            _dense._EPSILON,
        )
    except Exception:
        return _python_anchor(box, residents, domain, probe_limit=probe_limit)

    moving_meta = cache.meta(box.geometry)
    ranked.sort(key=lambda item: item[0])
    for _, x_value, y_value, overlaps in ranked[:probe_limit]:
        moving_key = (id(box.geometry), x_value, y_value)
        for index in overlaps:
            resident_geometry = residents[index].geometry
            pair = (moving_key, id(resident_geometry))
            collision = cache.collisions.get(pair)
            if collision is None:
                collision = _collides(
                    cache, box, moving_key, moving_meta, resident_geometry
                )
                cache.collisions[pair] = collision
            if collision:
                break
        else:
            return x_value, y_value, cache.translate(moving_key, box.geometry)
    return None


def _collides(cache, box, moving_key, moving_meta, resident_geometry) -> bool:
    resident_meta = cache.meta(resident_geometry)
    if moving_meta is not None and resident_meta is not None:
        verdict = classify_area_threshold(
            moving_meta,
            moving_key[1],
            moving_key[2],
            resident_meta,
            epsilon=_dense._EPSILON,
        )
        if verdict:
            return verdict > 0
    try:
        moved = cache.translate(moving_key, box.geometry)
        return moved.intersection(resident_geometry).area > _dense._EPSILON
    except Exception:
        return True


def _without_elongated_third(choose, max_aspect: float):
    """세 번째로 작은 방향이 너무 길쭉하면 다각형 탐색에서 뺀다."""

    def selective(prob_info, block_id, boxes, *args, **kwargs):
        if kwargs["orientation_limit"] >= 3 and len(boxes) >= 3:
            third = boxes[2]
            shorter = min(third.width, third.height)
            longer = max(third.width, third.height)
            if shorter > 0.0 and longer / shorter > max_aspect:
                boxes = (boxes[0], boxes[1], boxes[1], *boxes[2:])
        return choose(prob_info, block_id, boxes, *args, **kwargs)

    return selective


def build_schedule(
    prob_info: dict,
    *,
    third_orientation_max_aspect: float | None = None,
    **options: Any,
) -> tuple[Placement, ...]:
    """커널을 연결한 채로 ``build_dense_bitset_schedule``을 한 번 실행한다."""
    global _CACHE
    saved = (_dense._polygon_overflow_anchor, _dense._choose_placement, _CACHE)
    _CACHE = _BuildCache()
    _dense._polygon_overflow_anchor = _kernel_overflow_anchor
    if third_orientation_max_aspect is not None:
        _dense._choose_placement = _without_elongated_third(
            _dense._choose_placement, third_orientation_max_aspect
        )
    try:
        return _dense.build_dense_bitset_schedule(prob_info, **options)
    finally:
        _dense._polygon_overflow_anchor, _dense._choose_placement, _CACHE = saved
