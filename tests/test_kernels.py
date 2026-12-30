"""Cython 커널이 Python 기준 구현, Shapely와 같은 답을 내는지 확인한다."""

import random
from types import SimpleNamespace

import pytest
from shapely import MultiPoint, Polygon
from shapely.affinity import translate

from ogc_nexus.construction import dense_bitset
from ogc_nexus.geometry.triangle_collision import (
    classify_area_threshold,
    make_triangle_union_meta,
)
from ogc_nexus.native import anchor, rank, triangle_area


def _random_box(rng):
    return SimpleNamespace(
        min_x=rng.uniform(-3.0, 0.0),
        max_x=rng.uniform(0.1, 6.0),
        min_y=rng.uniform(-2.5, 0.0),
        max_y=rng.uniform(0.1, 5.0),
    )


def _random_residents(rng, count):
    residents = []
    for _ in range(count):
        left = rng.uniform(-6.0, 40.0)
        bottom = rng.uniform(-5.0, 26.0)
        residents.append(
            SimpleNamespace(
                bounds=SimpleNamespace(
                    left=left,
                    bottom=bottom,
                    right=left + rng.uniform(0.1, 9.0),
                    top=bottom + rng.uniform(0.1, 7.0),
                )
            )
        )
    return residents


def test_candidates_and_order_match_python():
    rng = random.Random(1)
    for _ in range(300):
        x_lower, y_lower = rng.randint(-3, 2), rng.randint(-2, 3)
        domain = (
            x_lower,
            x_lower + rng.randint(1, 35),
            y_lower,
            y_lower + rng.randint(1, 22),
        )
        box = _random_box(rng)
        extents = (box.min_x, box.max_x, box.min_y, box.max_y)
        residents = _random_residents(rng, rng.randint(1, 45))
        probes = rng.randint(1, 128)

        expected = dense_bitset._select_candidates(box, residents, domain, probes)
        candidates = anchor.selected_contact_candidates(
            *extents, residents, domain, probes, None
        )
        assert set(candidates) == expected
        assert rank.rank_contact_candidates(
            *extents, candidates, residents, 2, dense_bitset._EPSILON
        ) == dense_bitset._rank_candidates(box, candidates, residents)


def test_oversized_grid_is_rejected():
    with pytest.raises(MemoryError):
        anchor.selected_contact_candidates(
            0.0, 1.0, 0.0, 1.0, (), (0, 10_000, 0, 10_000), 8, None, 1_000
        )


def test_triangle_area_matches_shapely():
    rng = random.Random(2)

    def hull():
        return MultiPoint(
            [(rng.uniform(-8, 8), rng.uniform(-8, 8)) for _ in range(9)]
        ).convex_hull

    for _ in range(300):
        left, right = hull(), hull()
        x, y = rng.uniform(-14, 14), rng.uniform(-14, 14)
        area = triangle_area.intersection_area_until(
            make_triangle_union_meta(left).triangles,
            make_triangle_union_meta(right).triangles,
            x,
            y,
            0.0,
            0.0,
            1e300,
        )
        exact = translate(left, x, y).intersection(right).area
        assert area == pytest.approx(exact, rel=1e-9, abs=1e-8)


def test_definite_verdicts_match_exact_area():
    rng = random.Random(3)
    shapes = [
        Polygon([(0, 0), (9, 0), (8, 5), (3, 8), (0, 4)]),
        Polygon([(0, 0), (8, 0), (8, 2), (3, 2), (3, 7), (0, 7)]),
        Polygon([(0, 0), (7, 0), (5, 2), (8, 7), (1, 8)]),
    ]
    metas = [make_triangle_union_meta(shape) for shape in shapes]
    definite = 0
    for _ in range(2_000):
        i, j = rng.randrange(3), rng.randrange(3)
        x, y = rng.uniform(-12, 12), rng.uniform(-12, 12)
        verdict = classify_area_threshold(metas[i], x, y, metas[j])
        if verdict:
            overlap = translate(shapes[i], x, y).intersection(shapes[j]).area
            assert (verdict == 1) == (overlap > dense_bitset._EPSILON)
            definite += 1
    assert definite > 1_000
