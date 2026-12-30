"""작은 합성 instance로 일정 생성과 전체 실행을 확인한다."""

import itertools
import random

import pytest

from ogc_nexus.construction import dense_bitset
from ogc_nexus.construction.kernel_builder import build_schedule
from ogc_nexus.construction.policy import select_policy


def make_problem(n_blocks=24, seed=7):
    """L자와 사각형 두 층으로 된 블록을 bay 두 개에 나눠 넣는 문제."""
    rng = random.Random(seed)

    def shape(width, height):
        cut_x, cut_y = width // 2, height // 2
        floor = [
            [0, 0], [width, 0], [width, cut_y], [cut_x, cut_y], [cut_x, height],
            [0, height],
        ]
        upper = [[0, 0], [width, 0], [width, 1], [0, 1]]
        return {"layers": [floor, upper]}

    blocks = []
    for _ in range(n_blocks):
        width, height = rng.randint(4, 9), rng.randint(4, 7)
        release, days = rng.randint(0, 12), rng.randint(12, 18)
        blocks.append(
            {
                "shape": [shape(width, height), shape(height, width)],
                "release_time": release,
                "processing_time": days,
                "due_date": release + days + rng.randint(0, 6),
                "workload": rng.randint(5, 40),
                "bay_preferences": [rng.randint(0, 10), rng.randint(0, 10)],
            }
        )
    return {
        "bays": [{"width": 30, "height": 12}, {"width": 24, "height": 14}],
        "blocks": blocks,
        "weights": {"w1": 1000, "w2": 5, "w3": 20},
    }


def _world(problem, placement):
    shape = problem["blocks"][placement.block_id]["shape"][placement.shape_idx]
    return dense_bitset.translate(
        dense_bitset._shape_union(shape), placement.x, placement.y
    )


def test_blocks_never_share_space():
    problem = make_problem()
    policy = select_policy(problem, 60.0)
    placements = build_schedule(problem, **policy.build_options())

    assert sorted(row.block_id for row in placements) == list(range(24))
    for row in placements:
        block = problem["blocks"][row.block_id]
        bay = problem["bays"][row.bay_id]
        left, bottom, right, top = _world(problem, row).bounds
        assert row.entry_time >= block["release_time"]
        assert row.exit_time - row.entry_time >= block["processing_time"]
        assert left >= 0 and bottom >= 0
        assert right <= bay["width"] and top <= bay["height"]
    for a, b in itertools.combinations(placements, 2):
        if (
            a.bay_id == b.bay_id
            and a.entry_time < b.exit_time
            and b.entry_time < a.exit_time
        ):
            assert _world(problem, a).intersection(_world(problem, b)).area < 1e-6


def test_kernel_builds_the_same_schedule_as_python():
    for seed in range(5):
        problem = make_problem(seed=seed)
        options = select_policy(problem, 60.0).build_options()
        fast = build_schedule(problem, **options)
        options.pop("third_orientation_max_aspect")
        assert fast == dense_bitset.build_dense_bitset_schedule(problem, **options)


def test_solver_returns_feasible_solution():
    official = pytest.importorskip("utils", reason="주최 측 utils.py가 필요하다")
    from ogc_nexus.api import algorithm

    problem = make_problem()
    result = official.check_feasibility(problem, algorithm(problem, 6))
    assert result["feasible"] is True
