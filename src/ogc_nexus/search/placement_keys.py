"""일부 블록만 가장 아래 칸이 아닌 다른 높이에 놓아 보는 변형."""

from __future__ import annotations

import random
from collections.abc import Callable
from typing import Any

import ogc_nexus.construction.dense_bitset as _dense


def sparse_placement_keys(
    n_blocks: int,
    *,
    mutation_rate: float,
    seed: int,
) -> dict[int, float]:
    """블록마다 낮은 확률로 0과 1 사이의 높이 key를 준다."""
    rng = random.Random(seed)
    keys: dict[int, float] = {}
    for block_id in range(n_blocks):
        if rng.random() < mutation_rate:
            keys[block_id] = rng.random()
    return keys


def build_with_placement_keys(
    prob_info: dict,
    *,
    placement_keys: dict[int, float],
    builder: Callable[..., tuple],
    **options: Any,
) -> tuple:
    """key가 있는 블록만 빈 행 가운데 key 비율에 해당하는 행에 놓는다."""
    choose = _dense._choose_placement
    first_free = _dense._first_free_anchor
    current_key = 0.0

    def keyed_choose(prob_info, block_id, *args, **kwargs):
        nonlocal current_key
        current_key = placement_keys.get(block_id, 0.0)
        return choose(prob_info, block_id, *args, **kwargs)

    def keyed_first_free(box, bay_width, bay_height, residents, **kwargs):
        if kwargs["overflow_only"] or current_key <= 0.0:
            return first_free(box, bay_width, bay_height, residents, **kwargs)
        domain = _dense._anchor_domain(box, bay_width, bay_height)
        if domain is None:
            return None
        x_lower, _, y_lower, _ = domain
        rows = [
            (x_lower + (row & -row).bit_length() - 1, y_lower + index)
            for index, row in enumerate(_dense._free_rows(box, residents, domain))
            if row
        ]
        if not rows:
            return None
        x, y = rows[min(int(current_key * len(rows)), len(rows) - 1)]
        return x, y, None

    _dense._choose_placement = keyed_choose
    _dense._first_free_anchor = keyed_first_free
    try:
        return builder(prob_info, **options)
    finally:
        _dense._choose_placement = choose
        _dense._first_free_anchor = first_free
