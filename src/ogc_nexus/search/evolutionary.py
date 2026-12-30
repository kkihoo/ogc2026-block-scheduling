"""좋은 배치 순서 둘을 섞어 다음 세대의 출발점을 만든다."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from ogc_nexus.search.multistart import (
    Elite,
    TrajectoryOutcome,
    TrajectorySpec,
    recheck_elites,
)


@dataclass(frozen=True, slots=True)
class BreedingPair:
    """섞을 부모 둘. 방향 설정이 같은 것끼리만 묶는다."""

    name: str
    first: Elite
    second: Elite


def blend_ranks(
    first: Mapping[int, int],
    second: Mapping[int, int],
    first_weight: float,
) -> dict[int, int]:
    """블록별 순위를 가중 평균해 새 순서를 만든다."""
    if set(first) != set(second):
        raise ValueError("both parents must cover the same blocks")
    second_weight = 1.0 - first_weight
    keys = {
        block_id: first_weight * first[block_id] + second_weight * second[block_id]
        for block_id in range(len(first))
    }
    order = sorted(keys, key=lambda block_id: (keys[block_id], block_id))
    return {block_id: rank for rank, block_id in enumerate(order)}


def cross_ranks(
    first: Mapping[int, int],
    second: Mapping[int, int],
) -> dict[int, int]:
    """첫 부모의 가운데 3분의 1을 그대로 두고 나머지는 둘째 부모 순서로 채운다."""
    if set(first) != set(second):
        raise ValueError("both parents must cover the same blocks")
    order_a = sorted(first, key=lambda block_id: (first[block_id], block_id))
    order_b = sorted(second, key=lambda block_id: (second[block_id], block_id))
    n = len(order_a)
    start = int(n * (1.0 / 3.0))
    end = int(n * (2.0 / 3.0))
    inherited = order_a[start:end]
    kept = set(inherited)
    fill = [block_id for block_id in order_b if block_id not in kept]
    child = fill[:start] + inherited + fill[start:]
    return {block_id: rank for rank, block_id in enumerate(child)}


def _signature(ranks: Mapping[int, int]) -> tuple[tuple[int, int], ...]:
    return tuple(sorted(ranks.items()))


def _pair_score(first: Elite, second: Elite) -> tuple[float, float, int]:
    return (
        max(first.objective, second.objective),
        first.objective + second.objective,
        first.orientation_limit,
    )


def select_breeding_pairs(
    trajectories: Iterable[TrajectoryOutcome],
) -> tuple[BreedingPair, ...]:
    """다른 탐색끼리 한 쌍, 같은 탐색 안에서 한 쌍을 고른다."""
    valid = sorted(
        (row for row in trajectories if row.elites),
        key=lambda row: (row.objective, row.generation, row.name),
    )
    crossed: list[tuple[tuple, BreedingPair]] = []
    for index, left in enumerate(valid):
        first = left.elites[0]
        for right in valid[index + 1 :]:
            second = right.elites[0]
            if first.orientation_limit != second.orientation_limit:
                continue
            if _signature(first.ranks) == _signature(second.ranks):
                continue
            crossed.append(
                (
                    (*_pair_score(first, second), left.name, right.name),
                    BreedingPair(f"cross_{left.name}__{right.name}", first, second),
                )
            )

    lineage: list[tuple[tuple, BreedingPair]] = []
    for row in valid:
        first = row.elites[0]
        second = next(
            (
                elite
                for elite in row.elites[1:]
                if _signature(elite.ranks) != _signature(first.ranks)
            ),
            None,
        )
        if second is not None:
            lineage.append(
                (
                    (*_pair_score(first, second), row.name),
                    BreedingPair(f"lineage_{row.name}", first, second),
                )
            )

    return tuple(
        min(group, key=lambda item: item[0])[1]
        for group in (crossed, lineage)
        if group
    )


def recheck_pairs(
    prob_info: dict,
    pairs: Iterable[BreedingPair],
) -> tuple[BreedingPair, ...]:
    """부모 둘이 모두 공식 채점을 통과한 쌍만 남긴다."""
    return tuple(
        pair
        for pair in pairs
        if len(recheck_elites(prob_info, (pair.first, pair.second))) == 2
    )


def breeding_specs(
    pairs: Sequence[BreedingPair],
    *,
    generation: int,
    limit: int,
) -> tuple[TrajectorySpec, ...]:
    """쌍마다 50:50과 75:25로 섞고, 자리가 남으면 다른 방식도 쓴다."""
    children: list[tuple[str, BreedingPair, dict[int, int]]] = []
    for recipes in (
        (
            ("blend50", lambda a, b: blend_ranks(a, b, 0.50)),
            ("blend75", lambda a, b: blend_ranks(a, b, 0.75)),
        ),
        (
            ("blend25", lambda a, b: blend_ranks(a, b, 0.25)),
            ("cross", cross_ranks),
        ),
    ):
        for pair in pairs:
            for name, mix in recipes:
                children.append(
                    (
                        f"g{generation}_{pair.name}_{name}",
                        pair,
                        mix(pair.first.ranks, pair.second.ranks),
                    )
                )

    specs: list[TrajectorySpec] = []
    seen: set[tuple] = set()
    for name, pair, ranks in children:
        signature = _signature(ranks)
        if signature in seen:
            continue
        seen.add(signature)
        specs.append(
            TrajectorySpec(
                name=name,
                generation=generation,
                orientation_limit=pair.first.orientation_limit,
                initial_ranks=ranks,
            )
        )
        if len(specs) >= limit:
            break
    return tuple(specs)
