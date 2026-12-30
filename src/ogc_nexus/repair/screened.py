"""비싼 공식 검사를 꼭 필요할 때만 부르는 수리 단계."""

from __future__ import annotations

from dataclasses import dataclass

from ogc_nexus.domain.codec import solution_to_placements
from ogc_nexus.domain.objective import objective_components
from ogc_nexus.geometry.triangle_collision import (
    TriangleUnionMeta,
    classify_area_threshold,
    make_triangle_union_meta,
)
from ogc_nexus.repair.target import RepairResult, relocate_to_targets
from ogc_nexus.validation.official import ValidationOutcome, validate_solution
from utils import Bay, Block, _poly_from_verts, check_entry


@dataclass(frozen=True, slots=True)
class _LayerMeta:
    skip: bool
    triangle: TriangleUnionMeta | None


class EntryScreen:
    """진입 가능 여부를 커널로 먼저 가리고, 애매하면 공식 함수에 맡긴다."""

    def __init__(self) -> None:
        self._local: dict[tuple[int, int], tuple[_LayerMeta, ...]] = {}
        self._world: dict[tuple[int, int, int, int], tuple[_LayerMeta, ...]] = {}

    @staticmethod
    def _make_layers(block: Block) -> tuple[_LayerMeta, ...]:
        rows = []
        for vertices in block.layers_at_pos():
            polygon = _poly_from_verts(vertices)
            if polygon is None:
                rows.append(_LayerMeta(skip=True, triangle=None))
                continue
            try:
                triangle = make_triangle_union_meta(polygon)
            except Exception:
                triangle = None
            rows.append(_LayerMeta(skip=False, triangle=triangle))
        return tuple(rows)

    def _local_layers(self, block: Block) -> tuple[_LayerMeta, ...]:
        key = (id(block.block_data), block.orient_idx)
        if key not in self._local:
            origin = Block(
                block_id=block.block_id,
                block_data=block.block_data,
                x=0,
                y=0,
                orient_idx=block.orient_idx,
            )
            self._local[key] = self._make_layers(origin)
        return self._local[key]

    def _world_layers(self, block: Block) -> tuple[_LayerMeta, ...]:
        key = (id(block.block_data), block.orient_idx, block.x, block.y)
        if key not in self._world:
            self._world[key] = self._make_layers(block)
        return self._world[key]

    def _classify(self, bay: Bay, residents: list[Block], block: Block) -> int:
        """1은 충돌, -1은 진입 가능, 0은 판단 보류."""
        if not bay.contains_block(block):
            return 0
        left, bottom, right, top = block.bounding_rect()
        for resident in residents:
            box = resident.bounding_rect()
            if not (
                left < box[2] and box[0] < right and bottom < box[3] and box[1] < top
            ):
                continue
            fixed_layers = self._world_layers(resident)
            for index, moving in enumerate(self._local_layers(block)):
                if moving.skip:
                    continue
                # 위에서 내려오는 층은 같은 높이와 그 위의 층에만 걸린다.
                for fixed in fixed_layers[index:]:
                    if fixed.skip:
                        continue
                    if moving.triangle is None or fixed.triangle is None:
                        return 0
                    verdict = classify_area_threshold(
                        moving.triangle,
                        float(block.x),
                        float(block.y),
                        fixed.triangle,
                        epsilon=0.0,
                    )
                    if verdict >= 0:
                        return verdict
        return -1

    def check_entry(
        self,
        bay: Bay,
        residents: list[Block],
        block: Block,
        fast: bool = False,
    ) -> list:
        """공식 ``check_entry``처럼 충돌이 있으면 비어 있지 않은 목록을 돌려준다."""
        verdict = self._classify(bay, residents, block)
        if verdict > 0:
            return [True]
        if verdict < 0:
            return []
        return check_entry(bay, residents, block, fast=fast)


def repair_target_misplacements(
    prob_info: dict,
    solution: dict,
    target_bay_ids: dict[int, int],
    *,
    deadline: float,
) -> RepairResult:
    """목적함수가 줄지 않을 후보는 공식 채점 없이 바로 버린다."""
    best: float | None = None
    screen = False

    def validate(prob_info: dict, solution: dict) -> ValidationOutcome:
        nonlocal best, screen
        predicted = objective_components(
            prob_info, solution_to_placements(solution)
        )["objective"]
        if screen and predicted >= best:
            return ValidationOutcome("SCREENED", True, predicted, None, None)

        outcome = validate_solution(prob_info, solution)
        if outcome.feasible and outcome.objective is not None:
            value = float(outcome.objective)
            if best is None:
                # 첫 해에서 계산식이 공식 값과 같을 때만 이후 후보를 미리 거른다.
                screen = predicted == value
            best = value if best is None else min(best, value)
        return outcome

    return relocate_to_targets(
        prob_info,
        solution,
        target_bay_ids,
        deadline=deadline,
        validate=validate,
        check_entry=EntryScreen().check_entry,
    )
