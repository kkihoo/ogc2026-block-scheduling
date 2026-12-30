"""instance의 크기와 모양을 보고 구성 알고리즘의 설정을 고른다."""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Any

from ogc_nexus.geometry.candidates import shape_geometry


_MIN_ADAPTIVE_HORIZON = 55.0
_FRIENDLY_THIRD_ASPECT = 1.75


@dataclass(frozen=True, slots=True)
class BuildPolicy:
    """구성 알고리즘 한 번에 쓰는 설정."""

    profile: str
    order_policy: str
    overflow_probes: int
    orientation_limit: int
    aspect_friendly: bool
    third_orientation_max_aspect: float | None = None

    @property
    def expanded_orientation(self) -> int:
        """방향을 더 많이 시험하는 lane에서 쓸 방향 수."""
        return max(self.orientation_limit, 8 if self.aspect_friendly else 4)

    def build_options(self, **overrides: Any) -> dict[str, Any]:
        """``build_schedule``에 넘길 인자를 만든다."""
        return {
            "order_policy": self.order_policy,
            "overflow_probes": self.overflow_probes,
            "orientation_limit": self.orientation_limit,
            "third_orientation_max_aspect": self.third_orientation_max_aspect,
            **overrides,
        }


def select_policy(prob_info: dict, budget_seconds: float) -> BuildPolicy:
    """블록 수, 방향별 가로세로 비율, 예산으로 설정을 정한다."""
    horizon = float(budget_seconds)
    if not math.isfinite(horizon) or horizon < 0.0:
        horizon = 0.0
    n_blocks = len(prob_info["blocks"])
    aspects = _third_box_aspects(prob_info)
    friendly = (
        bool(aspects) and statistics.median(aspects) <= _FRIENDLY_THIRD_ASPECT
    )
    base = BuildPolicy(
        profile="base",
        order_policy="atc",
        overflow_probes=_probe_depth(horizon, n_blocks),
        orientation_limit=2,
        aspect_friendly=friendly,
    )
    if horizon < _MIN_ADAPTIVE_HORIZON or not 0 < n_blocks <= 250:
        return base

    if n_blocks <= 150:
        if _small_keeps_base(prob_info):
            return base
        return BuildPolicy("small", "edd", 128, 3, friendly)
    if n_blocks <= 200:
        if not friendly:
            return BuildPolicy("medium", "edd", 128, 2, friendly)
        if _medium_keeps_base(prob_info):
            return base
        return BuildPolicy(
            "medium_friendly", "edd", 64, 3, friendly, _FRIENDLY_THIRD_ASPECT
        )
    if friendly:
        return BuildPolicy(
            "large_friendly", "atc", 48, 3, friendly, _FRIENDLY_THIRD_ASPECT
        )
    return BuildPolicy("large", "atc", 33, 2, friendly)


def _probe_depth(budget: float, n_blocks: int) -> int:
    """예산을 블록 수의 제곱으로 나눠 감당할 수 있는 탐색 깊이를 정한다."""
    if n_blocks <= 0 or budget <= 0.0:
        return 0
    normalized = budget * (250.0 / max(50, n_blocks)) ** 2
    for threshold, probes in ((122.0, 32), (84.0, 16), (51.0, 8), (32.0, 4)):
        if normalized >= threshold:
            return probes
    return 0


def _box_sizes(block: dict) -> list[tuple[float, float, int, float]]:
    """방향별 (넓이, 긴 변, 번호, 가로세로 비율)을 넓이 순으로 돌려준다."""
    sizes = []
    for shape_idx, shape in enumerate(block["shape"]):
        bounds = shape_geometry(shape).bounds
        width = float(bounds.max_x - bounds.min_x)
        height = float(bounds.max_y - bounds.min_y)
        if width > 0.0 and height > 0.0:
            longer = max(width, height)
            sizes.append(
                (width * height, longer, shape_idx, longer / min(width, height))
            )
    sizes.sort(key=lambda item: item[:3])
    return sizes


def _third_box_aspects(prob_info: dict) -> list[float]:
    sizes = (_box_sizes(block) for block in prob_info["blocks"])
    return [ranked[2][3] for ranked in sizes if len(ranked) >= 3]


def _mean_processing(prob_info: dict) -> float:
    blocks = prob_info["blocks"]
    return math.fsum(float(block["processing_time"]) for block in blocks) / len(
        blocks
    )


def _has_regular_timing(prob_info: dict) -> bool:
    """납기가 투입 가능일보다 늦지 않은 블록이 있으면 아래 규칙을 쓰지 않는다."""
    return all(
        block["processing_time"] > 0 and block["due_date"] > block["release_time"]
        for block in prob_info["blocks"]
    )


def _small_keeps_base(prob_info: dict) -> bool:
    if not _has_regular_timing(prob_info):
        return False
    blocks = prob_info["blocks"]
    bays = prob_info["bays"]
    if len(bays) == 3 and _mean_processing(prob_info) < 10.0:
        return True
    demand = math.fsum(
        _box_sizes(block)[0][0] * float(block["processing_time"])
        for block in blocks
    )
    capacity = math.fsum(float(bay["width"]) * float(bay["height"]) for bay in bays)
    span = max(block["due_date"] for block in blocks) - min(
        block["release_time"] for block in blocks
    )
    return prob_info["weights"]["w3"] >= 300.0 and demand / (capacity * span) < 0.55


def _medium_keeps_base(prob_info: dict) -> bool:
    if not _has_regular_timing(prob_info):
        return False
    bays = prob_info["bays"]
    median_height = statistics.median(float(bay["height"]) for bay in bays)
    return not (
        _mean_processing(prob_info) >= 14.0
        or (len(bays) == 3 and median_height >= 20.0)
    )
