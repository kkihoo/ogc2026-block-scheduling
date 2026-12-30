"""60초 예산을 기준으로 정한 solver 설정."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SolverConfig:
    """단계별 시간과 경로 선택 기준."""

    workers: int = 4

    # 조합 탐색
    assignment_seconds: float = 6.0
    assignment_seconds_floor: float = 1.25
    repair_candidates: int = 64
    downstream_reserve_fraction: float = 0.27
    downstream_reserve_cap: float = 15.0

    # 순서 탐색으로 보내는 기준
    funnel_min_blocks: int = 150
    funnel_min_tardiness_share: float = 0.75
    funnel_min_seconds: float = 28.0
    funnel_policy_budget: float = 600.0
    steady_reserve_cap: float = 120.0


CONFIG = SolverConfig()
