"""대회 형식의 진입 함수."""

from __future__ import annotations

from typing import Any

from ogc_nexus.config import CONFIG
from ogc_nexus.orchestration.pipeline import run_pipeline


_LAST_REPORT: dict[str, Any] = {}


def algorithm(prob_info: dict, timelimit: float = 60) -> dict:
    """제한 시간 안에 블록 배치 일정을 만들어 제출 형식으로 돌려준다."""
    solution, report = run_pipeline(prob_info, timelimit, CONFIG)
    _LAST_REPORT.clear()
    _LAST_REPORT.update(report)
    return solution


def last_report() -> dict[str, Any]:
    """직전 실행에서 단계마다 얻은 목적함수와 선택된 경로."""
    return dict(_LAST_REPORT)
