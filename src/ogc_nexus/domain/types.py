"""solver 안에서 주고받는 불변 자료형."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


def _require_int(name: str, value: object) -> int:
    """좌표와 날짜에 numpy 정수나 bool이 섞이는 것을 막는다."""
    if type(value) is not int:
        raise TypeError(f"{name} must be a Python int, got {type(value).__name__}")
    return value


@dataclass(frozen=True, slots=True)
class IndividualFit:
    """빈 bay에 블록 하나가 들어가는 자리."""

    block_id: int
    bay_id: int
    x: int
    y: int
    shape_idx: int

    def __post_init__(self) -> None:
        for name in ("block_id", "bay_id", "x", "y", "shape_idx"):
            _require_int(name, getattr(self, name))


@dataclass(frozen=True, slots=True)
class Placement:
    """블록 하나의 자리와 체류 기간 [entry_time, exit_time)."""

    block_id: int
    bay_id: int
    x: int
    y: int
    shape_idx: int
    entry_time: int
    exit_time: int

    def __post_init__(self) -> None:
        for name in (
            "block_id",
            "bay_id",
            "x",
            "y",
            "shape_idx",
            "entry_time",
            "exit_time",
        ):
            _require_int(name, getattr(self, name))
        if self.exit_time <= self.entry_time:
            raise ValueError(
                "internal occupancy intervals must be non-empty: "
                f"[{self.entry_time}, {self.exit_time})"
            )


@dataclass(frozen=True, slots=True)
class Event:
    """제출 형식의 ENTRY 또는 EXIT 한 건."""

    time: int
    kind: Literal["ENTRY", "EXIT"]
    block_id: int
    bay_id: int
    x: int | None = None
    y: int | None = None
    shape_idx: int | None = None

    def __post_init__(self) -> None:
        for name in ("time", "block_id", "bay_id"):
            _require_int(name, getattr(self, name))
        if self.kind not in ("ENTRY", "EXIT"):
            raise ValueError(f"unsupported event kind: {self.kind!r}")
        if self.kind == "ENTRY":
            for name in ("x", "y", "shape_idx"):
                _require_int(name, getattr(self, name))
        elif any(value is not None for value in (self.x, self.y, self.shape_idx)):
            raise ValueError("EXIT events must not carry placement fields")
