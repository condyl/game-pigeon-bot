from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from src.config.config import GAME_DURATION


class GameMode(str, Enum):
    WORD_HUNT_4X4 = "4x4"
    WORD_HUNT_5X5 = "5x5"
    WORD_HUNT_X = "X"
    WORD_HUNT_O = "O"
    ANAGRAM6 = "ANAGRAM6"
    ANAGRAM7 = "ANAGRAM7"
    WORD_BITES = "WORD_BITES"

    @property
    def is_anagram(self) -> bool:
        return self in {GameMode.ANAGRAM6, GameMode.ANAGRAM7}

    @property
    def is_word_hunt(self) -> bool:
        return self in {
            GameMode.WORD_HUNT_4X4,
            GameMode.WORD_HUNT_5X5,
            GameMode.WORD_HUNT_X,
            GameMode.WORD_HUNT_O,
        }

    @classmethod
    def from_value(cls, value: str | None) -> "GameMode | None":
        if value is None:
            return None
        try:
            return cls(value)
        except ValueError:
            return None


@dataclass(frozen=True)
class WindowBounds:
    x: int
    y: int
    width: int
    height: int
    pid: int | None = None
    window_id: int | None = None


@dataclass(frozen=True)
class SessionConfig:
    realistic_mode: bool = False
    target_score: int | None = None
    save_debug_screenshots: bool = False
    game_duration: int = GAME_DURATION


@dataclass(frozen=True)
class CapturedFrame:
    image: Any
    window: WindowBounds
    capture_origin: tuple[int, int]
    capture_size: tuple[int, int]


@dataclass
class SelectionStats:
    total_possible_score: int
    target_score: int | None
    selected_score: int
    length_distribution: dict[int, int] = field(default_factory=dict)
    examples: list[str] = field(default_factory=list)


@dataclass
class WordHuntPlan:
    words: dict[str, list[tuple[int, int]]]
    play_order: list[str]
    stats: SelectionStats


@dataclass
class AnagramPlan:
    words: list[str]
    stats: SelectionStats


@dataclass
class WordBitesPlan:
    moves: list[Any]
    stats: SelectionStats


@dataclass
class SessionSummary:
    mode: GameMode | None
    words_found: int = 0
    time_played: float = 0.0
    total_score: int | None = None
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class SessionResult:
    exit_code: int
    summary: SessionSummary
    error: str | None = None
