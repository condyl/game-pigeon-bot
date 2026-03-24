from src.domain.models import GameMode, WindowBounds
from src.infrastructure.input_controller import QuartzInputController


class FakeClock:
    def __init__(self):
        self.elapsed = 0.0

    def now(self) -> float:
        return self.elapsed

    def sleep(self, seconds: float) -> None:
        self.elapsed += seconds


class FakeWindowService:
    def refresh(self, force_refresh: bool = False):
        return WindowBounds(0, 0, 100, 200)


class FakeMapper:
    def get_anagram_position(self, index: int, mode: GameMode, window: WindowBounds) -> tuple[int, int]:
        return (10 + index, 20)


class FakeLogger:
    def warning(self, message: str) -> None:
        return None


def test_anagram_click_path_uses_paced_taps():
    clock = FakeClock()
    controller = QuartzInputController(FakeWindowService(), FakeMapper(), clock, FakeLogger())
    events = []

    controller._move = lambda x, y: events.append(("move", x, y))
    controller._mouse_down = lambda x, y: events.append(("down", x, y))
    controller._mouse_up = lambda x, y: events.append(("up", x, y))

    controller.click_anagram_word("CAT", [["C", "A", "T", "S", "E", "R"]], GameMode.ANAGRAM6)

    assert round(clock.elapsed, 3) == 0.264
    assert len(events) == 12
