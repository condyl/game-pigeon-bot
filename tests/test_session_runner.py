from dataclasses import dataclass

from src.application.session_runner import GameSessionRunner
from src.domain.models import CapturedFrame, GameMode, SelectionStats, SessionConfig, WindowBounds


class FakeLogger:
    def __init__(self):
        self.messages = []

    def info(self, message: str) -> None:
        self.messages.append(("info", message))

    def warning(self, message: str) -> None:
        self.messages.append(("warning", message))

    def error(self, message: str) -> None:
        self.messages.append(("error", message))


class FakeClock:
    def __init__(self):
        self.value = 100.0

    def now(self) -> float:
        return self.value

    def sleep(self, seconds: float) -> None:
        self.value += seconds


_MISSING = object()


class FakeWindowService:
    def __init__(self, window=_MISSING):
        self.window = WindowBounds(0, 0, 100, 200) if window is _MISSING else window

    def refresh(self, force_refresh: bool = False):
        return self.window


class FakeCapture:
    def capture_frame(self, window, mode=None):
        return CapturedFrame(image="frame", window=window, capture_origin=(0, 0), capture_size=(100, 200))


class FakeRecognizer:
    def __init__(self, mode=GameMode.ANAGRAM6, board=None):
        self.mode = mode
        self.board = board if board is not None else [["C", "A", "T", "S", "E", "R"]]

    def identify_mode(self, frame, save_debug=False):
        return self.mode

    def recognize_board(self, mode, frame, save_debug=False):
        return self.board


class FakeInput:
    def __init__(self):
        self.clicked_words = []
        self.drawn_paths = []
        self.executed_moves = []

    def move_pointer_away(self, window):
        return None

    def press_start(self, window):
        return True

    def draw_word(self, path, mode):
        self.drawn_paths.append((tuple(path), mode))

    def click_anagram_word(self, word, board, mode):
        self.clicked_words.append((word, mode))

    def execute_word_bites_moves(self, moves, board, deadline=None):
        self.executed_moves.append((moves, board))
        return len(moves)


def test_session_runner_handles_successful_anagram_flow():
    logger = FakeLogger()
    input_controller = FakeInput()
    runner = GameSessionRunner(
        config=SessionConfig(),
        window_service=FakeWindowService(),
        screen_capture=FakeCapture(),
        board_recognizer=FakeRecognizer(),
        input_controller=input_controller,
        clock=FakeClock(),
        logger=logger,
    )

    result = runner.run()

    assert result.exit_code == 0
    assert result.summary.mode == GameMode.ANAGRAM6
    assert input_controller.clicked_words


def test_session_runner_reports_window_failure():
    logger = FakeLogger()
    runner = GameSessionRunner(
        config=SessionConfig(),
        window_service=FakeWindowService(window=None),
        screen_capture=FakeCapture(),
        board_recognizer=FakeRecognizer(),
        input_controller=FakeInput(),
        clock=FakeClock(),
        logger=logger,
    )

    result = runner.run()

    assert result.exit_code == 1
    assert result.error == "Could not find iPhone window"


def test_session_runner_stops_when_time_expires_during_anagrams():
    logger = FakeLogger()
    clock = FakeClock()
    input_controller = FakeInput()

    def slow_click(word, board, mode):
        input_controller.clicked_words.append((word, mode))
        clock.sleep(0.6)

    input_controller.click_anagram_word = slow_click

    runner = GameSessionRunner(
        config=SessionConfig(game_duration=2),
        window_service=FakeWindowService(),
        screen_capture=FakeCapture(),
        board_recognizer=FakeRecognizer(board=[["C", "A", "T", "S", "E", "R"]]),
        input_controller=input_controller,
        clock=clock,
        logger=logger,
    )

    result = runner.run()

    assert result.exit_code == 0
    assert result.summary.details["timed_out"] is True
    assert result.summary.words_found == len(input_controller.clicked_words)
    assert result.summary.words_found > 0


def test_log_selection_stats_prints_total_words_after_distribution():
    logger = FakeLogger()
    runner = GameSessionRunner(
        config=SessionConfig(),
        window_service=FakeWindowService(),
        screen_capture=FakeCapture(),
        board_recognizer=FakeRecognizer(),
        input_controller=FakeInput(),
        clock=FakeClock(),
        logger=logger,
    )

    runner._log_selection_stats(
        SelectionStats(
            total_possible_score=100,
            target_score=None,
            selected_score=100,
            length_distribution={3: 2, 5: 4},
        ),
        "Word length distribution:",
    )

    info_messages = [message for level, message in logger.messages if level == "info"]

    assert info_messages[-3:] == [
        "3 letters: 2 words",
        "5 letters: 4 words",
        "Total words: 6",
    ]
