from src.application.interfaces import Clock, InputController, Logger, WindowService
from src.domain.models import GameMode, WindowBounds
from src.game.word_drawer import execute_word_bites_moves
from src.infrastructure.layout_mapper import LayoutMapper
from src.infrastructure.window_gesture import WindowGesture


class QuartzInputController(InputController):
    ANAGRAM_TAP_SETTLE = 0.01
    ANAGRAM_LETTER_PRESS = 0.018
    ANAGRAM_LETTER_GAP = 0.02
    ANAGRAM_SUBMIT_PRESS = 0.03
    ANAGRAM_SUBMIT_GAP = 0.08

    def __init__(self, window_service: WindowService, mapper: LayoutMapper, clock: Clock, logger: Logger):
        self.window_service = window_service
        self.mapper = mapper
        self.clock = clock
        self.logger = logger
        self._gesture: WindowGesture | None = None

    def press_start(self, window: WindowBounds) -> bool:
        if window.pid is None or window.window_id is None:
            raise RuntimeError("iPhone Mirroring window identity is required for background input")
        gesture = WindowGesture(window.pid, window.window_id)
        self._gesture = gesture
        for y_ratio in [0.66, 0.70, 0.74, 0.62, 0.66, 0.70]:
            gesture.click((window.width / 2, window.height * y_ratio))
            self.clock.sleep(0.12)
        return True

    def draw_word(self, path: list[tuple[int, int]], mode: GameMode) -> None:
        if not path:
            return
        window = self._require_window()
        positions = (self.mapper.get_word_hunt_position(row, col, mode, window) for row, col in path)
        gesture = self._require_gesture()
        gesture.swipe([self._to_local(gesture, x, y) for x, y in positions])
        self.clock.sleep(0.02)

    def click_anagram_word(self, word: str, board: list[list[str]], mode: GameMode) -> None:
        if not word:
            return
        window = self._require_window()
        available_letters = list(board[0])
        used_positions = set()
        for letter in word.upper():
            letter_pos = -1
            for index, board_letter in enumerate(available_letters):
                if board_letter == letter and index not in used_positions:
                    letter_pos = index
                    used_positions.add(index)
                    break
            if letter_pos == -1:
                remaining = [value for index, value in enumerate(available_letters) if index not in used_positions]
                self.logger.warning(f"Warning: Letter '{letter}' not found in remaining letters {remaining}")
                continue
            x, y = self.mapper.get_anagram_position(letter_pos, mode, window)
            self._tap(x, y, settle=self.ANAGRAM_TAP_SETTLE, hold=self.ANAGRAM_LETTER_PRESS)
            self.clock.sleep(self.ANAGRAM_LETTER_GAP)
        enter_x = window.x + (window.width * 0.50)
        enter_y = window.y + (window.height * 0.60)
        self._tap(enter_x, enter_y, settle=self.ANAGRAM_TAP_SETTLE, hold=self.ANAGRAM_SUBMIT_PRESS)
        self.clock.sleep(self.ANAGRAM_SUBMIT_GAP)

    def execute_word_bites_moves(self, moves, board, deadline: float | None = None) -> int:
        window = self._require_window()
        gesture = self._require_gesture()

        def drag_block(start, end):
            positions = (self.mapper.get_word_bites_position(row, col, window) for row, col in (start, end))
            gesture.swipe([self._to_local(gesture, x, y) for x, y in positions])

        return execute_word_bites_moves(
            moves, board, deadline=deadline, time_provider=self.clock.now, drag_block=drag_block
        )

    def _require_window(self) -> WindowBounds:
        window = self.window_service.refresh(force_refresh=False)
        if window is None:
            raise RuntimeError("iPhone window not found")
        return window

    def _require_gesture(self) -> WindowGesture:
        if self._gesture is None:
            raise RuntimeError("Background input was not initialized")
        return self._gesture

    @staticmethod
    def _to_local(gesture: WindowGesture, x: float, y: float) -> tuple[float, float]:
        left, top, _, _ = gesture.bounds
        return x - left, y - top

    def _move(self, x: float, y: float) -> None:
        gesture = self._require_gesture()
        gesture.move(self._to_local(gesture, x, y))

    def _mouse_down(self, x: float, y: float) -> None:
        gesture = self._require_gesture()
        gesture.mouse_down(self._to_local(gesture, x, y))

    def _mouse_up(self, x: float, y: float) -> None:
        gesture = self._require_gesture()
        gesture.mouse_up(self._to_local(gesture, x, y))

    def _tap(self, x: float, y: float, settle: float = 0.0, hold: float = 0.0) -> None:
        self._move(x, y)
        if settle:
            self.clock.sleep(settle)
        self._mouse_down(x, y)
        try:
            if hold:
                self.clock.sleep(hold)
        finally:
            self._mouse_up(x, y)
