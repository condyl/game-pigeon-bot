import Quartz

from src.application.interfaces import Clock, InputController, Logger, WindowService
from src.domain.models import GameMode, WindowBounds
from src.game.word_drawer import execute_word_bites_moves
from src.infrastructure.layout_mapper import LayoutMapper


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

    def move_pointer_away(self, window: WindowBounds) -> None:
        target_y = window.y + (window.height * 0.35)
        target_x = window.x + (window.width * 0.5)
        move = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventMouseMoved, (target_x, target_y), 0)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, move)

    def press_start(self, window: WindowBounds) -> bool:
        target_x = window.x + (window.width / 2)
        for y_ratio in [0.66, 0.70, 0.74, 0.62, 0.66, 0.70]:
            target_y = window.y + (window.height * y_ratio)
            self._click(target_x, target_y, pause=0.08)
            self.clock.sleep(0.12)
        return True

    def draw_word(self, path: list[tuple[int, int]], mode: GameMode) -> None:
        if not path:
            return
        window = self._require_window()
        start_x, start_y = self.mapper.get_word_hunt_position(path[0][0], path[0][1], mode, window)
        screen_x, screen_y = start_x, start_y
        self._move(start_x, start_y)
        self._mouse_down(start_x, start_y)
        try:
            for row, col in path[1:]:
                screen_x, screen_y = self.mapper.get_word_hunt_position(row, col, mode, window)
                drag = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventLeftMouseDragged, (screen_x, screen_y), 0)
                Quartz.CGEventPost(Quartz.kCGHIDEventTap, drag)
                self.clock.sleep(0.02)
        finally:
            self._mouse_up(screen_x, screen_y)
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
        return execute_word_bites_moves(moves, board, deadline=deadline)

    def _require_window(self) -> WindowBounds:
        window = self.window_service.refresh(force_refresh=False)
        if window is None:
            raise RuntimeError("iPhone window not found")
        return window

    def _move(self, x: float, y: float) -> None:
        move = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventMouseMoved, (x, y), 0)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, move)

    def _mouse_down(self, x: float, y: float) -> None:
        down = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventLeftMouseDown, (x, y), 0)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, down)

    def _mouse_up(self, x: float, y: float) -> None:
        up = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventLeftMouseUp, (x, y), 0)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, up)

    def _click(self, x: float, y: float, pause: float = 0.08) -> None:
        self._move(x, y)
        self.clock.sleep(0.15)
        self._mouse_down(x, y)
        self.clock.sleep(pause)
        self._mouse_up(x, y)

    def _tap(self, x: float, y: float, settle: float = 0.0, hold: float = 0.0) -> None:
        self._move(x, y)
        if settle:
            self.clock.sleep(settle)
        self._mouse_down(x, y)
        if hold:
            self.clock.sleep(hold)
        self._mouse_up(x, y)
