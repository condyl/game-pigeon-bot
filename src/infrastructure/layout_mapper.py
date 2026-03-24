from src.domain.models import GameMode, WindowBounds
from src.game.board_detector import get_cached_board_rect, get_default_board_rect
from src.game.word_bites_board import WordBitesBoard


class LayoutMapper:
    def get_word_hunt_position(self, row: int, col: int, mode: GameMode, window: WindowBounds) -> tuple[int, int]:
        cached_rect = get_cached_board_rect(mode.value, window.__dict__) or get_default_board_rect(window.__dict__, mode.value)
        start_x, start_y, end_x, end_y = cached_rect
        board_size = 4 if mode == GameMode.WORD_HUNT_4X4 else 5
        cell_width = (end_x - start_x) / board_size
        cell_height = (end_y - start_y) / board_size
        screen_x = start_x + (cell_width * col) + (cell_width / 2)
        screen_y = start_y + (cell_height * row) + (cell_height / 2)
        return int(screen_x), int(screen_y)

    def get_anagram_position(self, index: int, mode: GameMode, window: WindowBounds) -> tuple[int, int]:
        capture_width = int(window.height * (9 / 19.5))
        capture_x = window.x + ((window.width - capture_width) // 2)
        capture_y = window.y

        if mode == GameMode.ANAGRAM6:
            start_y = int(window.height * 0.80)
            end_y = int(window.height * 0.85)
            start_x = int(capture_width * 0.03)
            end_x = int(capture_width * 0.97)
            num_letters = 6
        else:
            start_y = int(window.height * 0.80)
            end_y = int(window.height * 0.845)
            start_x = int(capture_width * 0.02)
            end_x = int(capture_width * 0.98)
            num_letters = 7
        board_width = end_x - start_x
        board_height = end_y - start_y
        letter_width = board_width / num_letters
        screen_x = capture_x + start_x + (letter_width * index) + (letter_width / 2)
        screen_y = capture_y + start_y + (board_height / 2)
        return int(screen_x), int(screen_y)

    def get_word_bites_position(self, row: int, col: int, window: WindowBounds) -> tuple[int, int]:
        start_y = int(window.height * 0.36)
        end_y = int(window.height * 0.85)
        start_x = int(window.width * 0.02)
        end_x = int(window.width * 0.98)
        cell_width = (end_x - start_x) / WordBitesBoard.COLS
        cell_height = (end_y - start_y) / WordBitesBoard.ROWS
        screen_x = window.x + start_x + (cell_width * col) + (cell_width / 2)
        screen_y = window.y + start_y + (cell_height * row) + (cell_height / 2)
        max_x = window.x + end_x - (cell_width / 4)
        return int(min(screen_x, max_x)), int(screen_y)
