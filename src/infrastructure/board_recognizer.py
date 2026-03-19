import os
import time

import cv2
import numpy as np

from src.domain.models import CapturedFrame, GameMode
from src.game.board_detector import (
    detect_word_hunt_board_rect,
    get_default_board_rect,
    project_image_rect_to_screen_rect,
    project_screen_rect_to_image_rect,
    set_cached_board_rect,
)
from src.game.get_game_board import find_game_board, is_mostly_blue, process_cell
from src.game.word_bites_board import Block, BlockType, WordBitesBoard
from src.utils.debug import ensure_debug_dir


def _count_significant_components(binary_mask, min_area=500):
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary_mask)
    if num_labels <= 1:
        return 0
    areas = stats[1:, cv2.CC_STAT_AREA]
    return sum(area >= min_area for area in areas)


class GamePigeonBoardRecognizer:
    def identify_mode(self, frame: CapturedFrame, save_debug: bool = False) -> GameMode | None:
        if save_debug:
            ensure_debug_dir()
        screenshot = frame.image
        if save_debug:
            screenshot.save(os.path.join(ensure_debug_dir(), "game_screenshot.png"))

        opencv_image = cv2.cvtColor(np.array(screenshot), cv2.COLOR_RGB2BGR)
        hsv = cv2.cvtColor(opencv_image, cv2.COLOR_BGR2HSV)
        green_mask = cv2.inRange(hsv, np.array([40, 40, 40]), np.array([80, 255, 255]))
        purple_mask = cv2.inRange(hsv, np.array([120, 20, 40]), np.array([150, 100, 255]))
        blue_mask = cv2.inRange(hsv, np.array([100, 50, 50]), np.array([120, 255, 255]))
        if save_debug:
            debug_dir = ensure_debug_dir()
            cv2.imwrite(os.path.join(debug_dir, "green_mask.png"), green_mask)
            cv2.imwrite(os.path.join(debug_dir, "purple_mask.png"), purple_mask)
            cv2.imwrite(os.path.join(debug_dir, "blue_mask.png"), blue_mask)

        width, height = opencv_image.shape[1], opencv_image.shape[0]
        green_pixels = np.sum(green_mask > 0)
        purple_pixels = np.sum(purple_mask > 0)
        blue_pixels = np.sum(blue_mask > 0)
        if blue_pixels > max(green_pixels, purple_pixels) and blue_pixels > (width * height * 0.3):
            return GameMode.WORD_BITES

        is_anagram = purple_pixels > green_pixels
        active_mask = purple_mask if is_anagram else green_mask
        mask_height = active_mask.shape[0]
        if is_anagram:
            crop_start = int(mask_height * 0.75)
            crop_end = int(mask_height * 0.85)
            cropped_mask = active_mask[crop_start:crop_end, :]
            _, cropped_mask = cv2.threshold(cropped_mask, 100, 255, cv2.THRESH_BINARY)
            kernel = np.ones((3, 3), np.uint8)
            cropped_mask = cv2.morphologyEx(cropped_mask, cv2.MORPH_CLOSE, kernel)
            cropped_mask = cv2.morphologyEx(cropped_mask, cv2.MORPH_OPEN, kernel)
        else:
            crop_start = int(mask_height * 0.4)
            cropped_mask = active_mask[crop_start:, :]

        if save_debug:
            cv2.imwrite(os.path.join(ensure_debug_dir(), "cropped_mask.png"), cropped_mask)

        inverted_mask = cv2.bitwise_not(cropped_mask)
        image_area = cropped_mask.shape[0] * cropped_mask.shape[1]
        min_component_area = max(500, int(image_area * 0.002))
        num_cells = _count_significant_components(inverted_mask, min_component_area)

        if is_anagram:
            if 5 <= num_cells <= 6:
                return GameMode.ANAGRAM6
            if 6 <= num_cells <= 7:
                return GameMode.ANAGRAM7
            return None
        if num_cells == 16:
            return GameMode.WORD_HUNT_4X4
        if num_cells == 20:
            return GameMode.WORD_HUNT_O
        if num_cells == 21:
            return GameMode.WORD_HUNT_X
        if num_cells == 25:
            return GameMode.WORD_HUNT_5X5
        return None

    def recognize_board(self, mode: GameMode, frame: CapturedFrame, save_debug: bool = False):
        screenshot = frame.image
        width, height = screenshot.size
        if mode.is_word_hunt:
            image_rect = detect_word_hunt_board_rect(cv2.cvtColor(np.array(screenshot), cv2.COLOR_RGBA2BGR))
            if image_rect is not None:
                board_rect = project_image_rect_to_screen_rect(
                    image_rect,
                    frame.capture_origin,
                    frame.capture_size,
                    (width, height),
                )
            else:
                board_rect = get_default_board_rect(frame.window.__dict__, mode.value)
                image_rect = project_screen_rect_to_image_rect(
                    board_rect,
                    frame.capture_origin,
                    frame.capture_size,
                    (width, height),
                )
            set_cached_board_rect(mode.value, frame.window.__dict__, board_rect)
            screenshot = screenshot.crop(
                (
                    max(0, image_rect[0]),
                    max(0, image_rect[1]),
                    min(width, image_rect[2]),
                    min(height, image_rect[3]),
                )
            )

        board_image = find_game_board(screenshot, mode.value, save_debug)
        if board_image is None:
            return None
        return self._build_board(mode, board_image, save_debug)

    def _build_board(self, mode: GameMode, board_image, save_debug: bool):
        height, width = board_image.shape[:2]
        if mode == GameMode.WORD_BITES:
            board = WordBitesBoard()
            timestamp = time.strftime("%Y%m%d-%H%M%S")
            cells_folder = ensure_debug_dir(f"cells_{timestamp}") if save_debug else None
            for row in range(board.ROWS):
                for col in range(board.COLS):
                    x1 = int(col * (width / board.COLS))
                    y1 = int(row * (height / board.ROWS))
                    x2 = int((col + 1) * (width / board.COLS))
                    y2 = int((row + 1) * (height / board.ROWS))
                    h_margin = int(width * 0.02)
                    v_margin = 4
                    cell = board_image[y1 + v_margin:y2 - v_margin, x1 + h_margin:x2 - h_margin]
                    if save_debug:
                        cv2.imwrite(f"{cells_folder}/cell_{row}_{col}.png", cell)
                    if is_mostly_blue(cell):
                        continue
                    letter = process_cell(cell, row, col, cells_folder)
                    if letter:
                        board.add_block(Block(type=BlockType.SINGLE, letters=[letter], position=(row, col)))
            return board

        if mode.is_anagram:
            num_letters = 6 if mode == GameMode.ANAGRAM6 else 7
            cell_width = width // num_letters
            if mode == GameMode.ANAGRAM7:
                h_padding = int(cell_width * 0.20)
                v_padding = 2
            else:
                h_padding = int(cell_width * 0.15)
                v_padding = 0
            row = []
            cells_folder = ensure_debug_dir(f"cells_{time.strftime('%Y%m%d-%H%M%S')}") if save_debug else None
            for index in range(num_letters):
                x = index * cell_width
                cell = board_image[v_padding:height - v_padding, x + h_padding:x + cell_width - h_padding]
                if save_debug:
                    cv2.imwrite(f"{cells_folder}/cell_0_{index}_margins.png", cell)
                row.append(process_cell(cell, 0, index, cells_folder if save_debug else None))
            return [row]

        empty_cells = set()
        if mode == GameMode.WORD_HUNT_X:
            empty_cells = {(2, 0), (0, 2), (4, 2), (2, 4)}
        elif mode == GameMode.WORD_HUNT_O:
            empty_cells = {(0, 0), (0, 4), (2, 2), (4, 0), (4, 4)}
        grid_size = 4 if mode == GameMode.WORD_HUNT_4X4 else 5
        cell_height = height // grid_size
        cell_width = width // grid_size
        cells_folder = ensure_debug_dir(f"cells_{time.strftime('%Y%m%d-%H%M%S')}") if save_debug else None
        grid = []
        for row in range(grid_size):
            values = []
            for col in range(grid_size):
                if (row, col) in empty_cells:
                    values.append(" ")
                    continue
                x = col * cell_width
                y = row * cell_height
                margin = 16
                cell = board_image[y + margin:y + cell_height - margin, x + margin:x + cell_width - margin]
                if save_debug:
                    cv2.imwrite(f"{cells_folder}/cell_{row}_{col}_margins.png", cell)
                values.append(process_cell(cell, row, col, cells_folder))
            grid.append(values)
        return grid
