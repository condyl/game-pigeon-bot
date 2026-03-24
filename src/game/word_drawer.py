import time
from typing import List, Tuple

import cv2
import numpy as np
import Quartz
import PIL.Image
from src.game.board_detector import (
    detect_word_hunt_board_rect,
    get_cached_board_rect,
    get_default_board_rect,
    project_image_rect_to_screen_rect,
    set_cached_board_rect,
)
from src.game.word_bites_board import Block, BlockType, WordBitesBoard
from src.game.word_finder import WordBitesMove, are_words_related
from src.utils.window import find_iphone_window


def _capture_window_image(window: dict, padding: int = 20) -> Tuple[PIL.Image.Image, Tuple[int, int]]:
    x = int(window["x"]) + padding
    y = int(window["y"]) + padding
    width = int(window["width"]) - (2 * padding)
    height = int(window["height"]) - (2 * padding)

    region = Quartz.CGRectMake(x, y, width, height)
    image = Quartz.CGWindowListCreateImage(
        region,
        Quartz.kCGWindowListOptionOnScreenOnly,
        Quartz.kCGNullWindowID,
        Quartz.kCGWindowImageDefault,
    )

    image_width = Quartz.CGImageGetWidth(image)
    image_height = Quartz.CGImageGetHeight(image)
    bytesperrow = Quartz.CGImageGetBytesPerRow(image)
    pixeldata = Quartz.CGDataProviderCopyData(Quartz.CGImageGetDataProvider(image))

    screenshot = PIL.Image.frombuffer(
        "RGBA",
        (image_width, image_height),
        bytes(pixeldata),
        "raw",
        "BGRA",
        bytesperrow,
        1,
    )

    return screenshot, (x, y)


def _get_word_hunt_board_rect(window: dict, game_version: str) -> Tuple[int, int, int, int]:
    cached_rect = get_cached_board_rect(game_version, window)
    if cached_rect is not None:
        return cached_rect

    screenshot, capture_origin = _capture_window_image(window)
    image_bgr = cv2.cvtColor(np.array(screenshot), cv2.COLOR_RGBA2BGR)
    image_rect = detect_word_hunt_board_rect(image_bgr)
    if image_rect is None:
        rect = get_default_board_rect(window, game_version)
    else:
        capture_size = (
            int(window["width"]) - 40,
            int(window["height"]) - 40,
        )
        image_size = (image_bgr.shape[1], image_bgr.shape[0])
        rect = project_image_rect_to_screen_rect(image_rect, capture_origin, capture_size, image_size)

    return set_cached_board_rect(game_version, window, rect)

def get_letter_position(x: int, y: int, game_version: str = "4x4") -> Tuple[int, int]:
    """
    Convert board coordinates to screen coordinates.
    Note: Input coordinates are (row, col) format
    """
    window = find_iphone_window()
    if not window:
        raise Exception("iPhone window not found")

    start_x, start_y, end_x, end_y = _get_word_hunt_board_rect(window, game_version)
    board_width = end_x - start_x
    board_height = end_y - start_y
    board_size = 4 if game_version == "4x4" else 5
    cell_width = board_width / board_size
    cell_height = board_height / board_size
    screen_x = start_x + (cell_width * y) + (cell_width / 2)
    screen_y = start_y + (cell_height * x) + (cell_height / 2)

    return (int(screen_x), int(screen_y))

def get_anagram_letter_position(x: int, y: int, game_version: str) -> Tuple[int, int]:
    """
    Convert anagram board coordinates to screen coordinates.
    Note: Input coordinates are (row, col) format
    """
    window = find_iphone_window()
    if not window:
        raise Exception("iPhone window not found")

    width = window['width']
    height = window['height']

    if game_version == "ANAGRAM6":
        start_y = int(height * 0.80)
        end_y = int(height * 0.85)
        start_x = int(width * 0.03)
        end_x = int(width * 0.97)
    else:
        start_y = int(height * 0.80)
        end_y = int(height * 0.845)
        start_x = int(width * 0.02)
        end_x = int(width * 0.98)

    board_width = end_x - start_x
    board_height = end_y - start_y

    num_letters = 6 if game_version == "ANAGRAM6" else 7

    letter_width = board_width / num_letters
    screen_x = window['x'] + start_x + (letter_width * y) + (letter_width / 2)
    screen_y = window['y'] + start_y + (board_height / 2)

    return (int(screen_x), int(screen_y))

def get_word_bites_position(row: int, col: int) -> Tuple[int, int]:
    """
    Convert Word Bites board coordinates to screen coordinates.
    Note: Input coordinates are (row, col) format where:
    - row: vertical position (0 at top, increasing downward)
    - col: horizontal position (0 at left, increasing rightward)
    """
    window = find_iphone_window()
    if not window:
        raise Exception("iPhone window not found")

    width = window['width']
    height = window['height']

    start_y = int(height * 0.36)
    end_y = int(height * 0.85)
    start_x = int(width * 0.02)
    end_x = int(width * 0.98)

    board_width = end_x - start_x
    board_height = end_y - start_y

    cell_width = board_width / WordBitesBoard.COLS
    cell_height = board_height / WordBitesBoard.ROWS

    screen_x = window['x'] + start_x + (cell_width * col) + (cell_width / 2)
    screen_y = window['y'] + start_y + (cell_height * row) + (cell_height / 2)

    max_x = window['x'] + end_x - (cell_width / 4)
    screen_x = min(screen_x, max_x)

    return (int(screen_x), int(screen_y))

def move_word_bites_block(block: Block, target_row: int, target_col: int, board: WordBitesBoard) -> bool:
    """
    Move a Word Bites block from its current position to a target position.
    Returns True if successful, False otherwise.
    """
    from_row, from_col = block.position

    try:
        actual_block = board.get_block_at(from_row, from_col)
        if actual_block != block:
            found = False
            for r in range(board.ROWS):
                for c in range(board.COLS):
                    check_block = board.get_block_at(r, c)
                    if check_block and check_block.letters == block.letters and check_block.type == block.type:
                        block = check_block
                        from_row, from_col = r, c
                        found = True
                        break
                if found:
                    break
            
            if not found:
                return False

        if block.type == BlockType.VERTICAL:
            if target_row + 1 >= board.ROWS:
                target_row -= 1
            if not (0 <= target_row + 1 < board.ROWS):
                return False
            for r in [target_row, target_row + 1]:
                existing = board.get_block_at(r, target_col)
                if existing and existing != block:
                    return False
        elif block.type == BlockType.HORIZONTAL:
            if target_col + 1 >= board.COLS:
                target_col -= 1
            if not (0 <= target_col + 1 < board.COLS):
                return False
            for c in [target_col, target_col + 1]:
                existing = board.get_block_at(target_row, c)
                if existing and existing != block:
                    return False

        start_x, start_y = get_word_bites_position(from_row, from_col)
        end_x, end_y = get_word_bites_position(target_row, target_col)

        try:
            move = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventMouseMoved, (start_x, start_y), 0)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, move)

            down = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventLeftMouseDown, (start_x, start_y), 0)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, down)
            time.sleep(0.001)

            drag = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventLeftMouseDragged, (end_x, end_y), 0)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, drag)
            time.sleep(0.001)

            up = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventLeftMouseUp, (end_x, end_y), 0)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, up)

            board.move_block(from_row, from_col, target_row, target_col)

            return True
        except Exception as e:
            print(f"Error moving block: {str(e)}")
            return False
    except Exception as e:
        print(f"Error in move_word_bites_block: {str(e)}")
        return False

def execute_word_bites_move(move: WordBitesMove, board: WordBitesBoard, preserve_word: bool = False) -> bool:
    """
    Execute a Word Bites move by moving all required blocks into position.
    Args:
        move: The move to execute
        board: The current board state
        preserve_word: If True, try to keep the word formed on the board for subsequent related words
    Returns:
        True if all blocks were moved successfully.
    """
    original_positions = {}
    for block in board.blocks:
        original_positions[block] = block.position

    word_positions = set()
    blocks_needed = {}
    used_blocks = set()

    updated_block_moves = []
    for original_block, target_pos in move.block_moves:
        letters = original_block.letters

        matching_blocks = []
        for letter in letters:
            letter_blocks = board.get_blocks_by_letter(letter)
            for block in letter_blocks:
                if block not in used_blocks and block.type == original_block.type:
                    if all(l in block.letters for l in letters):
                        matching_blocks.append(block)
                        break

        if not matching_blocks:
            for block in board.blocks:
                if block not in used_blocks and block.type == original_block.type:
                    if all(l in block.letters for l in letters):
                        matching_blocks.append(block)
                        break
        
        if not matching_blocks:
            return False

        current_block = matching_blocks[0]

        used_blocks.add(current_block)

        updated_block_moves.append((current_block, target_pos))

        row, col = target_pos
        word_positions.add((row, col))
        blocks_needed[target_pos] = current_block

        if current_block.type == BlockType.HORIZONTAL:
            word_positions.add((row, col + 1))
        elif current_block.type == BlockType.VERTICAL:
            word_positions.add((row + 1, col))

    blocks_to_clear = set()
    for pos in word_positions:
        row, col = pos
        block = board.get_block_at(row, col)
        if block:
            is_needed = False
            correct_position = False
            for needed_pos, needed_block in blocks_needed.items():
                if block == needed_block:
                    is_needed = True
                    if block.position == needed_pos:
                        correct_position = True
                    break
            
            if not is_needed or (is_needed and not correct_position):
                blocks_to_clear.add(block)

    blocks_to_clear = sorted(blocks_to_clear, key=lambda b: (-b.position[0], -b.position[1]))

    temp_positions = {}

    for block in blocks_to_clear:
        orig_pos = block.position

        temp_pos = None
        for r in range(board.ROWS - 1, -1, -1):
            for c in range(board.COLS - 1, -1, -1):
                if (r, c) in word_positions:
                    continue

                positions_needed = {(r, c)}
                if block.type == BlockType.HORIZONTAL:
                    if c + 1 >= board.COLS:
                        continue
                    if (r, c + 1) in word_positions:
                        continue
                    positions_needed.add((r, c + 1))
                elif block.type == BlockType.VERTICAL:
                    if r + 1 >= board.ROWS:
                        continue
                    if (r + 1, c) in word_positions:
                        continue
                    positions_needed.add((r + 1, c))

                can_place = True
                for pos_r, pos_c in positions_needed:
                    if not (0 <= pos_r < board.ROWS and 0 <= pos_c < board.COLS):
                        can_place = False
                        break
                    existing_block = board.get_block_at(pos_r, pos_c)
                    if existing_block and existing_block != block:
                        can_place = False
                        break
                
                if can_place:
                    temp_pos = (r, c)
                    break
            if temp_pos:
                break

        if temp_pos:
            if move_word_bites_block(block, temp_pos[0], temp_pos[1], board):
                temp_positions[block] = orig_pos
            else:
                restore_blocks(original_positions, board)
                return False
        else:
            restore_blocks(original_positions, board)
            return False

    sorted_moves = sorted(updated_block_moves, key=lambda x: (x[1][0], x[1][1]))

    success = True
    for _, (block, target_pos) in enumerate(sorted_moves):
        if block.position == target_pos:
            continue

        if not move_word_bites_block(block, target_pos[0], target_pos[1], board):
            success = False
            break

    if not success:
        restore_blocks(original_positions, board)
    elif not preserve_word:
        time.sleep(0.02)

    return success

def restore_blocks(original_positions: dict, board: WordBitesBoard) -> None:
    """Helper function to restore blocks to their original positions"""
    blocks_to_restore = sorted(original_positions.items(), 
                             key=lambda x: (-x[1][0], -x[1][1]))

    letter_to_blocks = {}
    for r in range(board.ROWS):
        for c in range(board.COLS):
            check_block = board.get_block_at(r, c)
            if check_block:
                letters_key = "".join(check_block.letters) + str(check_block.type)
                if letters_key not in letter_to_blocks:
                    letter_to_blocks[letters_key] = []
                letter_to_blocks[letters_key].append((check_block, (r, c)))

    moved_blocks = set()

    for original_block, orig_pos in blocks_to_restore:
        letters_key = "".join(original_block.letters) + str(original_block.type)
        matching_blocks = letter_to_blocks.get(letters_key, [])

        current_block = None
        current_pos = None

        for block, pos in matching_blocks:
            if pos != orig_pos and block not in moved_blocks:
                current_block = block
                current_pos = pos
                break

        if not current_block or current_pos == orig_pos:
            continue

        moved_blocks.add(current_block)

        move_word_bites_block(current_block, orig_pos[0], orig_pos[1], board)
        time.sleep(0.005)

def execute_word_bites_moves(
    moves: List[WordBitesMove],
    board: WordBitesBoard,
    deadline: float | None = None,
    time_provider=time.time,
) -> int:
    words_formed = 0
    last_word = None
    last_word_blocks = {}

    def expired() -> bool:
        return deadline is not None and time_provider() >= deadline

    for move in moves:
        if expired():
            return words_formed

        if last_word and are_words_related(last_word, move.word):
            if move.word.startswith(last_word):
                modified_block_moves = [
                    (block, target_pos)
                    for block, target_pos in move.block_moves
                    if target_pos not in last_word_blocks
                ]
                if modified_block_moves:
                    modified_move = WordBitesMove(move.word, modified_block_moves, move.score, move.is_vertical)
                    success = execute_word_bites_move(modified_move, board, True)
                else:
                    success = execute_word_bites_move(move, board, True)
            elif last_word.startswith(move.word):
                success = True
            else:
                success = execute_word_bites_move(move, board, True)
        else:
            success = execute_word_bites_move(move, board, True)

        if success:
            words_formed += 1
            last_word = move.word
            last_word_blocks = {}
            for _, pos in move.block_moves:
                actual_block = board.get_block_at(pos[0], pos[1])
                if actual_block:
                    last_word_blocks[pos] = actual_block
            time.sleep(0.01)
        else:
            time.sleep(0.01)
            last_word = None
            last_word_blocks = {}

    return words_formed

def draw_word(path: List[Tuple[int, int]], game_version: str = "4x4"):
    """Draw a word by dragging the mouse through the given path."""
    if not path:
        return

    start_x, start_y = get_letter_position(path[0][0], path[0][1], game_version)
    screen_x, screen_y = start_x, start_y

    try:
        move = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventMouseMoved, (start_x, start_y), 0)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, move)
        
        down = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventLeftMouseDown, (start_x, start_y), 0)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, down)

        for x, y in path[1:]:
            screen_x, screen_y = get_letter_position(x, y, game_version)
            drag = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventLeftMouseDragged, (screen_x, screen_y), 0)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, drag)
            time.sleep(0.02)

    finally:
        up = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventLeftMouseUp, (screen_x, screen_y), 0)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, up)
        time.sleep(0.02)

def draw_all_words(words: dict[str, List[Tuple[int, int]]], game_version: str = "4x4"):
    """
    Draw all words in the found_words dictionary.
    Draws longer words first (they're worth more points).
    """
    sorted_words = sorted(words.items(), key=lambda x: (-len(x[0]), x[0]))

    for word, path in sorted_words:
        draw_word(path, game_version)

def click_anagram_word(word: str, board: List[List[str]], game_version: str):
    """
    Click letters to spell out an anagram word, then click enter.
    Args:
        word: The word to enter
        board: Single-row grid of letters from get_game_board
        game_version: "ANAGRAM6" or "ANAGRAM7"
    """
    if not word:
        return

    window = find_iphone_window()
    if not window:
        raise Exception("iPhone window not found")

    enter_x_percent = 0.50
    enter_y_percent = 0.60

    enter_x = window['x'] + (window['width'] * enter_x_percent)
    enter_y = window['y'] + (window['height'] * enter_y_percent)

    try:
        available_letters = list(board[0])
        used_positions = set()

        for letter in word:
            letter = letter.upper()
            letter_pos = -1
            for i, board_letter in enumerate(available_letters):
                if board_letter == letter and i not in used_positions:
                    letter_pos = i
                    used_positions.add(i)
                    break
            
            if letter_pos == -1:
                print(f"Warning: Letter '{letter}' not found in remaining letters {[l for i,l in enumerate(available_letters) if i not in used_positions]}")
                continue

            x, y = get_anagram_letter_position(0, letter_pos, game_version)

            move = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventMouseMoved, (x, y), 0)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, move)

            down = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventLeftMouseDown, (x, y), 0)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, down)

            up = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventLeftMouseUp, (x, y), 0)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, up)
            time.sleep(0.05)

        move = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventMouseMoved, (enter_x, enter_y), 0)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, move)

        down = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventLeftMouseDown, (enter_x, enter_y), 0)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, down)

        up = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventLeftMouseUp, (enter_x, enter_y), 0)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, up)
        time.sleep(0.1)

    except Exception as e:
        print(f"Error clicking anagram word: {str(e)}")
