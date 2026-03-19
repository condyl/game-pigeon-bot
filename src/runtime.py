import heapq
import os
import random
import signal
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from threading import Lock

from src.config.config import GAME_DURATION
from src.game.get_game_board import get_game_board
from src.game.identify_game_version import identify_game_version
from src.game.press_start_button import focus_and_click_start
from src.game.word_drawer import click_anagram_word, draw_word, execute_word_bites_move
from src.game.word_finder import (
    WordBitesMove,
    are_words_related,
    calculate_score,
    find_anagrams,
    find_word_bites_words,
    find_words,
    get_word_score,
    optimize_word_order,
    summarize_lengths,
)
from src.utils.window import find_iphone_window

WORD_HUNT_MIN_SCORE = 17500
WORD_HUNT_MAX_SCORE = 25000
WORD_BITES_MIN_SCORE = 20000
WORD_BITES_MAX_SCORE = 40000


@dataclass(order=True)
class PrioritizedWord:
    priority: int
    word: str = field(compare=False)
    path: list[tuple[int, int]] = field(compare=False)

    @classmethod
    def from_word(cls, word: str, path: list[tuple[int, int]]):
        return cls(priority=-len(word), word=word, path=path)


@dataclass(order=True)
class PrioritizedWordBitesMove:
    priority: float
    move: WordBitesMove = field(compare=False)

    @classmethod
    def from_move(cls, move: WordBitesMove):
        priority = -move.score
        if move.is_vertical:
            priority -= 0.1
        return cls(priority=priority, move=move)


@dataclass
class GameRuntime:
    realistic_mode: bool = False
    target_score: int | None = None
    save_debug_screenshots: bool = False
    words_found: int = 0
    game_version: str = "unknown"
    start_time: float = 0.0

    def timeout_handler(self, signum, frame):
        time_elapsed = time.time() - self.start_time
        print("\nTime's up! Game summary:")
        print("------------------------")
        if self.game_version == "unknown":
            print("Game version: Unknown - Game identification failed or timed out")
        else:
            print(f"Game version: {self.game_version}")
        print(f"Words found: {self.words_found}")
        print(f"Time played: {time_elapsed:.1f} seconds (of {GAME_DURATION} seconds)")
        print("Program terminated.")
        os._exit(0)

    def keyboard_interrupt_handler(self, signum, frame):
        print("\nProgram interrupted by user. Exiting...")
        os._exit(0)


def run_game(args) -> int:
    runtime = GameRuntime(
        realistic_mode=args.realistic,
        target_score=args.target,
        save_debug_screenshots=args.debug,
    )
    signal.signal(signal.SIGALRM, runtime.timeout_handler)
    signal.signal(signal.SIGINT, runtime.keyboard_interrupt_handler)

    print("Using CPU. Note: This module is much faster with a GPU.")
    print("Debug screenshots enabled" if runtime.save_debug_screenshots else "Debug screenshots disabled")
    print(
        "Running in REALISTIC mode - will aim for human-like scores"
        if runtime.realistic_mode
        else "Running in PERFECT mode - will find all possible words"
    )
    print("Starting game...")

    find_iphone_window(force_refresh=True)
    print("Waiting for game to load...")
    time.sleep(1)

    print("Clicking start button...")
    if not focus_and_click_start():
        print("Failed to click start button")
        return 1

    print("Waiting for game transition...")
    time.sleep(0.5)

    print("Identifying game version...")
    runtime.game_version = identify_game_version(save_debug=runtime.save_debug_screenshots)
    if not runtime.game_version:
        print("Failed to identify game version")
        return 1
    print(f"Detected game version: {runtime.game_version}")

    find_iphone_window(force_refresh=True)
    print(f"Capturing game board for {runtime.game_version}...")
    board = get_game_board(runtime.game_version, save_debug=runtime.save_debug_screenshots)
    if not board:
        print("Failed to capture game board")
        return 1

    print_board(board)

    runtime.start_time = time.time()
    signal.alarm(GAME_DURATION)
    print(f"Starting gameplay timer ({GAME_DURATION} seconds)...")
    find_iphone_window(force_refresh=True)

    if runtime.game_version == "WORD_BITES":
        play_word_bites(board, runtime)
    elif runtime.game_version.startswith("ANAGRAM"):
        play_anagrams(board, runtime)
    else:
        play_word_hunt(board, runtime)

    time.sleep(1)
    print("\nGame completed successfully!")
    os._exit(0)


def print_board(board) -> None:
    if isinstance(board, list):
        for row in board:
            print(" ".join(row))
    else:
        print(board)


def choose_target_score(total_possible_score: int, runtime: GameRuntime, minimum: int | None = None, maximum: int | None = None):
    if runtime.target_score is not None:
        target_score = min(runtime.target_score, int(total_possible_score * 0.8))
        print(f"Using specified target score: {target_score}")
        return target_score
    if not runtime.realistic_mode or minimum is None or maximum is None:
        return None
    target_score = min(random.randint(minimum, maximum), int(total_possible_score * 0.8))
    print(f"Target score for realistic mode: {target_score}")
    return target_score


def summarize_length_distribution(label: str, values) -> None:
    print(label)
    for length, count in sorted(summarize_lengths(values).items()):
        print(f"{length} letters: {count} words")


def build_related_words(words) -> dict[str, list[str]]:
    words = list(words)
    related_words = {word: [] for word in words}
    for word in words:
        for other_word in words:
            if word == other_word:
                continue
            if word in other_word or other_word in word:
                related_words[word].append(other_word)
            elif len(word) >= 3 and len(other_word) >= 3:
                prefix_len = min(len(word), len(other_word))
                if word[:prefix_len] == other_word[:prefix_len]:
                    related_words[word].append(other_word)
    return related_words


def reorder_for_human_like_play(items, get_length):
    grouped = defaultdict(list)
    for item in items:
        grouped[get_length(item)].append(item)

    ordered = []
    for start, stop, ratio in ((3, 5, 0.4), (5, 7, 0.3), (7, 15, 0.5)):
        batch = []
        for length in range(start, stop):
            entries = grouped.get(length, [])
            if not entries:
                continue
            num_to_take = max(1, int(len(entries) * ratio))
            batch.extend(entries[:num_to_take])
            grouped[length] = entries[num_to_take:]
        random.shuffle(batch)
        ordered.extend(batch)

    remaining = []
    for length in sorted(grouped):
        remaining.extend(grouped[length])
    random.shuffle(remaining)
    ordered.extend(remaining)
    return ordered


def apply_realistic_mode_word_hunt(all_words: dict[str, list[tuple[int, int]]], runtime: GameRuntime):
    total_possible_score = calculate_score(all_words)
    print(f"Total possible score: {total_possible_score}")
    target_score = choose_target_score(total_possible_score, runtime, WORD_HUNT_MIN_SCORE, WORD_HUNT_MAX_SCORE)
    if target_score is None:
        return all_words

    substring_freq = defaultdict(int)
    for word in all_words:
        lowered = word.lower()
        for length in range(3, len(word) + 1):
            for index in range(len(word) - length + 1):
                substring_freq[lowered[index : index + length]] += 1

    def get_word_value(word: str) -> int:
        lowered = word.lower()
        max_freq = 0
        for length in range(3, len(word) + 1):
            for index in range(len(word) - length + 1):
                max_freq = max(max_freq, substring_freq[lowered[index : index + length]])
        return max_freq

    word_groups = defaultdict(list)
    for word in all_words:
        lowered = word.lower()
        best_substring = ""
        best_value = 0
        for length in range(3, len(word) + 1):
            for index in range(len(word) - length + 1):
                substring = lowered[index : index + length]
                if substring_freq[substring] > best_value:
                    best_value = substring_freq[substring]
                    best_substring = substring
        word_groups[best_substring].append(word)

    sorted_groups = sorted(word_groups.items(), key=lambda item: (substring_freq[item[0]], len(item[1])), reverse=True)
    word_scores = {word: get_word_score(word) for word in all_words}
    selected_words = {}
    current_score = 0

    for _, group in sorted_groups:
        if current_score >= target_score:
            break
        sorted_words = sorted(group, key=len)
        num_to_take = max(1, int(len(sorted_words) * 0.7))
        if sorted_words:
            shortest = sorted_words[0]
            if shortest not in selected_words:
                selected_words[shortest] = all_words[shortest]
                current_score += word_scores[shortest]
        for word in sorted_words[1:num_to_take]:
            if current_score >= target_score:
                break
            if current_score + word_scores[word] > target_score:
                if current_score > target_score * 0.9:
                    break
                if len(word) > 6 and random.random() > 0.3:
                    continue
            selected_words[word] = all_words[word]
            current_score += word_scores[word]

    if current_score < target_score * 0.9:
        remaining_words = [word for word in all_words if word not in selected_words]
        remaining_words.sort(key=lambda word: (len(word), get_word_value(word)))
        for word in remaining_words:
            if current_score >= target_score:
                break
            if current_score + word_scores[word] > target_score:
                if current_score > target_score * 0.9:
                    break
                if random.random() > 0.3:
                    continue
            selected_words[word] = all_words[word]
            current_score += word_scores[word]

    if runtime.realistic_mode and runtime.target_score is None and current_score > WORD_HUNT_MAX_SCORE:
        print(f"Score {current_score} exceeds maximum target of {WORD_HUNT_MAX_SCORE}, removing some words...")
        for word in sorted(selected_words, key=lambda item: (-get_word_value(item), -len(item))):
            if current_score <= WORD_HUNT_MAX_SCORE:
                break
            current_score -= word_scores[word]
            del selected_words[word]

    print(f"\nSelected {len(selected_words)} words with a total score of {current_score}")
    print(f"Target was {target_score}, which is {current_score / target_score * 100:.1f}% of target")
    summarize_length_distribution("\nWord length distribution:", (len(word) for word in selected_words))

    print("\nExample word families:")
    shown_families = 0
    for substring, group in sorted_groups:
        if shown_families >= 5:
            break
        selected_family = [word for word in group if word in selected_words]
        if len(selected_family) >= 2:
            print(f"Family with '{substring}': {', '.join(sorted(selected_family, key=len))}")
            shown_families += 1

    return selected_words


def apply_realistic_mode_word_bites(all_moves: list[WordBitesMove], runtime: GameRuntime):
    total_possible_score = sum(move.score for move in all_moves)
    print(f"Total possible score: {total_possible_score}")
    target_score = choose_target_score(total_possible_score, runtime, WORD_BITES_MIN_SCORE, WORD_BITES_MAX_SCORE)
    if target_score is None:
        return all_moves

    moves_by_length = defaultdict(list)
    for move in all_moves:
        moves_by_length[len(move.word)].append(move)
    for length in moves_by_length:
        random.shuffle(moves_by_length[length])

    word_to_move = {move.word: move for move in all_moves}
    related_words = build_related_words(word_to_move)
    selected_moves = []
    selected_words = set()
    current_score = 0

    for length_range in (range(3, 6), range(6, 8), sorted(length for length in moves_by_length if length >= 8)):
        for length in length_range:
            if length not in moves_by_length or current_score >= target_score:
                continue
            if length <= 5:
                percentage = {3: 0.6, 4: 0.65, 5: 0.7}[length]
                skip_chance = 0.3
            elif length <= 7:
                percentage = {6: 0.6, 7: 0.55}[length]
                skip_chance = 0.4
            else:
                percentage = 0.5 if length == 8 else (0.4 if length == 9 else 0.3)
                skip_chance = 0.3
            num_to_take = max(1, int(len(moves_by_length[length]) * percentage))
            for move in moves_by_length[length][:num_to_take]:
                if move.word in selected_words:
                    continue
                if current_score + move.score > target_score:
                    if current_score > target_score * 0.9:
                        break
                    if random.random() > skip_chance:
                        continue
                selected_moves.append(move)
                selected_words.add(move.word)
                current_score += move.score
                for related_word in related_words[move.word]:
                    if related_word in selected_words or len(related_word) <= len(move.word):
                        continue
                    if random.random() < 0.7:
                        related_move = word_to_move[related_word]
                        selected_moves.append(related_move)
                        selected_words.add(related_word)
                        current_score += related_move.score
                        if current_score >= target_score:
                            break
                if current_score >= target_score:
                    break
        if current_score >= target_score:
            break

    if runtime.realistic_mode and runtime.target_score is None and current_score > WORD_BITES_MAX_SCORE:
        print(f"Score {current_score} exceeds maximum target of {WORD_BITES_MAX_SCORE}, removing some words...")
        relation_count = {
            move.word: sum(
                1
                for other_move in selected_moves
                if move.word != other_move.word and (move.word in other_move.word or other_move.word in move.word)
            )
            for move in selected_moves
        }
        for move in sorted(selected_moves, key=lambda item: (relation_count[item.word], -len(item.word), -item.score)):
            if current_score <= WORD_BITES_MAX_SCORE:
                break
            selected_moves.remove(move)
            selected_words.remove(move.word)
            current_score -= move.score

    print(f"Selected {len(selected_moves)} words with a total score of {current_score}")
    print(f"Target was {target_score}, which is {current_score / target_score * 100:.1f}% of target")
    summarize_length_distribution("Word length distribution:", (len(move.word) for move in selected_moves))
    return optimize_word_order(selected_moves)


def select_anagram_words(found_words: dict[str, str], runtime: GameRuntime):
    total_possible_score = calculate_score(found_words)
    print(f"Total possible anagram score: {total_possible_score}")
    if runtime.target_score is not None:
        target_score = min(runtime.target_score, int(total_possible_score * 0.8))
        print(f"Using specified target score: {target_score}")
    elif runtime.realistic_mode:
        target_percentage = random.uniform(0.6, 0.8)
        target_score = int(total_possible_score * target_percentage)
        print(f"Target anagram score: {target_score} ({target_percentage * 100:.1f}% of possible)")
    else:
        return sorted(found_words.keys(), key=lambda word: (-len(word), word))

    words_by_length = defaultdict(list)
    for word in found_words:
        words_by_length[len(word)].append(word)
    for length in words_by_length:
        random.shuffle(words_by_length[length])

    selected_words = []
    current_score = 0
    word_scores = {word: get_word_score(word) for word in found_words}
    related_words = build_related_words(found_words)

    for length in sorted(words_by_length):
        percentage = 0.7 if length <= 4 else (0.6 if length <= 6 else 0.5)
        num_to_take = max(1, int(len(words_by_length[length]) * percentage))
        for word in words_by_length[length][:num_to_take]:
            if current_score + word_scores[word] > target_score:
                if current_score > target_score * 0.9:
                    break
                if random.random() > 0.3:
                    continue
            selected_words.append(word)
            current_score += word_scores[word]
            for related_word in related_words[word]:
                if related_word in selected_words or len(related_word) <= len(word):
                    continue
                if random.random() < 0.7:
                    selected_words.append(related_word)
                    current_score += word_scores[related_word]
                    if current_score >= target_score:
                        break
            if current_score >= target_score:
                break

    print(f"Selected {len(selected_words)} anagram words with a total score of {current_score}")
    print(f"Target was {target_score}, which is {current_score / target_score * 100:.1f}% of target")
    summarize_length_distribution("Anagram word length distribution:", (len(word) for word in selected_words))
    print("Reordered anagram words for more human-like play pattern")
    return reorder_for_human_like_play(selected_words, len)


def play_word_bites(board, runtime: GameRuntime) -> None:
    print(board)
    print("Finding all Word Bites words first...")
    optimized_moves = optimize_word_order(list(find_word_bites_words(board)))
    runtime.words_found = len(optimized_moves)
    print(f"Found a total of {runtime.words_found} possible Word Bites words")
    print("Optimizing word order...")

    if runtime.realistic_mode or runtime.target_score is not None:
        optimized_moves = apply_realistic_mode_word_bites(optimized_moves, runtime)
        optimized_moves = reorder_for_human_like_play(optimized_moves, lambda move: len(move.word))
        print("Reordered moves for more human-like play pattern")

    move_queue = []
    heap_lock = Lock()
    for move in optimized_moves:
        with heap_lock:
            heapq.heappush(move_queue, PrioritizedWordBitesMove.from_move(move))
    with heap_lock:
        heapq.heappush(move_queue, PrioritizedWordBitesMove.from_move(WordBitesMove("", [], 0)))

    print("Starting to form words...")
    print("Executing all moves...")
    execute_word_bites_moves_from_heap(move_queue, heap_lock, board)


def play_anagrams(board, runtime: GameRuntime) -> None:
    print(" ".join(board[0]))
    print("Finding anagrams...")
    found_words = find_anagrams(board, min_length=3)
    runtime.words_found = len(found_words)
    print(f"Found {runtime.words_found} anagrams. Starting to click words...")
    sorted_words = select_anagram_words(found_words, runtime)
    for index, word in enumerate(sorted_words):
        if index % 10 == 0:
            print(f"Processed {index}/{len(sorted_words)} words...")
        click_anagram_word(word, board, runtime.game_version)
        time.sleep(0.01)

    print("\nFound Anagram Words:")
    for word in sorted(sorted_words, key=lambda item: (len(item), item)):
        print(word)
    print(f"\nTotal words found: {len(sorted_words)}")
    print(f"Total score: {calculate_score({word: found_words[word] for word in sorted_words})}")


def play_word_hunt(board, runtime: GameRuntime) -> None:
    for row in board:
        print(" ".join(row))
    print(f"Starting word hunt for {runtime.game_version}...")

    all_words = {}
    for word, path in find_words(board, runtime.game_version):
        if word not in all_words:
            all_words[word] = path

    if runtime.realistic_mode or runtime.target_score is not None:
        selected_words = apply_realistic_mode_word_hunt(all_words, runtime)
        play_order = reorder_for_human_like_play(list(selected_words), len)
    else:
        selected_words = all_words
        play_order = list(selected_words)

    word_queue = []
    heap_lock = Lock()
    words_found = 0

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(draw_words_from_heap, word_queue, heap_lock, runtime.game_version)
        for word in play_order:
            words_found += 1
            runtime.words_found = words_found
            with heap_lock:
                heapq.heappush(word_queue, PrioritizedWord.from_word(word, selected_words[word]))
            if words_found % 20 == 0:
                print(f"Found {words_found} words so far...")
        with heap_lock:
            heapq.heappush(word_queue, PrioritizedWord.from_word("", []))
        future.result(timeout=GAME_DURATION)

    print(f"Found a total of {words_found} words. Starting to draw words...")
    print("\nWord Hunt stats:")
    print(f"Words found: {words_found}")
    print(f"Time played: {time.time() - runtime.start_time:.1f} seconds")
    print("Program completed successfully.")
    os._exit(0)


def draw_words_from_heap(word_heap, heap_lock: Lock, game_version: str) -> None:
    words_drawn = 0
    while True:
        with heap_lock:
            if not word_heap:
                time.sleep(0.1)
                continue
            prioritized_word = heapq.heappop(word_heap)
        if not prioritized_word.word:
            print(f"\nAll words drawn! Total words: {words_drawn}")
            return
        draw_word(prioritized_word.path, game_version)
        words_drawn += 1


def execute_word_bites_moves_from_heap(move_heap, heap_lock: Lock, board) -> None:
    last_word = None
    last_word_blocks = {}
    vertical_words_count = 0
    horizontal_words_count = 0
    total_score = 0
    processed_count = 0
    total_moves = len(move_heap) - 1

    while True:
        with heap_lock:
            if not move_heap:
                time.sleep(0.05)
                continue
            prioritized_move = heapq.heappop(move_heap)

        if not prioritized_move.move.word:
            print(f"\nWord Bites stats:")
            print(f"Vertical words: {vertical_words_count}")
            print(f"Horizontal words: {horizontal_words_count}")
            print(f"Total score: {total_score}")
            return

        move = prioritized_move.move
        processed_count += 1
        if processed_count % 10 == 0 or processed_count == 1:
            orientation = "VERTICAL" if move.is_vertical else "HORIZONTAL"
            print(f"Playing word {processed_count}/{total_moves}: {move.word} ({move.score} pts) [{orientation}]")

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
            last_word = move.word
            last_word_blocks = {}
            for _, pos in move.block_moves:
                actual_block = board.get_block_at(pos[0], pos[1])
                if actual_block:
                    last_word_blocks[pos] = actual_block
            time.sleep(0.01)
            if move.is_vertical:
                vertical_words_count += 1
            else:
                horizontal_words_count += 1
            total_score += move.score
        else:
            time.sleep(0.01)
            last_word = None
            last_word_blocks = {}
