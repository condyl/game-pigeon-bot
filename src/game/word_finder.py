from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, Iterable, Iterator, List, Optional, Set, Tuple

from src.config.config import WORD_LIST_PATH, WORD_SCORES
from src.game.word_bites_board import Block, BlockType, WordBitesBoard

_prefix_cache = {}

INF = 10**9

def get_prefix_set(valid_words):
    """Get or create prefix set for the given words."""
    cache_key = frozenset(valid_words)
    if cache_key not in _prefix_cache:
        prefixes = set()
        for word in valid_words:
            for i in range(1, len(word)):
                prefixes.add(word[:i])
        _prefix_cache[cache_key] = prefixes
    return _prefix_cache[cache_key]

@lru_cache(maxsize=1)
def load_word_lists() -> frozenset[str]:
    try:
        with open(WORD_LIST_PATH, "r", encoding="utf-8") as file:
            return frozenset(word.upper() for word in file.read().splitlines())
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Could not find word list file. Please ensure '{WORD_LIST_PATH}' exists.") from exc

def get_empty_cells(game_version: str) -> Set[Tuple[int, int]]:
    """Return set of coordinates for empty cells based on game version."""
    if game_version == "X":
        return {(2,0), (0,2), (4,2), (2,4)}
    elif game_version == "O":
        return {(0,0), (0,4), (2,2), (4,0), (4,4)}
    return set()

def find_words(board: List[List[str]], game_version: str = "4x4", min_length: int = 3):
    """
    Find all valid words in the game board.
    Returns a generator of tuples (word, path) as words are found.
    """
    valid_words = load_word_lists()
    board_size = len(board)
    empty_cells = get_empty_cells(game_version)
    
    # Create prefix set for faster lookups
    prefixes = get_prefix_set(valid_words)
    
    def is_valid_prefix(word: str) -> bool:
        return word in prefixes or word in valid_words
    
    def dfs(x: int, y: int, current_word: str, path: List[Tuple[int, int]], visited: Set[Tuple[int, int]]):
        current_word += board[x][y].upper()
        
        # Early termination if this prefix isn't valid
        if not is_valid_prefix(current_word):
            return
        
        if len(current_word) >= min_length and current_word in valid_words:
            yield (current_word, path.copy())
        
        # Stop exploring if word is too long (longest possible word)
        if len(current_word) >= 15:  # Adjust this value based on your word list
            return
            
        # Get valid neighbors first to avoid unnecessary iterations
        neighbors = []
        for dx, dy in [(-1,-1), (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0), (1,1)]:
            new_x, new_y = x + dx, y + dy
            if (0 <= new_x < board_size and 
                0 <= new_y < board_size and 
                (new_x, new_y) not in empty_cells and 
                (new_x, new_y) not in visited):
                neighbors.append((new_x, new_y))
        
        # Explore valid neighbors
        for next_x, next_y in neighbors:
            visited.add((next_x, next_y))
            path.append((next_x, next_y))
            yield from dfs(next_x, next_y, current_word, path, visited)
            path.pop()
            visited.remove((next_x, next_y))
    
    # Start DFS from each non-empty position on the board
    for x in range(board_size):
        for y in range(board_size):
            if (x, y) not in empty_cells and board[x][y].strip():
                visited = {(x, y)}
                yield from dfs(x, y, "", [(x, y)], visited)

def calculate_score(words: dict[str, List[Tuple[int, int]]]) -> int:
    return sum(get_word_score(word) for word in words)


def get_word_score(word: str) -> int:
    length = len(word)
    return WORD_SCORES.get(length, 400 * (length - 2))


def summarize_lengths(lengths) -> dict[int, int]:
    summary = {}
    for length in lengths:
        summary[length] = summary.get(length, 0) + 1
    return summary

def find_anagrams(board: List[List[str]], min_length: int = 3) -> dict[str, str]:
    """
    Find all valid words that can be made from the given letters.
    Args:
        board: Single-row grid of letters from get_game_board
        min_length: Minimum word length to consider
    Returns:
        Dictionary mapping found words to the letters used
    """
    valid_words = load_word_lists()
    
    # For anagrams, we expect a single row of letters
    if len(board) != 1:
        raise ValueError("Anagram board should be a single row of letters")
        
    # Convert board row to string of letters
    letters = ''.join(board[0]).replace(' ', '').upper()
    
    letter_counts = {}
    for letter in letters:
        letter_counts[letter] = letter_counts.get(letter, 0) + 1
    
    found_words = {}
    
    def can_make_word(word: str) -> bool:
        word_counts = {}
        for letter in word:
            word_counts[letter] = word_counts.get(letter, 0) + 1
            if word_counts[letter] > letter_counts.get(letter, 0):
                return False
        return True
    
    for word in valid_words:
        if len(word) >= min_length and len(word) <= len(letters):
            if can_make_word(word):
                found_words[word] = letters
    
    return found_words

@dataclass
class WordBitesMove:
    word: str
    block_moves: List[Tuple[Block, Tuple[int, int]]]
    score: int = 0
    is_vertical: bool = False

    def __post_init__(self):
        self.score = get_word_score(self.word)


@dataclass(slots=True)
class TrieNode:
    children: Dict[str, "TrieNode"] = field(default_factory=dict)
    is_word: bool = False
    shortest_word_length_from_here: int = INF
    shortest_extension_length: int = INF


@dataclass(frozen=True, slots=True)
class WordBitesLexicon:
    root: TrieNode
    max_length: int


@dataclass(frozen=True, slots=True)
class _BlockState:
    block: Block


@dataclass(frozen=True, slots=True)
class _PlacementOption:
    next_node: TrieNode
    letters: str
    target_pos: Tuple[int, int]
    target_mask: int


def _annotate_trie(node: TrieNode) -> int:
    shortest_here = 0 if node.is_word else INF
    shortest_extension = INF
    for child in node.children.values():
        child_shortest = _annotate_trie(child)
        shortest_here = min(shortest_here, 1 + child_shortest)
        shortest_extension = min(shortest_extension, 1 + child.shortest_word_length_from_here)
    node.shortest_word_length_from_here = shortest_here
    node.shortest_extension_length = shortest_extension
    return shortest_here


@lru_cache(maxsize=None)
def get_word_bites_lexicon(max_length: int) -> WordBitesLexicon:
    root = TrieNode()
    for word in load_word_lists():
        if not 3 <= len(word) <= max_length:
            continue
        node = root
        for letter in word:
            node = node.children.setdefault(letter, TrieNode())
        node.is_word = True
    _annotate_trie(root)
    return WordBitesLexicon(root=root, max_length=max_length)


def _cell_mask(row: int, col: int, cols: int) -> int:
    return 1 << (row * cols + col)


def _block_mask(block: Block, row: int, col: int, rows: int, cols: int) -> Optional[int]:
    if not (0 <= row < rows and 0 <= col < cols):
        return None
    if block.type == BlockType.SINGLE:
        return _cell_mask(row, col, cols)
    if block.type == BlockType.HORIZONTAL:
        if col + 1 >= cols:
            return None
        return _cell_mask(row, col, cols) | _cell_mask(row, col + 1, cols)
    if row + 1 >= rows:
        return None
    return _cell_mask(row, col, cols) | _cell_mask(row + 1, col, cols)


def _build_target_mask(block: Block, anchor: Tuple[int, int], rows: int, cols: int) -> Optional[int]:
    return _block_mask(block, anchor[0], anchor[1], rows, cols)


def _iter_candidate_block_indices(letter_masks: Dict[str, int], node: TrieNode, used_mask: int) -> Iterator[int]:
    candidate_mask = 0
    for letter in node.children:
        candidate_mask |= letter_masks.get(letter, 0)
    candidate_mask &= ~used_mask
    while candidate_mask:
        low_bit = candidate_mask & -candidate_mask
        yield low_bit.bit_length() - 1
        candidate_mask ^= low_bit


def _iter_block_placements(
    block: Block,
    node: TrieNode,
    is_vertical: bool,
    fixed_index: int,
    cursor: int,
    rows: int,
    cols: int,
) -> Iterator[_PlacementOption]:
    if is_vertical:
        if block.type == BlockType.VERTICAL:
            first = node.children.get(block.letters[0])
            if first is not None:
                second = first.children.get(block.letters[1])
                if second is not None:
                    anchor = (cursor, fixed_index)
                    target_mask = _build_target_mask(block, anchor, rows, cols)
                    if target_mask is not None:
                        yield _PlacementOption(second, "".join(block.letters), anchor, target_mask)
        elif block.type == BlockType.HORIZONTAL:
            first = node.children.get(block.letters[0])
            if first is not None:
                anchor = (cursor, fixed_index)
                target_mask = _build_target_mask(block, anchor, rows, cols)
                if target_mask is not None:
                    yield _PlacementOption(first, block.letters[0], anchor, target_mask)
            second = node.children.get(block.letters[1])
            if second is not None:
                anchor = (cursor, fixed_index - 1)
                target_mask = _build_target_mask(block, anchor, rows, cols)
                if target_mask is not None:
                    yield _PlacementOption(second, block.letters[1], anchor, target_mask)
        else:
            next_node = node.children.get(block.letters[0])
            if next_node is not None:
                anchor = (cursor, fixed_index)
                target_mask = _build_target_mask(block, anchor, rows, cols)
                if target_mask is not None:
                    yield _PlacementOption(next_node, block.letters[0], anchor, target_mask)
        return

    if block.type == BlockType.HORIZONTAL:
        first = node.children.get(block.letters[0])
        if first is not None:
            second = first.children.get(block.letters[1])
            if second is not None:
                anchor = (fixed_index, cursor)
                target_mask = _build_target_mask(block, anchor, rows, cols)
                if target_mask is not None:
                    yield _PlacementOption(second, "".join(block.letters), anchor, target_mask)
    elif block.type == BlockType.VERTICAL:
        first = node.children.get(block.letters[0])
        if first is not None:
            anchor = (fixed_index, cursor)
            target_mask = _build_target_mask(block, anchor, rows, cols)
            if target_mask is not None:
                yield _PlacementOption(first, block.letters[0], anchor, target_mask)
        second = node.children.get(block.letters[1])
        if second is not None:
            anchor = (fixed_index - 1, cursor)
            target_mask = _build_target_mask(block, anchor, rows, cols)
            if target_mask is not None:
                yield _PlacementOption(second, block.letters[1], anchor, target_mask)
    else:
        next_node = node.children.get(block.letters[0])
        if next_node is not None:
            anchor = (fixed_index, cursor)
            target_mask = _build_target_mask(block, anchor, rows, cols)
            if target_mask is not None:
                yield _PlacementOption(next_node, block.letters[0], anchor, target_mask)

def are_words_related(word1: str, word2: str) -> bool:
    """
    Check if two words are related (one is a derivative of the other).
    Words are considered related if:
    1. They are identical
    2. One word is a prefix of the other (e.g., "PLAY" and "PLAYER")
    3. They share a common stem (first 3-4 characters) without leading unrelated letters
    
    Examples of related words:
    - "think" and "thinks"
    - "think" and "thinker"
    - "run" and "running"
    - "play" and "player"
    
    The function ensures words don't have leading or trailing unrelated letters.
    For example, "UNTHINK" and "THINK" would not be considered related despite
    sharing a common stem, because "UNTHINK" has a leading "UN" that changes the meaning.
    """
    # Early return for identical words
    if word1 == word2:
        return True
    
    # Convert to uppercase for consistency only if needed
    if not word1.isupper():
        word1 = word1.upper()
    if not word2.isupper():
        word2 = word2.upper()
    
    # Early return for length difference > 4 (unlikely to be related)
    if abs(len(word1) - len(word2)) > 4:
        return False
    
    # Check if one word is a prefix of the other (fast check)
    if len(word1) < len(word2):
        return word2.startswith(word1)
    elif len(word2) < len(word1):
        return word1.startswith(word2)
    
    # For words of same length, check for common stem
    # Only consider words related if they both start with the same stem
    min_length = min(len(word1), len(word2))
    if min_length >= 3:
        stem_length = min(4, min_length)
        return word1[:stem_length] == word2[:stem_length]
    
    return False

def group_related_words(words_list: List[WordBitesMove]) -> List[List[WordBitesMove]]:
    """
    Group related words together so they can be played back-to-back.
    
    This function:
    1. Groups words that are related (share common stems or prefixes)
    2. Sorts words within each group by length (shortest to longest)
    3. Sorts groups by average points per word in the group (highest first)
    
    The resulting groups will be used by optimize_word_order to prioritize
    groups with higher average point value, maximizing gameplay efficiency.
    
    Returns:
        A list of lists, where each inner list contains related words.
    """
    if not words_list:
        return []
    
    # Create a copy of the list to avoid modifying the original
    remaining_words = words_list.copy()
    word_groups = []
    
    while remaining_words:
        # Start a new group with the first remaining word
        current_word = remaining_words[0]
        current_group = [current_word]
        remaining_words.remove(current_word)
        
        # Find all words related to the current group
        i = 0
        while i < len(remaining_words):
            # Check if this word is related to any word in the current group
            is_related = False
            for group_word in current_group:
                if are_words_related(group_word.word, remaining_words[i].word):
                    is_related = True
                    break
            
            if is_related:
                current_group.append(remaining_words[i])
                remaining_words.pop(i)
            else:
                i += 1
        
        # Sort words within the group by length (shortest to longest)
        current_group.sort(key=lambda m: (len(m.word), m.word))
        word_groups.append(current_group)
    
    # Sort groups by average points per word (highest first)
    word_groups.sort(key=lambda group: -sum(move.score for move in group) / len(group))
    
    return word_groups

def optimize_word_order(moves_list: List[WordBitesMove]) -> List[WordBitesMove]:
    """
    Optimize the order of words to prioritize high-scoring words first, then related words.
    
    This function will:
    1. Sort all words by their score (highest first)
    2. For words with similar scores (within a threshold), group related words together
    3. Sort words within each group by length (shortest to longest)
    4. Return a list with this optimized order, where:
       a. Highest scoring words come first
       b. Related words with similar scores are kept together
    
    This ensures that high-value words (e.g., a 2200-point word) are prioritized over
    groups of lower-scoring words, while still maintaining the efficiency of playing
    related words back-to-back when their scores are similar.
    """
    if not moves_list:
        return []
    
    # Define a threshold for considering scores "similar"
    # Words with scores within this threshold will be grouped if related
    SCORE_THRESHOLD = 400
    
    # First, sort all words by score (highest first)
    sorted_by_score = sorted(moves_list, key=lambda m: -m.score)
    
    # Group words with similar scores that are related
    result = []
    i = 0
    
    while i < len(sorted_by_score):
        current_word = sorted_by_score[i]
        current_score = current_word.score
        
        # Find all words with similar scores that are related to the current word
        related_group = [current_word]
        j = i + 1
        
        while j < len(sorted_by_score):
            next_word = sorted_by_score[j]
            
            # If the score difference is within the threshold and words are related
            if (current_score - next_word.score <= SCORE_THRESHOLD and 
                any(are_words_related(word.word, next_word.word) for word in related_group)):
                related_group.append(next_word)
                sorted_by_score.pop(j)
            else:
                j += 1
        
        # Sort words within the group by length (shortest to longest)
        # For words of the same length, sort alphabetically
        related_group.sort(key=lambda m: (len(m.word), m.word))
        
        # Add the group to the result
        result.extend(related_group)
        i += 1
    
    return result

def find_word_bites_words(board: WordBitesBoard, min_length: int = 3):
    """
    Find all possible words that can be made in Word Bites by moving blocks around.
    Only keeps one combination per word (first one found) since points can only be earned once.
    Args:
        board: The Word Bites board
        min_length: Minimum word length to consider
    Yields:
        WordBitesMove objects describing how to form each word, as they are found
    """
    blocks = board.blocks
    if not blocks:
        return

    max_length = max(board.ROWS, board.COLS)
    if min_length > max_length:
        return

    lexicon = get_word_bites_lexicon(max_length)
    rows = board.ROWS
    cols = board.COLS
    block_states: List[_BlockState] = []
    letter_masks: Dict[str, int] = {}
    for index, block in enumerate(blocks):
        block_states.append(_BlockState(block=block))
        block_bit = 1 << index
        for letter in block.letters:
            letter_masks[letter] = letter_masks.get(letter, 0) | block_bit

    found_words: Set[str] = set()
    capacity_cache: Dict[Tuple[int, bool], int] = {}

    def remaining_block_capacity(used_mask: int, is_vertical: bool) -> int:
        cache_key = (used_mask, is_vertical)
        if cache_key in capacity_cache:
            return capacity_cache[cache_key]
        capacity = 0
        for index, state in enumerate(block_states):
            if used_mask & (1 << index):
                continue
            if state.block.type == BlockType.SINGLE:
                capacity += 1
            elif is_vertical:
                capacity += 2 if state.block.type == BlockType.VERTICAL else 1
            else:
                capacity += 2 if state.block.type == BlockType.HORIZONTAL else 1
        capacity_cache[cache_key] = capacity
        return capacity

    def search_line(
        fixed_index: int,
        start_index: int,
        line_limit: int,
        is_vertical: bool,
    ) -> Iterator[WordBitesMove]:
        if line_limit - start_index < min_length:
            return
        dead_states = set()

        def dfs(
            node: TrieNode,
            word: str,
            cursor: int,
            used_mask: int,
            occupied_mask: int,
            moves: List[Tuple[Block, Tuple[int, int]]],
        ) -> Iterator[WordBitesMove]:
            state_key = (id(node), cursor, used_mask, occupied_mask)
            if state_key in dead_states:
                return False

            word_length = len(word)
            found_any = False
            if word_length >= min_length and node.is_word and word not in found_words:
                found_words.add(word)
                found_any = True
                yield WordBitesMove(word, moves.copy(), is_vertical=is_vertical)

            remaining_slots = line_limit - cursor
            if remaining_slots <= 0 or not node.children:
                if not found_any:
                    dead_states.add(state_key)
                return found_any

            min_needed = (
                node.shortest_word_length_from_here
                if word_length < min_length
                else node.shortest_extension_length
            )
            if min_needed == INF or min_needed > remaining_slots:
                if not found_any:
                    dead_states.add(state_key)
                return found_any

            max_additional = min(remaining_slots, remaining_block_capacity(used_mask, is_vertical))
            if word_length + max_additional < min_length:
                if not found_any:
                    dead_states.add(state_key)
                return found_any

            candidate_indices = tuple(_iter_candidate_block_indices(letter_masks, node, used_mask))
            if not candidate_indices:
                if not found_any:
                    dead_states.add(state_key)
                return found_any

            for block_index in candidate_indices:
                block_state = block_states[block_index]
                for option in _iter_block_placements(
                    block_state.block,
                    node,
                    is_vertical,
                    fixed_index,
                    cursor,
                    rows,
                    cols,
                ):
                    if occupied_mask & option.target_mask:
                        continue
                    moves.append((block_state.block, option.target_pos))
                    child_found = yield from dfs(
                        option.next_node,
                        word + option.letters,
                        cursor + len(option.letters),
                        used_mask | (1 << block_index),
                        occupied_mask | option.target_mask,
                        moves,
                    )
                    found_any = found_any or child_found
                    moves.pop()

            if not found_any:
                dead_states.add(state_key)
            return found_any

        yield from dfs(
            lexicon.root,
            "",
            start_index,
            0,
            0,
            [],
        )

    for col in range(cols):
        for start_row in range(rows):
            yield from search_line(col, start_row, rows, True)

    for row in range(rows):
        for start_col in range(cols):
            yield from search_line(row, start_col, cols, False)
