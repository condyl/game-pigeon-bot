from src.game import word_finder
from src.game.word_bites_board import Block, BlockType, WordBitesBoard
from src.game.word_finder import find_word_bites_words


def use_dictionary(monkeypatch, words):
    monkeypatch.setattr(word_finder, "load_word_lists", lambda: frozenset(word.upper() for word in words))
    word_finder.get_word_bites_lexicon.cache_clear()


def build_board(*blocks):
    board = WordBitesBoard()
    for block_type, letters, position in blocks:
        board.add_block(Block(block_type, letters, position), combine=False)
    return board


def get_move(moves, word):
    return next(move for move in moves if move.word == word)


def legacy_find_word_bites_words(board: WordBitesBoard, valid_words, min_length=3):
    found_words = set()
    blocks = board.blocks
    letter_to_blocks = {}
    for block in blocks:
        for letter in block.letters:
            letter_to_blocks.setdefault(letter, []).append(block)

    def try_form_word(word, row, start_col):
        moves = []
        col = start_col
        i = 0
        while i < len(word):
            letter = word[i]
            available_blocks = [block for block in letter_to_blocks.get(letter, []) if block not in {move[0] for move in moves}]
            if not available_blocks:
                return None
            placed = False
            for block in available_blocks:
                if block.type == BlockType.HORIZONTAL:
                    if block.letters[0] == letter and i + 1 < len(word) and block.letters[1] == word[i + 1]:
                        if block.position[1] + 1 < board.COLS:
                            moves.append((block, (row, col)))
                            col += 2
                            i += 2
                            placed = True
                            break
                elif block.type == BlockType.VERTICAL:
                    if block.letters[0] == letter:
                        moves.append((block, (row, col)))
                        col += 1
                        i += 1
                        placed = True
                        break
                    if block.letters[1] == letter and row > 0:
                        moves.append((block, (row - 1, col)))
                        col += 1
                        i += 1
                        placed = True
                        break
                else:
                    moves.append((block, (row, col)))
                    col += 1
                    i += 1
                    placed = True
                    break
            if not placed:
                return None
        return moves

    def try_form_vertical_word(word, start_row, col):
        moves = []
        row = start_row
        i = 0
        while i < len(word):
            letter = word[i]
            available_blocks = [block for block in letter_to_blocks.get(letter, []) if block not in {move[0] for move in moves}]
            if not available_blocks:
                return None
            placed = False
            for block in available_blocks:
                if block.type == BlockType.VERTICAL:
                    if block.letters[0] == letter and i + 1 < len(word) and block.letters[1] == word[i + 1]:
                        moves.append((block, (row, col)))
                        row += 2
                        i += 2
                        placed = True
                        break
                elif block.type == BlockType.HORIZONTAL:
                    if block.letters[0] == letter:
                        moves.append((block, (row, col)))
                        row += 1
                        i += 1
                        placed = True
                        break
                    if block.letters[1] == letter and col > 0:
                        moves.append((block, (row, col - 1)))
                        row += 1
                        i += 1
                        placed = True
                        break
                else:
                    moves.append((block, (row, col)))
                    row += 1
                    i += 1
                    placed = True
                    break
            if not placed:
                return None
        return moves

    moves = []
    for col in range(board.COLS):
        for start_row in range(board.ROWS):
            for word in valid_words:
                if len(word) < min_length or start_row + len(word) > board.ROWS or word in found_words:
                    continue
                match = try_form_vertical_word(word, start_row, col)
                if match:
                    found_words.add(word)
                    moves.append(word)
    for row in range(board.ROWS):
        for start_col in range(board.COLS):
            for word in valid_words:
                if len(word) < min_length or start_col + len(word) > board.COLS or word in found_words:
                    continue
                match = try_form_word(word, row, start_col)
                if match:
                    found_words.add(word)
                    moves.append(word)
    return set(moves)


def test_word_bites_finds_horizontal_and_vertical_words(monkeypatch):
    use_dictionary(monkeypatch, {"TEST", "CAT"})
    board = build_board(
        (BlockType.SINGLE, ["T"], (0, 0)),
        (BlockType.SINGLE, ["E"], (1, 0)),
        (BlockType.SINGLE, ["S"], (2, 0)),
        (BlockType.SINGLE, ["T"], (3, 0)),
        (BlockType.SINGLE, ["C"], (8, 5)),
        (BlockType.SINGLE, ["A"], (8, 6)),
        (BlockType.SINGLE, ["T"], (8, 7)),
    )

    words = {move.word for move in find_word_bites_words(board)}
    assert "TEST" in words
    assert "CAT" in words


def test_word_bites_backtracks_to_use_same_orientation_double(monkeypatch):
    use_dictionary(monkeypatch, {"SEAT"})
    blocking_vertical = Block(BlockType.VERTICAL, ["A", "X"], (0, 0))
    completing_horizontal = Block(BlockType.HORIZONTAL, ["A", "T"], (0, 2))
    board = build_board(
        (BlockType.SINGLE, ["S"], (8, 0)),
        (BlockType.SINGLE, ["E"], (8, 1)),
        (blocking_vertical.type, list(blocking_vertical.letters), blocking_vertical.position),
        (completing_horizontal.type, list(completing_horizontal.letters), completing_horizontal.position),
    )

    moves = list(find_word_bites_words(board))
    move = get_move(moves, "SEAT")

    assert any(block == completing_horizontal for block, _ in move.block_moves)
    assert not any(block == blocking_vertical for block, _ in move.block_moves)


def test_word_bites_uses_horizontal_double_chunk(monkeypatch):
    use_dictionary(monkeypatch, {"EAT"})
    horizontal = Block(BlockType.HORIZONTAL, ["A", "T"], (0, 0))
    board = build_board(
        (BlockType.SINGLE, ["E"], (8, 0)),
        (horizontal.type, list(horizontal.letters), horizontal.position),
    )

    move = get_move(list(find_word_bites_words(board)), "EAT")
    assert any(block == horizontal for block, _ in move.block_moves)
    assert move.is_vertical is False


def test_word_bites_uses_vertical_double_chunk(monkeypatch):
    use_dictionary(monkeypatch, {"EAT"})
    vertical = Block(BlockType.VERTICAL, ["E", "A"], (0, 0))
    board = build_board(
        (vertical.type, list(vertical.letters), vertical.position),
        (BlockType.SINGLE, ["T"], (8, 0)),
    )

    move = get_move(list(find_word_bites_words(board)), "EAT")
    assert any(block == vertical for block, _ in move.block_moves)
    assert move.is_vertical is True


def test_word_bites_uses_cross_orientation_second_letter(monkeypatch):
    use_dictionary(monkeypatch, {"CAT"})
    c_block = Block(BlockType.VERTICAL, ["Q", "C"], (0, 0))
    board = build_board(
        (c_block.type, list(c_block.letters), c_block.position),
        (BlockType.SINGLE, ["A"], (8, 0)),
        (BlockType.SINGLE, ["T"], (8, 1)),
    )

    move = get_move(list(find_word_bites_words(board)), "CAT")
    target_pos = next(target for block, target in move.block_moves if block == c_block)
    assert target_pos == (0, 0)


def test_word_bites_allows_reusing_cells_freed_by_other_moves(monkeypatch):
    use_dictionary(monkeypatch, {"CAT"})
    board = WordBitesBoard()
    reserved = {(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)}
    for row in range(board.ROWS):
        for col in range(board.COLS):
            if (row, col) in reserved:
                continue
            board.add_block(Block(BlockType.SINGLE, ["X"], (row, col)), combine=False)
    board.add_block(Block(BlockType.SINGLE, ["T"], (0, 0)), combine=False)
    board.add_block(Block(BlockType.SINGLE, ["C"], (1, 0)), combine=False)
    board.add_block(Block(BlockType.SINGLE, ["A"], (1, 1)), combine=False)

    move = get_move(list(find_word_bites_words(board)), "CAT")
    positions = {block.letters[0]: target for block, target in move.block_moves}
    assert positions["C"] == (0, 0)
    assert positions["T"] != (0, 0)
    assert len(set(positions.values())) == 3


def test_word_bites_returns_each_word_once(monkeypatch):
    use_dictionary(monkeypatch, {"CAT"})
    board = build_board(
        (BlockType.SINGLE, ["C"], (8, 0)),
        (BlockType.SINGLE, ["C"], (8, 1)),
        (BlockType.SINGLE, ["A"], (8, 2)),
        (BlockType.SINGLE, ["T"], (8, 3)),
    )

    moves = [move for move in find_word_bites_words(board) if move.word == "CAT"]
    assert len(moves) == 1


def test_word_bites_solver_is_a_superset_of_legacy_fixture(monkeypatch):
    words = {"CAT", "ACT", "SCAT", "EAT", "ATE", "TEA", "TEST", "SET", "SEA"}
    use_dictionary(monkeypatch, words)
    board = build_board(
        (BlockType.SINGLE, ["C"], (8, 0)),
        (BlockType.SINGLE, ["A"], (8, 1)),
        (BlockType.SINGLE, ["T"], (8, 2)),
        (BlockType.SINGLE, ["E"], (7, 0)),
        (BlockType.SINGLE, ["S"], (7, 1)),
        (BlockType.HORIZONTAL, ["A", "T"], (0, 0)),
        (BlockType.VERTICAL, ["T", "E"], (0, 3)),
    )

    new_words = {move.word for move in find_word_bites_words(board)}
    legacy_words = legacy_find_word_bites_words(board, {word.upper() for word in words})

    assert legacy_words <= new_words
