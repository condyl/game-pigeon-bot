from src.game.word_bites_board import Block, BlockType, WordBitesBoard
from src.game.word_finder import find_word_bites_words


def test_vertical_word_finding():
    board = WordBitesBoard()
    board.add_block(Block(BlockType.SINGLE, ["T"], (0, 3)))
    board.add_block(Block(BlockType.SINGLE, ["E"], (1, 3)))
    board.add_block(Block(BlockType.SINGLE, ["S"], (2, 3)))
    board.add_block(Block(BlockType.SINGLE, ["T"], (3, 3)))
    board.add_block(Block(BlockType.SINGLE, ["C"], (4, 0)))
    board.add_block(Block(BlockType.SINGLE, ["A"], (4, 1)))
    board.add_block(Block(BlockType.SINGLE, ["T"], (4, 2)))

    moves = list(find_word_bites_words(board, min_length=3))
    words = {move.word for move in moves}

    assert "TEST" in words
    assert "CAT" in words
