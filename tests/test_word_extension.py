from src.game.word_bites_board import Block, BlockType, WordBitesBoard
from src.game.word_drawer import execute_word_bites_moves
from src.game.word_finder import WordBitesMove


class MockBoard(WordBitesBoard):
    def __init__(self):
        self.ROWS = 9
        self.COLS = 8
        self.blocks = []
        self.moves_log = []
        self.letter_to_blocks = {}
        self.grid = [[None for _ in range(self.COLS)] for _ in range(self.ROWS)]
        self.add_block(Block(BlockType.SINGLE, ["I"], (0, 0)), combine=False)
        self.add_block(Block(BlockType.SINGLE, ["C"], (0, 1)), combine=False)
        self.add_block(Block(BlockType.SINGLE, ["E"], (0, 2)), combine=False)
        self.add_block(Block(BlockType.SINGLE, ["W"], (0, 3)), combine=False)
        self.add_block(Block(BlockType.HORIZONTAL, ["O", "R"], (0, 4)), combine=False)
        self.add_block(Block(BlockType.SINGLE, ["M"], (0, 6)), combine=False)
        self.add_block(Block(BlockType.SINGLE, ["S"], (0, 7)), combine=False)


def test_execute_word_bites_moves_reuses_previous_word_blocks(monkeypatch):
    import src.game.word_drawer as word_drawer

    board = MockBoard()

    def mock_move_word_bites_block(block, row, col, current_board):
        old_position = block.position
        block_index = next(
            index
            for index, existing in enumerate(current_board.blocks)
            if existing.letters == block.letters and existing.type == block.type
        )
        new_block = Block(block.type, list(block.letters), (row, col))
        current_board.blocks[block_index] = new_block
        current_board.moves_log.append((tuple(block.letters), old_position, (row, col)))
        return True

    monkeypatch.setattr(word_drawer, "move_word_bites_block", mock_move_word_bites_block)

    move1 = WordBitesMove(
        "ICEWORM",
        [
            (Block(BlockType.SINGLE, ["I"], (0, 0)), (3, 0)),
            (Block(BlockType.SINGLE, ["C"], (0, 1)), (3, 1)),
            (Block(BlockType.SINGLE, ["E"], (0, 2)), (3, 2)),
            (Block(BlockType.SINGLE, ["W"], (0, 3)), (3, 3)),
            (Block(BlockType.HORIZONTAL, ["O", "R"], (0, 4)), (3, 4)),
            (Block(BlockType.SINGLE, ["M"], (0, 6)), (3, 6)),
        ],
    )
    move2 = WordBitesMove(
        "ICEWORMS",
        move1.block_moves + [(Block(BlockType.SINGLE, ["S"], (0, 7)), (3, 7))],
    )

    execute_word_bites_moves([move1, move2], board)

    second_word_moves = [entry for entry in board.moves_log if entry[2] == (3, 7)]
    assert len(second_word_moves) == 1
    assert second_word_moves[0][0] == ("S",)
