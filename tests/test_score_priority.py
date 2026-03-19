from dataclasses import dataclass

from src.game.word_finder import optimize_word_order


@dataclass
class MockMove:
    word: str
    block_moves: list
    score: int


def test_optimize_word_order_groups_related_words_within_score_threshold():
    moves = [
        MockMove("THINK", [], 1200),
        MockMove("THINKS", [], 1400),
        MockMove("THINKER", [], 1600),
        MockMove("JACKPOT", [], 2200),
    ]

    optimized = optimize_word_order(moves)

    assert [move.word for move in optimized[1:4]] == ["THINK", "THINKER", "THINKS"]
