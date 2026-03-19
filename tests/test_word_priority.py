from dataclasses import dataclass

from src.game.word_finder import optimize_word_order


@dataclass
class MockMove:
    word: str
    block_moves: list
    score: int


def test_optimize_word_order_prioritizes_high_scoring_unrelated_words():
    moves = [
        MockMove("THINK", [], 1200),
        MockMove("THINKS", [], 1400),
        MockMove("QUIZZICAL", [], 3600),
        MockMove("PLAY", [], 1100),
    ]

    optimized = optimize_word_order(moves)

    assert optimized[0].word == "QUIZZICAL"
