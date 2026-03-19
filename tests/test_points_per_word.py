from dataclasses import dataclass

from src.game.word_finder import optimize_word_order


@dataclass
class MockMove:
    word: str
    block_moves: list
    score: int


def test_optimize_word_order_prefers_high_score_before_lower_score_family():
    moves = [
        MockMove("PLAY", [], 800),
        MockMove("PLAYER", [], 1600),
        MockMove("RUN", [], 400),
        MockMove("QUIZZICAL", [], 3600),
    ]

    optimized = optimize_word_order(moves)

    assert optimized[0].word == "QUIZZICAL"
