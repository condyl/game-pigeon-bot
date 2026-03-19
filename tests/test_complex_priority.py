from src.game.word_finder import WordBitesMove, are_words_related, optimize_word_order


def test_optimize_word_order_preserves_all_moves():
    moves = [
        WordBitesMove("THINK", []),
        WordBitesMove("THINKS", []),
        WordBitesMove("THINKER", []),
        WordBitesMove("PLAY", []),
        WordBitesMove("PLAYER", []),
        WordBitesMove("RUN", []),
    ]

    optimized = optimize_word_order(moves)

    assert {move.word for move in optimized} == {move.word for move in moves}
    think_indices = [index for index, move in enumerate(optimized) if are_words_related(move.word, "THINK")]
    assert think_indices[0] == 0
    assert len(think_indices) == 3
