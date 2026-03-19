from src.game.word_finder import WordBitesMove, optimize_word_order


def test_optimize_word_order_sorts_related_words_by_length_when_scores_are_similar():
    moves = [
        WordBitesMove("PLAYERS", []),
        WordBitesMove("PLAY", []),
        WordBitesMove("PLAYER", []),
    ]

    optimized = optimize_word_order(moves)

    ordered_words = [move.word for move in optimized]
    assert ordered_words[0] == "PLAYER"
    assert ordered_words[1] == "PLAYERS"
    assert ordered_words[2] == "PLAY"
