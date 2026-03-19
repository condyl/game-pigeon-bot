from src.game.word_finder import WordBitesMove, group_related_words


def test_group_related_words_keeps_families_together():
    moves = [
        WordBitesMove("THINK", []),
        WordBitesMove("THINKS", []),
        WordBitesMove("PLAYER", []),
        WordBitesMove("PLAY", []),
        WordBitesMove("PLAYERS", []),
        WordBitesMove("RUN", []),
    ]

    groups = group_related_words(moves)
    grouped_words = [tuple(move.word for move in group) for group in groups]

    assert ("PLAY", "PLAYER", "PLAYERS") in grouped_words
    assert ("THINK", "THINKS") in grouped_words
    assert ("RUN",) in grouped_words
