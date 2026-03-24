import numpy as np

from src.game import get_game_board


class FakeReader:
    def __init__(self, responses):
        self._responses = iter(responses)

    def readtext(self, *args, **kwargs):
        return next(self._responses)


def test_process_cell_uses_consensus_across_preprocessing_methods(monkeypatch):
    monkeypatch.setattr(get_game_board, "_is_likely_i", lambda gray: False)
    monkeypatch.setattr(
        get_game_board,
        "READER",
        FakeReader(
            [
                [([(0, 0), (1, 0), (1, 1), (0, 1)], "F", 0.87)],
                [([(0, 0), (1, 0), (1, 1), (0, 1)], "E", 0.998)],
                [([(0, 0), (1, 0), (1, 1), (0, 1)], "E", 0.992)],
            ]
        ),
    )

    cell = np.full((24, 24, 3), 255, dtype=np.uint8)

    assert get_game_board.process_cell(cell, 0, 0) == "E"
