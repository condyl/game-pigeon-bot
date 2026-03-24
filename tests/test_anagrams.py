from src.domain.models import GameMode, WindowBounds
from src.game import word_finder
from src.infrastructure.layout_mapper import LayoutMapper


def test_find_anagrams_only_filters_words_longer_than_board(monkeypatch):
    monkeypatch.setattr(
        word_finder,
        "load_word_lists",
        lambda: frozenset({"LOUD", "CLOCK", "CLOUD", "CLOUDED"}),
    )

    found_words = word_finder.find_anagrams([list("KCCLOUD")])

    assert set(found_words) == {"LOUD", "CLOCK", "CLOUD"}


def test_find_anagrams_includes_loud_for_kcccloud():
    found_words = word_finder.find_anagrams([list("KCCLOUD")])

    assert "LOUD" in found_words


def test_layout_mapper_aligns_anagram_taps_with_centered_capture():
    window = WindowBounds(x=100, y=50, width=500, height=900)
    mapper = LayoutMapper()

    x, y = mapper.get_anagram_position(0, GameMode.ANAGRAM6, window)

    capture_width = int(window.height * (9 / 19.5))
    capture_x = window.x + ((window.width - capture_width) // 2)
    start_x = int(capture_width * 0.03)
    end_x = int(capture_width * 0.97)
    letter_width = (end_x - start_x) / 6

    assert x == int(capture_x + start_x + (letter_width / 2))
    assert y == int(window.y + (window.height * 0.80) + ((window.height * 0.05) / 2))
