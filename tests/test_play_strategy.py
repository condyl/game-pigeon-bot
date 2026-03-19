from src.domain.models import SessionConfig
from src.domain.play_strategy import build_related_words, choose_target_score, reorder_for_human_like_play, select_word_hunt_words


def test_choose_target_score_respects_explicit_target():
    config = SessionConfig(target_score=1000)
    assert choose_target_score(2000, config, 100, 200) == 1000


def test_build_related_words_finds_prefix_family():
    related = build_related_words(["PLAY", "PLAYER", "RUN"])
    assert "PLAYER" in related["PLAY"]
    assert "RUN" not in related["PLAY"]


def test_reorder_for_human_like_play_preserves_items():
    items = ["A", "BBBB", "CCC", "DDDDD"]
    ordered = reorder_for_human_like_play(items, len)
    assert sorted(ordered) == sorted(items)


def test_select_word_hunt_words_keeps_all_words_when_not_limited():
    plan = select_word_hunt_words(
        {
            "CAT": [(0, 0)],
            "CATS": [(0, 0)],
            "SCAT": [(0, 0)],
        },
        SessionConfig(),
    )
    assert set(plan.words) == {"CAT", "CATS", "SCAT"}
