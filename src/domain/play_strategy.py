import random
from collections import defaultdict
from typing import Iterable

from src.domain.models import AnagramPlan, SelectionStats, SessionConfig, WordBitesPlan, WordHuntPlan
from src.game.word_finder import WordBitesMove, calculate_score, get_word_score, optimize_word_order, summarize_lengths

WORD_HUNT_MIN_SCORE = 17500
WORD_HUNT_MAX_SCORE = 25000
WORD_BITES_MIN_SCORE = 20000
WORD_BITES_MAX_SCORE = 40000


def choose_target_score(
    total_possible_score: int,
    config: SessionConfig,
    minimum: int | None = None,
    maximum: int | None = None,
):
    if config.target_score is not None:
        return min(config.target_score, int(total_possible_score * 0.8))
    if not config.realistic_mode or minimum is None or maximum is None:
        return None
    return min(random.randint(minimum, maximum), int(total_possible_score * 0.8))


def build_related_words(words: Iterable[str]) -> dict[str, list[str]]:
    words = list(words)
    related_words = {word: [] for word in words}
    for word in words:
        for other_word in words:
            if word == other_word:
                continue
            if word in other_word or other_word in word:
                related_words[word].append(other_word)
            elif len(word) >= 3 and len(other_word) >= 3:
                prefix_len = min(len(word), len(other_word))
                if word[:prefix_len] == other_word[:prefix_len]:
                    related_words[word].append(other_word)
    return related_words


def reorder_for_human_like_play(items, get_length):
    grouped = defaultdict(list)
    for item in items:
        grouped[get_length(item)].append(item)

    ordered = []
    for start, stop, ratio in ((3, 5, 0.4), (5, 7, 0.3), (7, 15, 0.5)):
        batch = []
        for length in range(start, stop):
            entries = grouped.get(length, [])
            if not entries:
                continue
            num_to_take = max(1, int(len(entries) * ratio))
            batch.extend(entries[:num_to_take])
            grouped[length] = entries[num_to_take:]
        random.shuffle(batch)
        ordered.extend(batch)

    remaining = []
    for length in sorted(grouped):
        remaining.extend(grouped[length])
    random.shuffle(remaining)
    ordered.extend(remaining)
    return ordered


def _selection_stats(total_possible_score: int, target_score: int | None, selected_score: int, lengths, examples=None):
    return SelectionStats(
        total_possible_score=total_possible_score,
        target_score=target_score,
        selected_score=selected_score,
        length_distribution=summarize_lengths(lengths),
        examples=examples or [],
    )


def select_word_hunt_words(all_words: dict[str, list[tuple[int, int]]], config: SessionConfig) -> WordHuntPlan:
    total_possible_score = calculate_score(all_words)
    target_score = choose_target_score(total_possible_score, config, WORD_HUNT_MIN_SCORE, WORD_HUNT_MAX_SCORE)
    if target_score is None:
        return WordHuntPlan(
            words=all_words,
            play_order=list(all_words),
            stats=_selection_stats(total_possible_score, None, total_possible_score, (len(word) for word in all_words)),
        )

    substring_freq = defaultdict(int)
    for word in all_words:
        lowered = word.lower()
        for length in range(3, len(word) + 1):
            for index in range(len(word) - length + 1):
                substring_freq[lowered[index : index + length]] += 1

    def get_word_value(word: str) -> int:
        lowered = word.lower()
        max_freq = 0
        for length in range(3, len(word) + 1):
            for index in range(len(word) - length + 1):
                max_freq = max(max_freq, substring_freq[lowered[index : index + length]])
        return max_freq

    word_groups = defaultdict(list)
    for word in all_words:
        lowered = word.lower()
        best_substring = ""
        best_value = 0
        for length in range(3, len(word) + 1):
            for index in range(len(word) - length + 1):
                substring = lowered[index : index + length]
                if substring_freq[substring] > best_value:
                    best_substring = substring
                    best_value = substring_freq[substring]
        word_groups[best_substring].append(word)

    sorted_groups = sorted(word_groups.items(), key=lambda item: (substring_freq[item[0]], len(item[1])), reverse=True)
    word_scores = {word: get_word_score(word) for word in all_words}
    selected_words: dict[str, list[tuple[int, int]]] = {}
    current_score = 0

    for _, group in sorted_groups:
        if current_score >= target_score:
            break
        sorted_words = sorted(group, key=len)
        num_to_take = max(1, int(len(sorted_words) * 0.7))
        if sorted_words:
            shortest = sorted_words[0]
            if shortest not in selected_words:
                selected_words[shortest] = all_words[shortest]
                current_score += word_scores[shortest]
        for word in sorted_words[1:num_to_take]:
            if current_score >= target_score:
                break
            if current_score + word_scores[word] > target_score:
                if current_score > target_score * 0.9:
                    break
                if len(word) > 6 and random.random() > 0.3:
                    continue
            selected_words[word] = all_words[word]
            current_score += word_scores[word]

    if current_score < target_score * 0.9:
        remaining_words = [word for word in all_words if word not in selected_words]
        remaining_words.sort(key=lambda word: (len(word), get_word_value(word)))
        for word in remaining_words:
            if current_score >= target_score:
                break
            if current_score + word_scores[word] > target_score:
                if current_score > target_score * 0.9:
                    break
                if random.random() > 0.3:
                    continue
            selected_words[word] = all_words[word]
            current_score += word_scores[word]

    if config.realistic_mode and config.target_score is None and current_score > WORD_HUNT_MAX_SCORE:
        for word in sorted(selected_words, key=lambda item: (-get_word_value(item), -len(item))):
            if current_score <= WORD_HUNT_MAX_SCORE:
                break
            current_score -= word_scores[word]
            del selected_words[word]

    examples = []
    for substring, group in sorted_groups:
        selected_family = [word for word in group if word in selected_words]
        if len(selected_family) >= 2:
            examples.append(f"Family with '{substring}': {', '.join(sorted(selected_family, key=len))}")
        if len(examples) >= 5:
            break

    play_order = reorder_for_human_like_play(list(selected_words), len)
    return WordHuntPlan(
        words=selected_words,
        play_order=play_order,
        stats=_selection_stats(total_possible_score, target_score, current_score, (len(word) for word in selected_words), examples),
    )


def select_word_bites_moves(all_moves: list[WordBitesMove], config: SessionConfig) -> WordBitesPlan:
    total_possible_score = sum(move.score for move in all_moves)
    target_score = choose_target_score(total_possible_score, config, WORD_BITES_MIN_SCORE, WORD_BITES_MAX_SCORE)
    if target_score is None:
        ordered = optimize_word_order(all_moves)
        return WordBitesPlan(
            moves=ordered,
            stats=_selection_stats(total_possible_score, None, total_possible_score, (len(move.word) for move in ordered)),
        )

    moves_by_length = defaultdict(list)
    for move in all_moves:
        moves_by_length[len(move.word)].append(move)
    for length in moves_by_length:
        random.shuffle(moves_by_length[length])

    word_to_move = {move.word: move for move in all_moves}
    related_words = build_related_words(word_to_move)
    selected_moves = []
    selected_words = set()
    current_score = 0

    for length_range in (range(3, 6), range(6, 8), sorted(length for length in moves_by_length if length >= 8)):
        for length in length_range:
            if length not in moves_by_length or current_score >= target_score:
                continue
            if length <= 5:
                percentage = {3: 0.6, 4: 0.65, 5: 0.7}[length]
                skip_chance = 0.3
            elif length <= 7:
                percentage = {6: 0.6, 7: 0.55}[length]
                skip_chance = 0.4
            else:
                percentage = 0.5 if length == 8 else (0.4 if length == 9 else 0.3)
                skip_chance = 0.3
            num_to_take = max(1, int(len(moves_by_length[length]) * percentage))
            for move in moves_by_length[length][:num_to_take]:
                if move.word in selected_words:
                    continue
                if current_score + move.score > target_score:
                    if current_score > target_score * 0.9:
                        break
                    if random.random() > skip_chance:
                        continue
                selected_moves.append(move)
                selected_words.add(move.word)
                current_score += move.score
                for related_word in related_words[move.word]:
                    if related_word in selected_words or len(related_word) <= len(move.word):
                        continue
                    if random.random() < 0.7:
                        related_move = word_to_move[related_word]
                        selected_moves.append(related_move)
                        selected_words.add(related_word)
                        current_score += related_move.score
                        if current_score >= target_score:
                            break
                if current_score >= target_score:
                    break
        if current_score >= target_score:
            break

    if config.realistic_mode and config.target_score is None and current_score > WORD_BITES_MAX_SCORE:
        relation_count = {
            move.word: sum(
                1
                for other_move in selected_moves
                if move.word != other_move.word and (move.word in other_move.word or other_move.word in move.word)
            )
            for move in selected_moves
        }
        for move in sorted(selected_moves, key=lambda item: (relation_count[item.word], -len(item.word), -item.score)):
            if current_score <= WORD_BITES_MAX_SCORE:
                break
            selected_moves.remove(move)
            selected_words.remove(move.word)
            current_score -= move.score

    ordered = reorder_for_human_like_play(optimize_word_order(selected_moves), lambda move: len(move.word))
    return WordBitesPlan(
        moves=ordered,
        stats=_selection_stats(total_possible_score, target_score, current_score, (len(move.word) for move in ordered)),
    )


def select_anagram_words(found_words: dict[str, str], config: SessionConfig) -> AnagramPlan:
    total_possible_score = calculate_score(found_words)
    if config.target_score is not None:
        target_score = min(config.target_score, int(total_possible_score * 0.8))
    elif config.realistic_mode:
        target_percentage = random.uniform(0.6, 0.8)
        target_score = int(total_possible_score * target_percentage)
    else:
        ordered = sorted(found_words.keys(), key=lambda word: (-len(word), word))
        return AnagramPlan(
            words=ordered,
            stats=_selection_stats(total_possible_score, None, total_possible_score, (len(word) for word in ordered)),
        )

    words_by_length = defaultdict(list)
    for word in found_words:
        words_by_length[len(word)].append(word)
    for length in words_by_length:
        random.shuffle(words_by_length[length])

    selected_words = []
    current_score = 0
    word_scores = {word: get_word_score(word) for word in found_words}
    related_words = build_related_words(found_words)

    for length in sorted(words_by_length):
        percentage = 0.7 if length <= 4 else (0.6 if length <= 6 else 0.5)
        num_to_take = max(1, int(len(words_by_length[length]) * percentage))
        for word in words_by_length[length][:num_to_take]:
            if current_score + word_scores[word] > target_score:
                if current_score > target_score * 0.9:
                    break
                if random.random() > 0.3:
                    continue
            selected_words.append(word)
            current_score += word_scores[word]
            for related_word in related_words[word]:
                if related_word in selected_words or len(related_word) <= len(word):
                    continue
                if random.random() < 0.7:
                    selected_words.append(related_word)
                    current_score += word_scores[related_word]
                    if current_score >= target_score:
                        break
            if current_score >= target_score:
                break

    ordered = reorder_for_human_like_play(selected_words, len)
    return AnagramPlan(
        words=ordered,
        stats=_selection_stats(total_possible_score, target_score, current_score, (len(word) for word in ordered)),
    )
