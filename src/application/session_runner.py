from dataclasses import dataclass

from src.application.interfaces import BoardRecognizer, Clock, InputController, Logger, ScreenCapture, WindowService
from src.domain.models import GameMode, SessionConfig, SessionResult, SessionSummary
from src.domain.play_strategy import select_anagram_words, select_word_bites_moves, select_word_hunt_words
from src.game.word_finder import find_anagrams, find_word_bites_words, find_words


@dataclass
class GameSessionRunner:
    config: SessionConfig
    window_service: WindowService
    screen_capture: ScreenCapture
    board_recognizer: BoardRecognizer
    input_controller: InputController
    clock: Clock
    logger: Logger
    _deadline: float | None = None

    def run(self) -> SessionResult:
        summary = SessionSummary(mode=None)
        start_time = self.clock.now()
        gameplay_start = start_time
        try:
            self.logger.info("Using CPU. Note: This module is much faster with a GPU.")
            self.logger.info(
                "Debug screenshots enabled" if self.config.save_debug_screenshots else "Debug screenshots disabled"
            )
            self.logger.info(
                "Running in REALISTIC mode - will aim for human-like scores"
                if self.config.realistic_mode
                else "Running in PERFECT mode - will find all possible words"
            )
            self.logger.info("Starting game...")

            window = self.window_service.refresh(force_refresh=True)
            if window is None:
                return self._failure(summary, start_time, "Could not find iPhone window")

            self.logger.info("Waiting for game to load...")
            self.clock.sleep(1)
            self.logger.info("Clicking start button...")
            if not self.input_controller.press_start(window):
                return self._failure(summary, start_time, "Failed to click start button")

            self.logger.info("Waiting for game transition...")
            self.clock.sleep(0.5)
            gameplay_start = self.clock.now()
            self._deadline = gameplay_start + self.config.game_duration

            window = self.window_service.refresh(force_refresh=True)
            if window is None:
                return self._failure(summary, gameplay_start, "Could not refresh iPhone window")

            initial_frame = self.screen_capture.capture_frame(window)
            mode = self.board_recognizer.identify_mode(initial_frame, self.config.save_debug_screenshots)
            if mode is None:
                return self._failure(summary, gameplay_start, "Failed to identify game version")
            summary.mode = mode
            self.logger.info(f"Detected game version: {mode.value}")

            window = self.window_service.refresh(force_refresh=True)
            if window is None:
                return self._failure(summary, gameplay_start, "Could not refresh iPhone window before board capture")

            self.input_controller.move_pointer_away(window)
            self.clock.sleep(0.1)
            board_frame = self.screen_capture.capture_frame(window, mode)
            board = self.board_recognizer.recognize_board(mode, board_frame, self.config.save_debug_screenshots)
            if board is None:
                return self._failure(summary, gameplay_start, "Failed to capture game board")

            self._log_board(board)

            if mode == GameMode.WORD_BITES:
                self._run_word_bites(board, summary)
            elif mode.is_anagram:
                self._run_anagrams(board, mode, summary)
            else:
                self._run_word_hunt(board, mode, summary)

            summary.time_played = self.clock.now() - gameplay_start
            if summary.details.get("timed_out"):
                self.logger.info("Game ended before all planned words were played.")
            else:
                self.logger.info("Finished all planned words before the timer expired.")
            return SessionResult(exit_code=0, summary=summary)
        except Exception as exc:
            return self._failure(summary, gameplay_start, str(exc))

    def _run_word_hunt(self, board: list[list[str]], mode: GameMode, summary: SessionSummary) -> None:
        self.logger.info(f"Starting word hunt for {mode.value}...")
        all_words = {}
        for word, path in find_words(board, mode.value):
            all_words.setdefault(word, path)
        plan = select_word_hunt_words(all_words, self.config)
        self._log_selection_stats(plan.stats, "Word length distribution:")
        for example in plan.stats.examples:
            self.logger.info(example)

        words_drawn = 0
        for word in plan.play_order:
            if self._expired(summary):
                break
            self.input_controller.draw_word(plan.words[word], mode)
            words_drawn += 1
            if words_drawn % 20 == 0:
                self.logger.info(f"Found {words_drawn} words so far...")

        summary.words_found = words_drawn
        summary.total_score = plan.stats.selected_score if words_drawn == len(plan.play_order) else None
        summary.details["words_drawn"] = words_drawn

    def _run_anagrams(self, board: list[list[str]], mode: GameMode, summary: SessionSummary) -> None:
        self.logger.info("Finding anagrams...")
        found_words = find_anagrams(board, min_length=3)
        plan = select_anagram_words(found_words, self.config)
        self._log_selection_stats(plan.stats, "Anagram word length distribution:")

        processed = 0
        for word in plan.words:
            if self._expired(summary):
                break
            if processed % 10 == 0:
                self.logger.info(f"Processed {processed}/{len(plan.words)} words...")
            self.input_controller.click_anagram_word(word, board, mode)
            self.clock.sleep(0.01)
            processed += 1

        summary.words_found = processed
        summary.total_score = plan.stats.selected_score if processed == len(plan.words) else None
        summary.details["processed_words"] = processed

    def _run_word_bites(self, board, summary: SessionSummary) -> None:
        self.logger.info("Finding all Word Bites words first...")
        all_moves = list(find_word_bites_words(board))
        plan = select_word_bites_moves(all_moves, self.config)
        self._log_selection_stats(plan.stats, "Word length distribution:")
        self.logger.info("Executing all moves...")
        executed = self.input_controller.execute_word_bites_moves(plan.moves, board, deadline=self._deadline)
        summary.words_found = executed
        summary.total_score = plan.stats.selected_score if executed == len(plan.moves) else None

    def _log_board(self, board) -> None:
        if isinstance(board, list):
            for row in board:
                self.logger.info(" ".join(row))
        else:
            self.logger.info(str(board))

    def _log_selection_stats(self, stats, distribution_label: str) -> None:
        self.logger.info(f"Total possible score: {stats.total_possible_score}")
        if stats.target_score is not None:
            self.logger.info(f"Target score: {stats.target_score}")
            self.logger.info(f"Selected score: {stats.selected_score}")
        self.logger.info(distribution_label)
        for length, count in sorted(stats.length_distribution.items()):
            self.logger.info(f"{length} letters: {count} words")
        self.logger.info(f"Total words: {sum(stats.length_distribution.values())}")

    def _expired(self, summary: SessionSummary) -> bool:
        if self._deadline is None:
            return False
        expired = self.clock.now() >= self._deadline
        if expired:
            summary.details["timed_out"] = True
        return expired

    def _failure(self, summary: SessionSummary, start_time: float, message: str) -> SessionResult:
        self.logger.error(message)
        summary.time_played = self.clock.now() - start_time
        return SessionResult(exit_code=1, summary=summary, error=message)
