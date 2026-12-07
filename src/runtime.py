from src.application.session_runner import GameSessionRunner
from src.domain.models import SessionConfig
from src.game.get_game_board import READER
from src.infrastructure.board_recognizer import GamePigeonBoardRecognizer
from src.infrastructure.console_logger import ConsoleLogger
from src.infrastructure.input_controller import QuartzInputController
from src.infrastructure.layout_mapper import LayoutMapper
from src.infrastructure.screen_capture import QuartzScreenCapture
from src.infrastructure.system_clock import SystemClock
from src.infrastructure.window_service import QuartzWindowService


def run_game(args) -> int:
    logger = ConsoleLogger()
    logger.info(f"OCR device: {READER.device}")
    logger.info("Input: background (iPhone Mirroring)")
    try:
        screen_capture = QuartzScreenCapture()
    except RuntimeError as exc:
        logger.error(str(exc))
        return 1
    clock = SystemClock()
    window_service = QuartzWindowService()
    mapper = LayoutMapper()
    input_controller = QuartzInputController(window_service, mapper, clock, logger)
    runner = GameSessionRunner(
        config=SessionConfig(
            realistic_mode=args.realistic,
            target_score=args.target,
            save_debug_screenshots=args.debug,
        ),
        window_service=window_service,
        screen_capture=screen_capture,
        board_recognizer=GamePigeonBoardRecognizer(),
        input_controller=input_controller,
        clock=clock,
        logger=logger,
    )
    return runner.run().exit_code
