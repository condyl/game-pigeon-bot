import argparse


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Game Pigeon Word Game Solver")
    parser.add_argument(
        "--realistic",
        "-r",
        action="store_true",
        help="Enable realistic mode with human-like scores (15k-25k for Word Hunt, 20k-40k for Word Bites)",
    )
    parser.add_argument(
        "--target",
        "-t",
        type=int,
        help="Set target score for the game. If realistic mode is enabled, this overrides the default realistic ranges. If realistic mode is disabled, this limits the maximum score.",
    )
    parser.add_argument(
        "--debug",
        "-d",
        action="store_true",
        help="Save debug screenshots during gameplay",
    )
    return parser.parse_args(argv)
