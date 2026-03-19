def main() -> int:
    from src.cli import parse_args
    from src.runtime import run_game

    return run_game(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
