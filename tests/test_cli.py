from src.cli import parse_args


def test_parse_args_defaults():
    args = parse_args([])
    assert args.realistic is False
    assert args.target is None
    assert args.debug is False


def test_parse_args_flags():
    args = parse_args(["--realistic", "--target", "12345", "--debug"])
    assert args.realistic is True
    assert args.target == 12345
    assert args.debug is True
