import os

from src.config.config import DEBUG_DIR


def ensure_debug_dir(*parts: str) -> str:
    path = os.path.join(DEBUG_DIR, *parts) if parts else DEBUG_DIR
    os.makedirs(path, exist_ok=True)
    return path
