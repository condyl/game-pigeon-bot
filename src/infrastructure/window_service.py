from src.domain.models import WindowBounds
from src.utils.window import find_iphone_window


class QuartzWindowService:
    def refresh(self, force_refresh: bool = False) -> WindowBounds | None:
        window = find_iphone_window(force_refresh=force_refresh)
        if window is None:
            return None
        return WindowBounds(
            x=int(window["x"]),
            y=int(window["y"]),
            width=int(window["width"]),
            height=int(window["height"]),
        )
