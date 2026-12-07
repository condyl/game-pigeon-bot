import Quartz
from AppKit import NSRunningApplication

from src.domain.models import WindowBounds


MIRRORING_BUNDLE_ID = "com.apple.ScreenContinuity"


class QuartzWindowService:
    def __init__(self):
        self._window: WindowBounds | None = None

    def refresh(self, force_refresh: bool = False) -> WindowBounds | None:
        if not force_refresh and self._window is not None:
            return self._window

        apps = NSRunningApplication.runningApplicationsWithBundleIdentifier_(MIRRORING_BUNDLE_ID)
        pids = {app.processIdentifier() for app in apps}
        windows = Quartz.CGWindowListCopyWindowInfo(
            Quartz.kCGWindowListOptionOnScreenOnly, Quartz.kCGNullWindowID
        ) or ()
        targets = []
        for window in windows:
            if window.get("kCGWindowOwnerPID") not in pids or window.get("kCGWindowLayer") != 0:
                continue
            bounds = window["kCGWindowBounds"]
            if bounds["Width"] <= 40 or bounds["Height"] <= 40:
                continue
            targets.append(WindowBounds(
                x=int(bounds["X"]),
                y=int(bounds["Y"]),
                width=int(bounds["Width"]),
                height=int(bounds["Height"]),
                pid=int(window["kCGWindowOwnerPID"]),
                window_id=int(window["kCGWindowNumber"]),
            ))

        if self._window is None:
            if len(targets) > 1:
                raise RuntimeError("Open only one iPhone Mirroring window")
            if not targets:
                return None
            self._window = targets[0]
        elif self._window not in targets:
            raise RuntimeError("iPhone Mirroring closed, moved, or resized; stopped sending input")

        return self._window
