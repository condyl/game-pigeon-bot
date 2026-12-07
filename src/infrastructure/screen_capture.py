import Quartz
import PIL.Image

from src.domain.models import CapturedFrame, GameMode, WindowBounds


class QuartzScreenCapture:
    def __init__(self):
        if not Quartz.CGPreflightScreenCaptureAccess():
            raise RuntimeError("Allow Screen Recording for the app that runs the bot")

    def capture_frame(self, window: WindowBounds, mode: GameMode | None = None) -> CapturedFrame:
        if window.window_id is None:
            raise RuntimeError("Window ID is required for window-only capture")
        padding = 0 if mode and mode.is_anagram else 20
        if mode and mode.is_anagram:
            aspect_ratio = 9 / 19.5
            target_height = window.height
            target_width = int(target_height * aspect_ratio)
            x_offset = (window.width - target_width) // 2
            x = window.x + x_offset
            y = window.y
            width = target_width
            height = target_height
        else:
            x = window.x + padding
            y = window.y + padding
            width = window.width - (2 * padding)
            height = window.height - (2 * padding)

        region = Quartz.CGRectMake(x, y, width, height)
        image = Quartz.CGWindowListCreateImage(
            region,
            Quartz.kCGWindowListOptionIncludingWindow,
            window.window_id,
            Quartz.kCGWindowImageBoundsIgnoreFraming,
        )
        if not image:
            raise RuntimeError("Could not capture the iPhone Mirroring window")
        image_width = Quartz.CGImageGetWidth(image)
        image_height = Quartz.CGImageGetHeight(image)
        bytesperrow = Quartz.CGImageGetBytesPerRow(image)
        pixeldata = Quartz.CGDataProviderCopyData(Quartz.CGImageGetDataProvider(image))
        screenshot = PIL.Image.frombuffer(
            "RGBA",
            (image_width, image_height),
            bytes(pixeldata),
            "raw",
            "BGRA",
            bytesperrow,
            1,
        )
        if screenshot.getchannel("A").getbbox() is None:
            raise RuntimeError("iPhone Mirroring capture is empty")
        return CapturedFrame(
            image=screenshot,
            window=window,
            capture_origin=(x, y),
            capture_size=(width, height),
        )
