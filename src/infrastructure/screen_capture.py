import Quartz
import PIL.Image

from src.domain.models import CapturedFrame, GameMode, WindowBounds


class QuartzScreenCapture:
    def capture_frame(self, window: WindowBounds, mode: GameMode | None = None) -> CapturedFrame:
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
            Quartz.kCGWindowListOptionOnScreenOnly,
            Quartz.kCGNullWindowID,
            Quartz.kCGWindowImageDefault,
        )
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
        return CapturedFrame(
            image=screenshot,
            window=window,
            capture_origin=(x, y),
            capture_size=(width, height),
        )
