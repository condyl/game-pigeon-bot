import Quartz
import time
from src.utils.window import find_iphone_window

def focus_and_click_start():
    """Focus on the iPhone window and click the start button."""
    window = find_iphone_window()
    if not window:
        print("Could not find iPhone window")
        return False
        
    def click_point(target_x, target_y, pause=0.08):
        move = Quartz.CGEventCreateMouseEvent(
            None,
            Quartz.kCGEventMouseMoved,
            (target_x, target_y),
            0
        )
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, move)
        time.sleep(0.15)

        down = Quartz.CGEventCreateMouseEvent(
            None,
            Quartz.kCGEventLeftMouseDown,
            (target_x, target_y),
            0
        )
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, down)
        time.sleep(pause)

        up = Quartz.CGEventCreateMouseEvent(
            None,
            Quartz.kCGEventLeftMouseUp,
            (target_x, target_y),
            0
        )
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, up)

    target_x = window['x'] + (window['width'] / 2)

    # Newer iPhones shift the start button slightly lower in the mirrored layout.
    # Sweep a few candidate rows instead of assuming a single fixed percentage.
    for y_ratio in [0.66, 0.70, 0.74]:
        click_point(target_x, window['y'] + (window['height'] * y_ratio))
        time.sleep(0.12)

    for y_ratio in [0.62, 0.66, 0.70]:
        click_point(target_x, window['y'] + (window['height'] * y_ratio))
        time.sleep(0.12)
        
    return True

if __name__ == "__main__":
    # Test the function
    print("Testing start button position...")
    focus_and_click_start() 
