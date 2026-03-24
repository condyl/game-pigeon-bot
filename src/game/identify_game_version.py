import Quartz
import cv2
import numpy as np
import os
import PIL.Image
import traceback
from src.utils.debug import ensure_debug_dir
from src.utils.window import find_iphone_window


def _count_significant_components(binary_mask, min_area=500):
    """Count connected components large enough to be real board cells."""
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_mask)
    if num_labels <= 1:
        return 0

    areas = stats[1:, cv2.CC_STAT_AREA]
    return sum(area >= min_area for area in areas)


def identify_game_version(save_debug=False):
    """
    Identify which version of the game is being played.
    
    Args:
        save_debug: If True, save debug images to the debug directory.
        
    Returns:
        str: The game version ("4x4", "X", "O", "ANAGRAM6", "ANAGRAM7", or "WORD_BITES")
    """
    try:
        if save_debug:
            ensure_debug_dir()
        
        print("Looking for iPhone window...")
        window_bounds = find_iphone_window()
        if not window_bounds:
            print("No iPhone window found")
            return None

        print(f"iPhone window found at: x={window_bounds['x']}, y={window_bounds['y']}, width={window_bounds['width']}, height={window_bounds['height']}")

        padding = 20
        x = int(window_bounds['x']) + padding
        y = int(window_bounds['y']) + padding
        width = int(window_bounds['width']) - (2 * padding)
        height = int(window_bounds['height']) - (2 * padding)

        screen = Quartz.CGDisplayBounds(Quartz.CGMainDisplayID())
        screen_height = int(screen.size.height)

        print(f"Capturing screenshot at: x={x}, y={y}, width={width}, height={height}")

        region = Quartz.CGRectMake(x, y, width, height)
        image = Quartz.CGWindowListCreateImage(
            region,
            Quartz.kCGWindowListOptionOnScreenOnly,
            Quartz.kCGNullWindowID,
            Quartz.kCGWindowImageDefault
        )
        
        if image is None:
            print("Failed to capture screenshot")
            return None

        width = Quartz.CGImageGetWidth(image)
        height = Quartz.CGImageGetHeight(image)
        bytesperrow = Quartz.CGImageGetBytesPerRow(image)
        pixeldata = Quartz.CGDataProviderCopyData(Quartz.CGImageGetDataProvider(image))
        
        screenshot = PIL.Image.frombuffer(
            'RGBA',
            (width, height),
            bytes(pixeldata),
            'raw',
            'BGRA',
            bytesperrow,
            1
        )

        if save_debug:
            debug_path = os.path.join(ensure_debug_dir(), 'game_screenshot.png')
            screenshot.save(debug_path)
            print(f"Saved debug screenshot to {debug_path}")

        opencv_image = cv2.cvtColor(np.array(screenshot), cv2.COLOR_RGB2BGR)
        hsv = cv2.cvtColor(opencv_image, cv2.COLOR_BGR2HSV)

        lower_green = np.array([40, 40, 40])
        upper_green = np.array([80, 255, 255])
        lower_purple = np.array([120, 20, 40])
        upper_purple = np.array([150, 100, 255])
        lower_blue = np.array([100, 50, 50])
        upper_blue = np.array([120, 255, 255])
        
        green_mask = cv2.inRange(hsv, lower_green, upper_green)
        purple_mask = cv2.inRange(hsv, lower_purple, upper_purple)
        blue_mask = cv2.inRange(hsv, lower_blue, upper_blue)

        if save_debug:
            debug_dir = ensure_debug_dir()
            cv2.imwrite(os.path.join(debug_dir, 'green_mask.png'), green_mask)
            cv2.imwrite(os.path.join(debug_dir, 'purple_mask.png'), purple_mask)
            cv2.imwrite(os.path.join(debug_dir, 'blue_mask.png'), blue_mask)

        green_pixels = np.sum(green_mask > 0)
        purple_pixels = np.sum(purple_mask > 0)
        blue_pixels = np.sum(blue_mask > 0)

        print(f"Color detection: Green pixels: {green_pixels}, Purple pixels: {purple_pixels}, Blue pixels: {blue_pixels}")

        if blue_pixels > max(green_pixels, purple_pixels) and blue_pixels > (width * height * 0.3):
            print("Detected Word Bites based on blue color dominance")
            return 'WORD_BITES'

        is_anagram = purple_pixels > green_pixels
        active_mask = purple_mask if is_anagram else green_mask

        height = active_mask.shape[0]
        if is_anagram:
            print("Processing as potential Anagram game")
            crop_start = int(height * 0.75)
            crop_end = int(height * 0.85)
            cropped_mask = active_mask[crop_start:crop_end, :]

            _, cropped_mask = cv2.threshold(cropped_mask, 100, 255, cv2.THRESH_BINARY)

            kernel = np.ones((3, 3), np.uint8)
            cropped_mask = cv2.morphologyEx(cropped_mask, cv2.MORPH_CLOSE, kernel)
            cropped_mask = cv2.morphologyEx(cropped_mask, cv2.MORPH_OPEN, kernel)
        else:
            print("Processing as potential Word Hunt game")
            crop_start = int(height * 0.4)
            cropped_mask = active_mask[crop_start:, :]

        if save_debug:
            cv2.imwrite(os.path.join(ensure_debug_dir(), 'cropped_mask.png'), cropped_mask)

        inverted_mask = cv2.bitwise_not(cropped_mask)
        image_area = cropped_mask.shape[0] * cropped_mask.shape[1]
        min_component_area = max(500, int(image_area * 0.002))
        num_cells = _count_significant_components(inverted_mask, min_component_area)

        print(f"Detected {num_cells} cells in the game board")

        if is_anagram:
            if 5 <= num_cells <= 6:
                print("Identified as ANAGRAM6")
                return 'ANAGRAM6'
            elif 6 <= num_cells <= 7:
                print("Identified as ANAGRAM7")
                return 'ANAGRAM7'
            else:
                print(f"Unknown anagram type with {num_cells} cells")
                return f'unknown_anagram ({num_cells} cells)'
        else:
            if num_cells == 16:
                print("Identified as 4x4 Word Hunt")
                return '4x4'
            elif num_cells == 20:
                print("Identified as O-shaped Word Hunt")
                return 'O'
            elif num_cells == 21:
                print("Identified as X-shaped Word Hunt")
                return 'X'
            elif num_cells == 25:
                print("Identified as 5x5 Word Hunt")
                return '5x5'
            else:
                print(f"Unknown Word Hunt type with {num_cells} cells")
                return f'unknown_wordhunt ({num_cells} cells)'
    except Exception as e:
        print(f"Error in identify_game_version: {str(e)}")
        print(traceback.format_exc())
        return f"unknown (Error: {str(e)})"
