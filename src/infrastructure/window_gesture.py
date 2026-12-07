import ctypes as c
import struct
import time

import AppKit
import objc
import Quartz


MOVE = Quartz.kCGEventMouseMoved
DOWN = Quartz.kCGEventLeftMouseDown
DRAG = Quartz.kCGEventLeftMouseDragged
UP = Quartz.kCGEventLeftMouseUp


def send_swipe(post, points, sleep=time.sleep):
    first, *rest = points
    post(MOVE, first)
    post(DOWN, first)
    last = first
    try:
        sleep(0.02)
        for point in rest:
            post(DRAG, point)
            last = point
            sleep(0.02)
    finally:
        post(UP, last)


class _Point(c.Structure):
    _fields_ = [("x", c.c_double), ("y", c.c_double)]


def _bind(lib, name, result, *args):
    fn = getattr(lib, name)
    fn.restype = result
    fn.argtypes = args
    return fn


def _window(pid, number):
    windows = Quartz.CGWindowListCopyWindowInfo(
        Quartz.kCGWindowListOptionOnScreenOnly, Quartz.kCGNullWindowID
    ) or ()
    for window in windows:
        if window["kCGWindowNumber"] == number and window["kCGWindowOwnerPID"] == pid:
            bounds = window["kCGWindowBounds"]
            return tuple(bounds[key] for key in ("X", "Y", "Width", "Height"))
    raise RuntimeError("Target window is no longer on screen")


# WindowServer routing adapted from actuallyepic/background-computer-use.
# See LICENSE.background-computer-use.
class WindowGesture:
    def __init__(self, pid, number):
        if not Quartz.CGPreflightPostEventAccess():
            raise RuntimeError("Input posting permission is required")
        self.pid, self.number = pid, number
        self.bounds = _window(pid, number)

        sky = c.CDLL("/System/Library/PrivateFrameworks/SkyLight.framework/SkyLight")
        cg = c.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
        carbon = c.CDLL("/System/Library/Frameworks/Carbon.framework/Carbon")
        window_owner = _bind(sky, "CGSGetWindowOwner", c.c_int, c.c_int, c.c_uint32, c.POINTER(c.c_int))
        connection_psn = _bind(sky, "CGSGetConnectionPSN", c.c_int, c.c_int, c.c_void_p)
        main_connection = _bind(sky, "CGSMainConnectionID", c.c_int)
        get_psn = _bind(carbon, "GetProcessForPID", c.c_int, c.c_int, c.c_void_p)
        self._focus = _bind(sky, "SLPSPostEventRecordTo", c.c_int, c.c_void_p, c.c_void_p)
        self._post = _bind(sky, "SLEventPostToPid", None, c.c_int, c.c_void_p)
        self._set_field = _bind(sky, "SLEventSetIntegerValueField", None, c.c_void_p, c.c_uint32, c.c_int64)
        self._set_location = _bind(cg, "CGEventSetWindowLocation", None, c.c_void_p, _Point)

        self.psn = (c.c_uint32 * 2)()
        owner_psn = (c.c_uint32 * 2)()
        owner = c.c_int()
        if (window_owner(main_connection(), number, c.byref(owner))
                or connection_psn(owner, owner_psn)
                or get_psn(pid, self.psn)
                or list(owner_psn) != list(self.psn)):
            raise RuntimeError("Could not verify target WindowServer owner")
        self.owner = owner.value
        self.packed_psn = (self.psn[0] << 32) | self.psn[1]
        self.event_number = 0

    def _prepare(self, points):
        if _window(self.pid, self.number) != self.bounds:
            raise RuntimeError("Target window moved or changed size")
        _, _, width, height = self.bounds
        if not all(0 <= x < width and 0 <= y < height for x, y in points):
            raise ValueError("Gesture points must be inside the target window")
        record = bytearray(0xF8)
        record[0x04], record[0x08], record[0x8A] = 0xF8, 0x0D, 0x01
        struct.pack_into("<I", record, 0x3C, self.number)
        if status := self._focus(self.psn, (c.c_ubyte * len(record)).from_buffer(record)):
            raise RuntimeError(f"Target-only input preparation failed: {status}")
        time.sleep(0.05)

    def _send(self, kind, point, *, primer=False):
        x, y = point
        if kind == DOWN:
            self.event_number += 1
        pressed = kind in (DOWN, DRAG)
        event = AppKit.NSEvent.mouseEventWithType_location_modifierFlags_timestamp_windowNumber_context_eventNumber_clickCount_pressure_(
            kind, point, 0, time.monotonic(), self.number, None,
            self.event_number, int(kind != MOVE), float(pressed),
        ).CGEvent()
        if event is None:
            raise RuntimeError("Could not create a window-targeted mouse event")
        ptr = objc.pyobjc_id(event)
        left, top, _, _ = self.bounds
        Quartz.CGEventSetLocation(event, point if primer else (left + x, top + y))
        Quartz.CGEventSetFlags(event, 0)
        Quartz.CGEventSetTimestamp(event, time.monotonic_ns())
        self._set_location(ptr, _Point(x, y))
        for field, value in (
            (Quartz.kCGEventTargetProcessSerialNumber, self.packed_psn),
            (Quartz.kCGMouseEventButtonNumber, Quartz.kCGMouseButtonLeft),
            (Quartz.kCGMouseEventSubtype, 3),
            (Quartz.kCGMouseEventClickState, int(kind != MOVE)),
            (Quartz.kCGMouseEventNumber, self.event_number),
            (108, int(pressed)),
        ):
            Quartz.CGEventSetIntegerValueField(event, field, value)
        Quartz.CGEventSetDoubleValueField(event, Quartz.kCGMouseEventPressure, float(pressed))
        for field, value in ((40, self.pid), (51, self.number), (52, self.owner),
                             (85, self.owner), (91, self.number), (92, self.number)):
            self._set_field(ptr, field, value)
            Quartz.CGEventSetIntegerValueField(event, field, value)
        self._post(self.pid, ptr)

    def click(self, point):
        self._prepare([point])
        self._send(MOVE, point)
        time.sleep(0.03)
        for pos, primer in (((-1, -1), True), (point, False)):
            self._send(DOWN, pos, primer=primer)
            try:
                time.sleep(0.03)
            finally:
                self._send(UP, pos, primer=primer)
            time.sleep(0.03)

    def move(self, point):
        self._prepare([point])
        self._send(MOVE, point)

    def mouse_down(self, point):
        self._send(DOWN, point)

    def mouse_up(self, point):
        self._send(UP, point)

    def swipe(self, points):
        if len(points) < 2:
            raise ValueError("A swipe needs at least two points")
        self._prepare(points)
        send_swipe(self._send, points)
