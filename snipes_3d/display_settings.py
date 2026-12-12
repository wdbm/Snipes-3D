"""
Validate display dimensions and locate the focused monitor for window placement.
"""

import os
import re
import subprocess


DEFAULT_WINDOW_SIZE = (960, 720)
DEFAULT_RESOLUTION = (320, 188)
MINIMUM_WINDOW_SIZE = (480, 360)
MAXIMUM_WINDOW_SIZE = (3840, 2160)
MINIMUM_RESOLUTION = (64, 48)
MAXIMUM_RESOLUTION = (1920, 1080)


def parse_dimensions(value: str, option: str) -> tuple[int, int]:
    """
    Parse a WIDTHxHEIGHT option or report the required format.
    """
    match = re.fullmatch(r"([0-9]+)[xX]([0-9]+)", value.strip())
    if match is None:
        raise ValueError(f"{option} requires WIDTHxHEIGHT, for example 1280x960.")
    return int(match[1]), int(match[2])


def _validate_dimensions(size: tuple[int, int], minimum: tuple[int, int],
                         maximum: tuple[int, int], option: str) -> None:
    if len(size) != 2 or any(type(value) is not int for value in size):
        raise ValueError(f"{option} requires two integer dimensions.")
    if any(not low <= value <= high for value, low, high in zip(size, minimum, maximum)):
        raise ValueError(f"{option} must be between {minimum[0]}x{minimum[1]} and "
                         f"{maximum[0]}x{maximum[1]} pixels.")


def validate_window_size(size: tuple[int, int]) -> None:
    """
    Reject unreadably small or excessive initial window dimensions.
    """
    _validate_dimensions(size, MINIMUM_WINDOW_SIZE, MAXIMUM_WINDOW_SIZE, "--window-size")


def validate_resolution(size: tuple[int, int]) -> None:
    """
    Bound scene allocation and preserve the shared framebuffer dimensions.
    """
    _validate_dimensions(size, MINIMUM_RESOLUTION, MAXIMUM_RESOLUTION, "--resolution")
    if size[0] % 2 or size[1] % 4:
        raise ValueError("--resolution requires a width divisible by 2 and a height divisible by 4.")


def _query(*arguments: str) -> str:
    """
    Query desktop metadata with bounded waits and locale-independent output.
    """
    return subprocess.run(arguments, check=True, capture_output=True, text=True,
                          timeout=0.5, env={**os.environ, "LC_ALL": "C"}).stdout


def focused_screen_position(size: tuple[int, int]) -> tuple[int, int] | None:
    """
    Centre on the monitor containing most of the focused window, if discoverable.

    Missing tools, unavailable X11 metadata and failed queries retain ordinary
    window-manager placement. No desktop settings or existing windows are changed.
    """
    if not os.environ.get("DISPLAY"):
        return None
    try:
        active = re.search(r"window id # (0x[0-9a-fA-F]+)", _query("xprop", "-root", "_NET_ACTIVE_WINDOW"))
        if active is None or int(active[1], 16) == 0:
            return None
        details = _query("xwininfo", "-id", active[1])
        fields = []
        for label in ("Absolute upper-left X", "Absolute upper-left Y", "Width", "Height"):
            value = re.search(rf"^\s*{label}:\s*(-?\d+)\s*$", details, re.MULTILINE)
            if value is None:
                return None
            fields.append(int(value[1]))
        window_x, window_y, window_width, window_height = fields
        if min(window_width, window_height) <= 0:
            return None
        monitors = _query("xrandr", "--listactivemonitors")
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return None

    best_overlap = 0
    position = None
    for match in re.finditer(r"(\d+)/\d+x(\d+)/\d+([+-]\d+)([+-]\d+)", monitors):
        width, height, x, y = map(int, match.groups())
        overlap_width = max(0, min(x + width, window_x + window_width) - max(x, window_x))
        overlap_height = max(0, min(y + height, window_y + window_height) - max(y, window_y))
        overlap = overlap_width * overlap_height
        if overlap > best_overlap:
            best_overlap = overlap
            position = (x + max(0, (width - size[0]) // 2),
                        y + max(0, (height - size[1]) // 2))
    return position
