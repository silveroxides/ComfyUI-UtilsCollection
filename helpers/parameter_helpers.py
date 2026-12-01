import math


def h3_video_length_from_seconds(seconds: float) -> int:
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("Duration must be zero or a positive number of seconds.")
    frames = max(5, round(seconds * 24))
    return frames + (5 - frames % 17) % 17


def h3_frame_segments(frame_count: int) -> list[tuple[int, int]]:
    """Half-open frame groups: the first five frames, then groups of seventeen."""
    return [(start, min(5 if start == 0 else start + 17, frame_count))
            for start in [0, *range(5, frame_count, 17)] if start < frame_count]


def select_video_resolution(ratio_width: int, ratio_height: int, megapixels: float, multiple: int, minimum: int, maximum: int) -> tuple[int, int]:
    """Select a multiple-aligned resolution that keeps the aspect ratio first.

    Each side of the exact-ratio size at the target pixel count is rounded down
    and up to ``multiple``. Of those (up to) four sizes, the one closest to the
    aspect ratio wins, so an exact-ratio size is chosen whenever one is among
    them. Distance from the pixel target breaks ties. One megapixel is
    1024 x 1024 pixels.
    """
    if ratio_width <= 0 or ratio_height <= 0:
        raise ValueError("Aspect ratio dimensions must be positive.")
    if megapixels <= 0:
        raise ValueError("Megapixels must be positive.")
    if multiple <= 0:
        raise ValueError("Dimension multiple must be positive.")
    lowest = math.ceil(minimum / multiple) * multiple
    highest = maximum // multiple * multiple
    if lowest > highest:
        raise ValueError("No multiple-aligned resolution fits between the minimum and maximum.")

    ratio_divisor = math.gcd(ratio_width, ratio_height)
    ratio_width //= ratio_divisor
    ratio_height //= ratio_divisor
    target_pixels = megapixels * 1024 * 1024
    scale = math.sqrt(target_pixels / (ratio_width * ratio_height))

    def aligned_sides(ideal: float) -> set[int]:
        return {min(max(side, lowest), highest) for side in (math.floor(ideal / multiple) * multiple, math.ceil(ideal / multiple) * multiple)}

    def candidate_key(dimensions: tuple[int, int]) -> tuple[float, float, int, int]:
        width, height = dimensions
        # Ratio error as a factor >= 1, so a size too wide and its mirror too tall rank the same.
        cross_width, cross_height = width * ratio_height, height * ratio_width
        ratio_error = max(cross_width, cross_height) / min(cross_width, cross_height)
        return ratio_error, abs(width * height - target_pixels), width, height

    candidates = [(width, height) for width in aligned_sides(ratio_width * scale) for height in aligned_sides(ratio_height * scale)]
    return min(candidates, key=candidate_key)
