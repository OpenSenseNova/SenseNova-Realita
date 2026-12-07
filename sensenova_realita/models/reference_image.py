from __future__ import annotations

import math

from PIL import Image, ImageOps

CANVAS_MULTIPLE = 32
MAX_ASPECT_RATIO = 4.0
PAD_COLOR = (0, 0, 0)


def _positive(width: int, height: int) -> None:
    if width <= 0 or height <= 0:
        raise ValueError(f"image dimensions must be positive, got {width}x{height}")


def _pad_extreme_aspect(image: Image.Image) -> Image.Image:
    _positive(image.width, image.height)
    width, height = image.size
    if width > MAX_ASPECT_RATIO * height:
        height = math.ceil(width / MAX_ASPECT_RATIO)
    elif height > MAX_ASPECT_RATIO * width:
        width = math.ceil(height / MAX_ASPECT_RATIO)
    if image.size == (width, height):
        return image
    delta_width = width - image.width
    delta_height = height - image.height
    left = delta_width // 2
    top = delta_height // 2
    return ImageOps.expand(
        image,
        border=(left, top, delta_width - left, delta_height - top),
        fill=PAD_COLOR,
    )


def _match_canvas(
    width: int, height: int, target_width: int, target_height: int
) -> tuple[int, int]:
    _positive(width, height)
    _positive(target_width, target_height)
    scale = min(1.0, math.sqrt((target_width * target_height) / (width * height)))
    resized_height = max(
        CANVAS_MULTIPLE, round(height * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE
    )
    resized_width = max(
        CANVAS_MULTIPLE, round(width * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE
    )
    if resized_width > MAX_ASPECT_RATIO * resized_height:
        resized_height = (
            math.ceil(resized_width / MAX_ASPECT_RATIO / CANVAS_MULTIPLE)
            * CANVAS_MULTIPLE
        )
    elif resized_height > MAX_ASPECT_RATIO * resized_width:
        resized_width = (
            math.ceil(resized_height / MAX_ASPECT_RATIO / CANVAS_MULTIPLE)
            * CANVAS_MULTIPLE
        )
    return resized_width, resized_height


def prepare_reference_image(
    image: Image.Image, target_width: int, target_height: int
) -> Image.Image:
    """Apply the sole public resize policy: aspect-safe ``match``."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    image = _pad_extreme_aspect(image)
    width, height = _match_canvas(
        image.width, image.height, target_width, target_height
    )
    if image.size == (width, height):
        return image
    scale = min(width / image.width, height / image.height)
    resized_width = min(width, max(1, round(image.width * scale)))
    resized_height = min(height, max(1, round(image.height * scale)))
    resized = image.resize(
        (resized_width, resized_height), Image.Resampling.LANCZOS
    )
    canvas = Image.new("RGB", (width, height), PAD_COLOR)
    canvas.paste(
        resized, ((width - resized_width) // 2, (height - resized_height) // 2)
    )
    return canvas

