#!/usr/bin/env python3
"""Mark a zero-based (x, y) pixel coordinate on an image."""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw


def mark_pixel(image_path: Path, x: int, y: int, output_path: Path) -> None:
    if image_path.resolve() == output_path.resolve():
        raise ValueError("Output path must differ from the input image path.")

    with Image.open(image_path) as source:
        image = source.convert("RGB")

    width, height = image.size
    if not (0 <= x < width and 0 <= y < height):
        raise ValueError(f"Pixel ({x}, {y}) is outside the {width}x{height} image.")

    draw = ImageDraw.Draw(image)
    radius = 8
    circle = (x - radius, y - radius, x + radius, y + radius)
    horizontal = (x - radius - 4, y, x + radius + 4, y)
    vertical = (x, y - radius - 4, x, y + radius + 4)
    for color, line_width in (("white", 5), ("red", 2)):
        draw.ellipse(circle, outline=color, width=line_width)
        draw.line(horizontal, fill=color, width=line_width)
        draw.line(vertical, fill=color, width=line_width)
    draw.point((x, y), fill="red")

    label = f"({x}, {y})"
    left, top, right, bottom = draw.textbbox((0, 0), label)
    label_width = right - left
    label_height = bottom - top
    label_x = max(0, min(x + radius + 6, width - label_width - 4))
    label_y = max(0, min(y + radius + 6, height - label_height - 4))
    draw.rectangle(
        (label_x, label_y, label_x + label_width + 3, label_y + label_height + 3),
        fill="white",
    )
    draw.text((label_x + 2 - left, label_y + 2 - top), label, fill="red")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Input image path")
    parser.add_argument("x", type=int, help="Pixel column, counted from the left starting at 0")
    parser.add_argument("y", type=int, help="Pixel row, counted from the top starting at 0")
    parser.add_argument("-o", "--output", type=Path, help="Output path (default: <image_stem>_marked.png)")
    args = parser.parse_args()
    output_path = args.output or args.image.with_name(f"{args.image.stem}_marked.png")
    try:
        mark_pixel(args.image, args.x, args.y, output_path)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Saved marked image: {output_path}")


if __name__ == "__main__":
    main()
