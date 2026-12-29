#!/usr/bin/env python3
"""Draws the app icon: viewfinder corners around a simple box. Needs Pillow."""
from pathlib import Path
from PIL import Image, ImageDraw

S = 4  # supersample
img = Image.new("RGB", (1024 * S, 1024 * S), (32, 34, 38))
d = ImageDraw.Draw(img)


def line(points, color, width):
    pts = [(x * S, y * S) for x, y in points]
    d.line(pts, fill=color, width=width * S, joint="curve")
    r = width * S / 2
    for x, y in (pts[0], pts[-1]):
        d.ellipse((x - r, y - r, x + r, y + r), fill=color)


for cx, cy, dx, dy in ((190, 190, 1, 1), (834, 190, -1, 1), (190, 834, 1, -1), (834, 834, -1, -1)):
    line([(cx, cy + 150 * dy), (cx, cy), (cx + 150 * dx, cy)], (235, 235, 238), 44)

top, left, right, mid, low_l, low_r, bottom = (512, 300), (330, 402), (694, 402), (512, 506), (330, 620), (694, 620), (512, 724)
for face, color in (((top, right, mid, left), (246, 176, 92)),
                    ((left, mid, bottom, low_l), (201, 112, 32)),
                    ((mid, right, low_r, bottom), (163, 81, 10))):
    d.polygon([(x * S, y * S) for x, y in face], fill=color)

out = Path(__file__).resolve().parent.parent / "App/Assets.xcassets/AppIcon.appiconset/icon.png"
img.resize((1024, 1024), Image.LANCZOS).save(out)
