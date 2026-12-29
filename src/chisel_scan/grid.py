"""Frames with a labeled pixel grid, so marks can be read off them."""
from pathlib import Path

from . import video


def draw(frames_dir, frames, outdir):
    from PIL import Image, ImageDraw, ImageFont
    out = []
    for f, path in sorted(frames.items()):
        im = Image.open(path).convert("RGB")
        step = 50 if max(im.size) < 800 else 100 if max(im.size) < 2400 else 200
        lines = im.copy()
        d = ImageDraw.Draw(lines)
        for x in range(0, im.width, step):
            d.line((x, 0, x, im.height), fill=(0, 255, 255))
        for y in range(0, im.height, step):
            d.line((0, y, im.width, y), fill=(0, 255, 255))
        im = Image.blend(im, lines, 0.4)
        d = ImageDraw.Draw(im)
        font = ImageFont.load_default(size=max(12, max(im.size) // 100))
        label = lambda xy, s: d.text(xy, s, fill=(255, 255, 0), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
        for x in range(step, im.width, step):
            label((x + 2, 2), str(x))
            label((x + 2, im.height - font.size - 4), str(x))
        for y in range(step, im.height, step):
            label((3, y + 1), str(y))
        label((3, 2), f"#{f}")
        target = Path(outdir) / f"grid_{f:06d}.jpg"
        im.save(target, quality=93)
        out.append(str(target))
    return out


def run(path, frames, outdir, stored=False):
    """stored=True ignores the rotation tag: the pixels a capture package's poses refer to."""
    info = video.probe(path)
    bad = [f for f in frames if not 0 <= f < len(info["times"])]
    if bad:
        raise ValueError(f"frames {bad} are outside the video (0 to {len(info['times']) - 1})")
    got = video.extract(path, frames, Path(outdir) / "plain", autorotate=not stored)
    return draw(Path(outdir) / "plain", got, outdir)
