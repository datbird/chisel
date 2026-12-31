"""Clean, repeating textures at real size, in the colors of the scan.

A video is too soft to show wood fibers or threads, so the detail is generated and the colors are measured.
Patterns that matter (a striped blanket) are cut from the video itself and made to repeat.
Every tile is made of three pictures: color, ORM (roughness in green, metal in blue) and a normal map.
"""
import numpy as np

# kind: tile size in meters, relief in millimeters, roughness low and high, least contrast, metal
KINDS = {
    "wood": (0.8, 0.25, 0.38, 0.62, 0.30, 0),
    "planks": (1.2, 1.2, 0.35, 0.60, 0.30, 0),
    "weave": (0.12, 0.5, 0.80, 0.95, 0.22, 0),
    "knit": (0.16, 2.0, 0.85, 0.98, 0.25, 0),
    "plush": (0.25, 0.35, 0.88, 1.00, 0.20, 0),
    "carpet": (0.35, 1.4, 0.92, 1.00, 0.25, 0),
    "leather": (0.25, 0.5, 0.35, 0.60, 0.15, 0),
    "plaster": (0.6, 0.35, 0.75, 0.90, 0.02, 0),
    "stone": (0.9, 0.05, 0.15, 0.40, 0.30, 0),
    "concrete": (1.0, 0.6, 0.75, 0.95, 0.12, 0),
    "metal": (0.3, 0.02, 0.22, 0.42, 0.06, 1),
    "paper": (0.2, 0.05, 0.85, 0.95, 0.03, 0),
    "copy": (0.4, 0.6, 0.80, 0.95, 0.0, 0),
}


# ---------- fields that repeat on all sides ----------

def _noise(rng, n, across, down, sharp=2.0):
    """Smooth random field, 0 mean and 1 spread. `across`, `down`: feature size in pixels."""
    fx, fy = np.fft.rfftfreq(n), np.fft.fftfreq(n)[:, None]
    r = (fx * across) ** 2 + (fy * down) ** 2
    spec = np.fft.rfft2(rng.normal(size=(n, n))) / (1 + (2 * r) ** sharp)
    spec[0, 0] = 0
    out = np.fft.irfft2(spec, s=(n, n))
    return out / max(out.std(), 1e-9)


def _rank(f):
    """Spread values evenly over 0 to 1, so any field can be mapped onto the measured colors."""
    flat = np.argsort(np.argsort(f, axis=None, kind="stable"), kind="stable")
    return (flat / (f.size - 1)).reshape(f.shape)


def _grid(n):
    t = (np.arange(n) + 0.5) / n
    return np.meshgrid(t, t)


def _cells(rng, n, count):
    """Distance to the nearest and second nearest of `count` x `count` jittered points, in cells. Repeats."""
    x, y = _grid(n)
    x, y = x * count, y * count
    jitter = rng.random((count, count, 2)) * 0.9 + 0.05
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    best = np.full((2, n, n), 9.0)
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            q = jitter[(j + b) % count, (i + a) % count]
            d = np.hypot(i + a + q[..., 0] - x, j + b + q[..., 1] - y)
            best = np.sort(np.concatenate([best, d[None]]), axis=0)[:2]
    return best


def _wood(rng, n, size):
    """Grain along the picture's x: growth lines, fine fibers and pores."""
    x, y = _grid(n)
    mm = n / (size * 1000)                       # pixels per millimeter
    bend = _noise(rng, n, 420 * mm, 45 * mm) * 0.30 + _noise(rng, n, 160 * mm, 14 * mm) * 0.06
    lines = y * max(3, round(size / 0.022)) + bend * size / 0.05
    ring = lines - np.floor(lines)
    ring = np.where(ring < 0.8, ring / 0.8, (1 - ring) / 0.2) ** 1.6   # slow to dark, quick back to light
    fiber = _noise(rng, n, 60 * mm, 0.7 * mm, 1.5)
    tone = _noise(rng, n, 500 * mm, 60 * mm)
    pores = np.clip(_noise(rng, n, 9 * mm, 0.5 * mm, 1.5) - 1.5, 0, 1.5) / 1.5
    shade = -1.7 * ring + 0.40 * fiber + 0.40 * tone - 1.5 * pores
    return shade, 0.25 * fiber / 3 - pores - 0.2 * ring


def _planks(rng, n, size):
    rows = max(2, round(size / 0.15))
    shade, high = np.zeros((n, n)), np.zeros((n, n))
    x, y = _grid(n)
    row = np.minimum((y * rows).astype(int), rows - 1)
    gap = np.zeros((n, n), bool)
    base = [_wood(rng, n, size) for _ in range(3)]
    for r in range(rows):
        m = row == r
        roll = (int(rng.integers(n)), int(rng.integers(n)))
        s, h = base[r % 3]
        joint = (r * 0.38 + rng.random() * 0.15) % 1.0
        away = np.abs((x - joint + 0.5) % 1.0 - 0.5) * size
        side = np.abs(y * rows - np.round(y * rows)) / rows * size
        shade[m] = (np.roll(s, roll, (0, 1)) + rng.normal() * 0.55)[m]
        high[m] = (np.roll(h, roll, (0, 1)) * 0.12)[m]
        gap |= m & ((away < 0.0012) | (side < 0.0012))
    shade[gap] = shade.min() - 1
    high[gap] = -1
    return shade, high


def _weave(rng, n, size):
    count = 2 * round(size / 0.0024 / 2)          # threads each way, even so that over and under repeats
    x, y = _grid(n)
    u, v = x * count, y * count
    slub = _noise(rng, n, n / 8, n / 60) * 0.06
    v, u = v + slub, u + slub.T
    i, j = np.floor(u).astype(int) % count, np.floor(v).astype(int) % count
    fu, fv = u - np.floor(u) - 0.5, v - np.floor(v) - 0.5
    over = (i + j) % 2 == 0
    warp = np.sqrt(np.clip(1 - (2 * fu) ** 2, 0, 1)) * (0.55 + 0.45 * np.cos(np.pi * fv))
    weft = np.sqrt(np.clip(1 - (2 * fv) ** 2, 0, 1)) * (0.55 + 0.45 * np.cos(np.pi * fu))
    high = np.where(over, warp, weft)
    yarn = np.where(over, rng.normal(size=count)[i], rng.normal(size=count)[j])     # heathered yarn
    return 1.3 * high + 0.35 * yarn + 0.3 * _noise(rng, n, 5, 5) + 0.2 * _noise(rng, n, n / 5, n / 5), high


def _knit(rng, n, size):
    cols, rows = max(4, round(size / 0.0065)), max(4, round(size / 0.0050))
    x, y = _grid(n)
    fu = x * cols - np.floor(x * cols) - 0.5
    fv = y * rows + np.abs(fu) * 1.5              # two slanted strands make the V of each stitch
    fv = fv - np.floor(fv) - 0.5
    strand = np.sqrt(np.clip(1 - (np.abs(np.abs(fu) - 0.25) / 0.27) ** 2, 0, 1))
    high = strand * (0.35 + 0.65 * np.sqrt(np.clip(1 - (fv / 0.52) ** 2, 0, 1)))
    fuzz = _noise(rng, n, 3, 3)
    return 1.5 * high + 0.25 * fuzz + 0.15 * _noise(rng, n, n / 5, n / 5), high + 0.05 * fuzz


def _plush(rng, n, size):
    mm = n / (size * 1000)
    fur = _noise(rng, n, 1.6 * mm, 7 * mm, 1.5)
    lay = _noise(rng, n, 45 * mm, 60 * mm)        # where a hand brushed it
    return 0.7 * fur + 0.8 * lay, _rank(fur) * 0.6 + _rank(lay) * 0.4


def _carpet(rng, n, size):
    near, _ = _cells(rng, n, max(8, round(size / 0.006)))
    loop = np.clip(1 - near, 0, 1)
    return 1.2 * loop + 0.4 * _noise(rng, n, 4, 4) + 0.35 * _noise(rng, n, n / 6, n / 6), loop


def _leather(rng, n, size):
    a, b = _cells(rng, n, max(8, round(size / 0.0045)))
    crease = np.clip((b - a) / 0.35, 0, 1) ** 0.5
    return 0.8 * crease + 0.5 * _noise(rng, n, n / 5, n / 5), crease


def _plaster(rng, n, size):
    mm = n / (size * 1000)
    bumps = _noise(rng, n, 5 * mm, 5 * mm) + 0.5 * _noise(rng, n, 14 * mm, 14 * mm)
    return bumps + 0.4 * _noise(rng, n, n / 3, n / 3), _rank(bumps)


def _stone(rng, n, size):
    f = sum(_noise(rng, n, n / s, n / s) / s ** 0.6 for s in (2, 4, 8, 16, 32))
    veins = np.exp(-np.abs(f) * 7) + 0.4 * np.exp(-np.abs(_noise(rng, n, n / 5, n / 5)) * 14)
    return 0.8 * _noise(rng, n, n / 3, n / 3) - 2.2 * veins + 0.15 * _noise(rng, n, 2, 2), -veins


def _concrete(rng, n, size):
    pits = np.clip(_noise(rng, n, 5, 5) - 2.2, 0, 1)
    f = sum(_noise(rng, n, n / s, n / s) / s ** 0.5 for s in (3, 9, 27, 81))
    return f - 2 * pits, 0.15 * _rank(f) - pits


def _metal(rng, n, size):
    brush = _noise(rng, n, n / 3, 1.2, 1.5)
    return brush, _rank(brush)


def _paper(rng, n, size):
    f = _noise(rng, n, 4, 4)
    return f, _rank(f)


MAKE = {"wood": _wood, "planks": _planks, "weave": _weave, "knit": _knit, "plush": _plush, "carpet": _carpet,
        "leather": _leather, "plaster": _plaster, "stone": _stone, "concrete": _concrete, "metal": _metal,
        "paper": _paper}


# ---------- colors from the video ----------

def _blur(a, r):
    """Box blur, twice, with the edge repeated. Enough to separate light from pattern."""
    r = int(max(1, min(r, min(a.shape[:2]) // 2 - 1)))
    for _ in range(2):
        for ax in (0, 1):
            pad = [(0, 0)] * a.ndim
            pad[ax] = (r + 1, r)
            c = np.cumsum(np.pad(a, pad, mode="edge"), axis=ax, dtype=np.float64)
            a = (np.take(c, range(2 * r + 1, c.shape[ax]), ax) - np.take(c, range(0, c.shape[ax] - 2 * r - 1), ax)) / (2 * r + 1)
    return a


def even_light(im, share=0.35):
    """Take slow changes of brightness (lamps, shadows) out of a patch, keep its colors."""
    lum = im.mean(2) + 1.0
    slow = _blur(lum, share * min(lum.shape))
    return np.clip(im * (np.median(lum) / slow)[..., None], 0, 255)


def _main_color(px):
    """The half of the pixels that agree with each other best: the material, not what lies on it."""
    at = np.median(px, 0)
    for _ in range(6):
        off = np.linalg.norm(px - at, axis=1)
        keep = off <= np.median(off)
        at = np.median(px[keep], 0)
    return px[keep]


def palette(px, least):
    """Dark, middle and light color of a patch, with the contrast the material needs to read as itself."""
    px = _main_color(np.asarray(px, float).reshape(-1, 3))
    lum = px @ [0.299, 0.587, 0.114]
    lo, hi = np.percentile(lum, [3, 97])          # without glare and dirt
    m = (lum >= lo) & (lum <= hi)
    px, lum = px[m], lum[m]
    a, b = np.percentile(lum, [20, 80])
    mid = np.median(px, 0)
    dark, light = np.median(px[lum <= a], 0), np.median(px[lum >= b], 0)
    level = max(mid.mean(), 6.0)
    have = (light.mean() - dark.mean()) / level
    if have < least:                              # the video blurred it away
        grow = (least - have) / 2
        dark, light = dark * (1 - grow), light + mid * grow
    elif have > 2.2 * least + 0.05:               # shadows and glare, not the material
        cut = (2.2 * least + 0.05) / have
        dark, light = mid + (dark - mid) * cut, mid + (light - mid) * cut
    return np.clip([dark, mid, light], 0, 255)


def _colorize(shade, colors):
    t = _rank(shade)
    # ranks spread evenly; bend them so that most of the surface stays near the middle color
    t = 0.5 + (t - 0.5) * (0.55 + 0.9 * np.abs(t - 0.5))
    return np.stack([np.interp(t, [0.0, 0.5, 1.0], colors[:, i]) for i in range(3)], 2)


def seamless(im):
    """Cut a repeating tile out of a patch: the size at which the pattern meets itself again, then a soft joint."""
    for ax in (1, 0):
        a = np.moveaxis(im, ax, 0).astype(np.float32)
        n = len(a)
        lap = max(4, n // 8)
        small = a[:, ::max(1, a.shape[1] // 160)]
        best = None
        for w in range(max(lap * 2, int(n * 0.45)), n - lap + 1):
            miss = float(np.mean((small[:lap] - small[w:w + lap]) ** 2)) * (1 + 0.15 * (n - w) / n)
            if best is None or miss < best[0]:
                best = miss, w
        w = best[1]
        t = np.linspace(0, 1, lap)[:, None, None]
        t = t * t * (3 - 2 * t)
        out = a[:w].copy()
        out[:lap] = a[w:w + lap] * (1 - t) + a[:lap] * t      # its start continues what follows its end
        im = np.moveaxis(out, 0, ax)
    return im


def _resize(im, w, h):
    from PIL import Image
    return np.asarray(Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)).resize((w, h), Image.LANCZOS), float)


def normal_map(high, relief_mm, size):
    """Height field (0 to 1) to a normal map, Blender and glTF direction (green up)."""
    h, w = high.shape
    f = (high - high.min()) / max(np.ptp(high), 1e-9) * relief_mm / 1000
    gx = (np.roll(f, -1, 1) - np.roll(f, 1, 1)) / (2 * size[0] / w)
    gy = (np.roll(f, 1, 0) - np.roll(f, -1, 0)) / (2 * size[1] / h)
    n = np.stack([-gx, -gy, np.ones_like(f)], 2)
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return n * 127.5 + 127.5


# ---------- one request ----------

def _patch(scan, frame, quad):
    """The part of a flat surface between `at` and `at` + across + down, straightened. Pixels are square."""
    from .paint import _bilinear
    from .look import project
    at, across, down = (np.asarray(v, float) for v in quad)
    W, H = np.linalg.norm(across), np.linalg.norm(down)
    c = scan.cam(frame)
    corners = np.array([at, at + across, at + down, at + across + down])
    px, z = project(c, corners)
    if (z < 0.1).any() or (px < -2).any() or (px[:, 0] > c["w"] + 2).any() or (px[:, 1] > c["h"] + 2).any():
        raise ValueError("that area reaches outside the frame, choose a smaller one")
    seen = max(np.linalg.norm(px[1] - px[0]) / W, np.linalg.norm(px[2] - px[0]) / H)     # pixels per meter
    w, h = (int(np.clip(v * seen, 8, 1400)) for v in (W, H))
    U, V = np.meshgrid((np.arange(w) + 0.5) / w, (np.arange(h) + 0.5) / h)
    P = at + U.ravel()[:, None] * across + V.ravel()[:, None] * down
    im = _bilinear(scan.images([frame])[frame], project(c, P)[0], c).reshape(h, w, 3)
    return im, W, H


def make(scan, q):
    """q: kind, dest (path without ending), res, and one of: colors [[r,g,b]..], frame + quad, or points + normals."""
    from PIL import Image
    kind = q["kind"]
    if kind not in KINDS:
        raise ValueError(f"unknown kind '{kind}'; there are {', '.join(KINDS)}")
    tile, relief, r0, r1, least, metal = KINDS[kind]
    size = float(q.get("size") or tile)
    if not 0.02 <= size <= 10:
        raise ValueError("size must be 0.02 to 10 meters")
    n = int(q.get("res") or 1024)
    how, patch = "the colors given", None
    if q.get("colors"):
        px = np.array(q["colors"], float)
        colors = palette(np.repeat(px, 40, 0), least) if len(px) == 1 else np.array(
            [px.min(0), np.median(px, 0), px.max(0)] if len(px) != 3 else sorted(px.tolist(), key=sum))
    elif q.get("quad"):
        patch, W, H = _patch(scan, int(q["frame"]), q["quad"])
        patch = even_light(patch)
        colors, how = palette(patch, least), f"frame {q['frame']}"
    else:
        from . import paint
        col, seen = paint.sample(scan, np.array(q["points"]), np.array(q["normals"]), 0.05)
        if seen.sum() < 30:
            raise ValueError("the video does not show this object without something in front of it: give frame and area, or color")
        colors, how = palette(col[seen], least), "all frames that show it"
    if kind == "copy":
        if patch is None:
            raise ValueError("kind 'copy' needs frame and area: the part of the pattern to repeat")
        if min(patch.shape[:2]) < 40:
            raise ValueError("that area is too small or too far away to copy a pattern, use a closer frame")
        cut = seamless(patch)
        wide, tall = W * cut.shape[1] / patch.shape[1], H * cut.shape[0] / patch.shape[0]
        k = min(4.0, n / max(cut.shape[:2]))
        w, h = max(16, round(cut.shape[1] * k)), max(16, round(cut.shape[0] * k))
        color = _resize(np.tile(cut, (3, 3, 1)), w * 3, h * 3)[h:2 * h, w:2 * w]      # so the joint stays clean
        lum = color.mean(2)
        high = _rank(lum - np.tile(_blur(np.tile(lum, (3, 3)), min(w, h) / 12)[h:2 * h, w:2 * w], (1, 1)))
        # the video cannot show threads, so give the cloth some
        thread = _weave(np.random.default_rng(1), 512, 0.12)[1]
        ty = (np.arange(h) * tall / h / 0.12 * 512).astype(int) % 512
        tx = (np.arange(w) * wide / w / 0.12 * 512).astype(int) % 512
        high = 0.5 * high + 0.5 * thread[np.ix_(ty, tx)]
        size_out = [wide, tall]
    else:
        shade, high = MAKE[kind](np.random.default_rng(int(q.get("seed", 0))), n, size)
        color, size_out = _colorize(shade, colors), [size, size]
    h01 = (high - high.min()) / max(np.ptp(high), 1e-9)
    rough = r1 - (r1 - r0) * h01
    if q.get("rough") is not None:
        rough = np.clip(rough - rough.mean() + float(q["rough"]), 0.02, 1)
    orm = np.stack([np.full_like(rough, 255), rough * 255, np.full_like(rough, 255.0 * metal)], 2)
    for name, im in (("color", color), ("orm", orm), ("normal", normal_map(high, relief * float(q.get("bump", 1)), size_out))):
        Image.fromarray(np.clip(im + 0.5, 0, 255).astype(np.uint8)).save(f"{q['dest']}_{name}.png")
    return {"size": [round(float(v), 4) for v in size_out], "from": how,
            "colors": ["#%02x%02x%02x" % tuple(int(v) for v in c) for c in colors]}
