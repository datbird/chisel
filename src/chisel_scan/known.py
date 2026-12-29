"""Set true scale from a size somebody knows: "floor tile=0.6@x1,y1,x2,y2,frame" or "height=2.5"."""
import numpy as np

from . import geom


def parse(text):
    try:
        label, rest = text.split("=", 1)
        meters, _, where = rest.partition("@")
        out = {"label": label.strip(), "meters": float(meters)}
        if where:
            x1, y1, x2, y2, frame = where.split(",")
            out.update(p=[(float(x1), float(y1)), (float(x2), float(y2))], frame=int(frame))
        elif not any(w in out["label"].lower() for w in ("height", "ceiling")):
            raise ValueError("without pixel points only a room height can be used")
        if not out["meters"] > 0:
            raise ValueError("size must be above zero")
    except ValueError as e:
        raise ValueError(f'bad --known "{text}": use "label=meters@x1,y1,x2,y2,frame" or "height=meters" ({e})')
    return out


def ray(camera, pixel, source_size, k1=0.0):
    """World ray through a pixel of the source video. The saved image may be resized and undistorted."""
    fx, fy, cx, cy = camera["intrinsics"]
    u = pixel[0] * camera["width"] / source_size[0]
    v = pixel[1] * camera["height"] / source_size[1]
    xd, yd = (u - cx) / fx, (v - cy) / fy
    x, y = xd, yd
    for _ in range(8):
        k = 1 + k1 * (x * x + y * y)
        x, y = xd / k, yd / k
    M = np.array(camera["matrix"])
    d = M[:3, :3] @ [x, -y, -1.0]
    return M[:3, 3], d / np.linalg.norm(d)


def scale_factor(doc, knowns, source_size, k1=0.0):
    """Factor to multiply the place by, its error in percent, and what it came from."""
    boxes = [(np.array(o["center"]), o["size"], o["rot_z"]) for o in doc["objects"]
             if o["kind"] not in ("door", "window", "opening") and o["evidence"]["level"] != "guessed"]
    cams = {c["frame"]: c for c in doc["cameras"]}
    found = []
    for k in knowns:
        if "p" not in k:
            wall = next((o for o in doc["objects"] if o["kind"] == "ceiling"), None)
            if wall is None or wall["evidence"]["level"] == "guessed":
                raise ValueError("cannot scale by room height: no ceiling was seen")
            found.append((k["meters"] / (wall["center"][2] - wall["size"][2] / 2), 2.0, k["label"]))
            continue
        c = cams.get(k["frame"])
        if c is None:
            raise ValueError(f'--known frame {k["frame"]} has no solved camera; pick one of {sorted(cams)}')
        hits = []
        for p in k["p"]:
            o, d = ray(c, p, source_size, k1)
            t, _ = geom.box_hit(o, d[None], boxes)
            if not np.isfinite(t[0]):
                raise ValueError(f'--known "{k["label"]}": pixel {p} does not land on any fitted surface')
            hits.append(o + d * t[0])
        dist = float(np.linalg.norm(hits[0] - hits[1]))
        px = float(np.hypot(*np.subtract(*k["p"])))
        if dist < 1e-6 or px < 8:
            raise ValueError(f'--known "{k["label"]}": the two points are too close together')
        found.append((k["meters"] / dist, 100 * 2.8 / px + 1.0, k["label"]))
    w = np.array([1 / e ** 2 for _, e, _ in found])
    f = np.array([f for f, _, _ in found])
    s = float((w * f).sum() / w.sum())
    err = float(max(np.sqrt(1 / w.sum()), np.abs(f / s - 1).max() * 100))
    return s, err, "known size: " + ", ".join(n for _, _, n in found)
