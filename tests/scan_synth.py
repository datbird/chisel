"""Made-up rooms with known answers, for the scan tests. numpy only; also imported by Blender."""
import math

import numpy as np


def Rz(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])


class Room:
    """A w x d x h room, turned by `yaw` and moved to `at`, holding boxes standing on the floor.

    Boxes are (x, y, sx, sy, sz, rot) in room coordinates, x and y measured from the room center."""

    def __init__(self, w=4.6, d=3.4, h=2.6, yaw=0.0, at=(0, 0), boxes=()):
        self.w, self.d, self.h, self.yaw = w, d, h, yaw
        self.at = np.array([*at, 0.0])
        self.R = Rz(yaw)
        self.boxes = [(self.world([x, y, sz / 2]), np.array([sx, sy, sz], float), rot + yaw)
                      for x, y, sx, sy, sz, rot in boxes]

    def world(self, p):
        return np.asarray(p, float) @ self.R.T + self.at

    def local(self, p):
        return (np.asarray(p, float) - self.at) @ self.R

    def cast(self, origins, dirs):
        """Nearest surface per ray. Returns distance, world normal, surface id (0..5 room, 6+ box faces)."""
        o = self.local(np.broadcast_to(origins, dirs.shape))
        d = dirs @ self.R
        d = np.where(np.abs(d) < 1e-9, 1e-9, d)
        lo = np.array([-self.w / 2, -self.d / 2, 0])
        hi = np.array([self.w / 2, self.d / 2, self.h])
        t = np.where(d > 0, (hi - o) / d, (lo - o) / d)
        axis = t.argmin(1)
        best = t[np.arange(len(t)), axis]
        side = (d[np.arange(len(t)), axis] > 0).astype(int)
        sid = axis * 2 + side
        normal = np.zeros_like(d)
        normal[np.arange(len(t)), axis] = -np.sign(d[np.arange(len(t)), axis])
        normal = normal @ self.R.T
        for k, (c, s, r) in enumerate(self.boxes):
            B = Rz(r)
            bo = (np.broadcast_to(origins, dirs.shape) - c) @ B
            bd = dirs @ B
            bd = np.where(np.abs(bd) < 1e-9, 1e-9, bd)
            a, b = (-s / 2 - bo) / bd, (s / 2 - bo) / bd
            near, far = np.minimum(a, b), np.maximum(a, b)
            t0, t1 = near.max(1), far.min(1)
            hit = (t1 >= t0) & (t0 > 1e-4) & (t0 < best)
            ax = near.argmax(1)
            n = np.zeros_like(d)
            n[np.arange(len(t)), ax] = -np.sign(bd[np.arange(len(t)), ax])
            normal[hit] = (n @ B.T)[hit]
            sid[hit] = 6 + k * 6 + ax[hit] * 2 + (n[np.arange(len(t)), ax] < 0)[hit]
            best[hit] = t0[hit]
        return best, normal, sid

    def cloud(self, density=600, noise=0.005, seed=1, drop_walls=(), ceiling=True, outliers=0.0):
        """Surface points as a scanner inside the room would leave them."""
        rng = np.random.default_rng(seed)
        out = []

        def face(origin, u, v, keep=None):
            n = int(density * np.linalg.norm(u) * np.linalg.norm(v))
            p = origin + rng.random((n, 1)) * u + rng.random((n, 1)) * v
            out.append(p if keep is None else p[keep(p)])

        w, d, h = self.w, self.d, self.h
        X, Y, Z = np.array([w, 0, 0.0]), np.array([0, d, 0.0]), np.array([0, 0, h])
        o = np.array([-w / 2, -d / 2, 0])
        boxes = [(self.local(c), s, r - self.yaw) for c, s, r in self.boxes]

        def outside(p):
            keep = np.ones(len(p), bool)
            for c, s, r in boxes:
                q = (p - c) @ Rz(r)
                keep &= ~(np.abs(q) <= s / 2 + 0.002).all(1)
            return keep

        face(o, X, Y, outside)
        if ceiling:
            face(o + Z, X, Y)
        walls = {"south": (o, X), "north": (o + Y, X), "west": (o, Y), "east": (o + X, Y)}
        for name, (start, u) in walls.items():
            if name not in drop_walls:
                face(start, u, Z, outside)
        for c, s, r in boxes:
            B = Rz(r)
            ax = [B[:, 0] * s[0], B[:, 1] * s[1], np.array([0, 0, s[2]])]
            low = c - (ax[0] + ax[1] + ax[2]) / 2
            inside = lambda p: (np.abs(p[:, 0]) < w / 2 - 0.01) & (np.abs(p[:, 1]) < d / 2 - 0.01)
            face(low + ax[2], ax[0], ax[1], inside)
            for i, j in ((0, 1), (1, 0)):
                face(low, ax[i], ax[2], inside)
                face(low + ax[j], ax[i], ax[2], inside)
        p = self.world(np.vstack(out))
        p += rng.normal(0, noise, p.shape)
        if outliers:
            n = int(outliers * len(p))
            p[rng.choice(len(p), n, replace=False)] = self.world(
                rng.uniform([-w, -d, -0.3], [w, d, h + 0.3], (n, 3)))
        return p


FURNITURE = [(-1.55, 1.3, 1.2, 0.7, 0.75, 0), (1.4, -0.9, 0.9, 0.9, 0.45, 25), (1.9, 1.0, 0.5, 1.1, 1.3, 0)]

ROOMS = {
    "plain": dict(w=4.6, d=3.4, h=2.6, boxes=FURNITURE),
    "turned": dict(w=3.8, d=5.2, h=2.4, yaw=33, at=(2.0, -1.0),
                   boxes=[(0.0, 1.9, 1.6, 0.8, 0.5, 0), (-1.3, -1.2, 0.6, 0.6, 1.0, 40), (1.2, -0.4, 0.8, 1.4, 0.72, -10)]),
    "tall": dict(w=6.0, d=4.4, h=3.1, yaw=-17, boxes=[(-2.2, -1.5, 1.0, 1.0, 0.9, 0), (0.3, 0.2, 1.8, 0.9, 0.75, 70),
                                                      (2.3, 1.5, 0.7, 0.7, 1.8, 0), (1.5, -1.6, 0.4, 0.4, 0.45, 15)]),
}

CLUTTER = [(0.2, 0.9, 0.25, 0.3, 0.3, 20), (-0.6, -1.2, 0.35, 0.2, 0.5, -30), (0.5, 0.1, 0.18, 0.18, 0.2, 0),
           (-1.9, -0.3, 0.3, 0.45, 0.35, 5), (1.0, 1.35, 0.6, 0.25, 0.9, 0), (-0.9, 0.2, 0.2, 0.35, 0.15, 45)]
ROOMS["cluttered"] = dict(w=4.8, d=3.6, h=2.5, yaw=12, boxes=FURNITURE + CLUTTER)


def look(pos, at):
    """Camera to world, Blender convention: looks down -Z with +Y up."""
    f = np.asarray(at, float) - pos
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = r, np.cross(r, f), -f, pos
    return M


def walk(room, n=60, seed=2, loop=0.6, sweep=1.0):
    """A handheld loop round the room looking outward and a little down."""
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n):
        a = 2 * math.pi * sweep * k / n
        p = [room.w * loop / 2 * 0.8 * math.cos(a), room.d * loop / 2 * 0.8 * math.sin(a),
             1.5 + 0.12 * math.sin(3 * a) + rng.normal(0, 0.01)]
        # look across the room past the middle, sweeping
        t = [room.w * 0.55 * math.cos(a + 2.2), room.d * 0.55 * math.sin(a + 2.2), 0.95 + 0.45 * math.sin(2 * a)]
        out.append(look(room.world(p), room.world(t)))
    return out


def rays(M, K, width, height):
    fx, fy, cx, cy = K
    u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    d = np.stack([(u - cx) / fx, -(v - cy) / fy, -np.ones_like(u)], -1).reshape(-1, 3)
    return d @ M[:3, :3].T     # unit depth along the view axis, so t is the z depth


def truth_boxes(room):
    return [(c, s, r) for c, s, r in room.boxes]


def walls_of(objects):
    return [o for o in objects if o["kind"] == "wall"]


def match_walls(room, objects):
    """Per true wall: (plane offset error, length error, found object) for the closest fitted wall."""
    out = []
    for axis, sign, length in ((0, 1, room.d), (0, -1, room.d), (1, 1, room.w), (1, -1, room.w)):
        n = room.R[:, axis] * sign
        plane = (room.w if axis == 0 else room.d) / 2 + n @ room.at
        best = None
        for o in walls_of(objects):
            inward = -Rz(o["rot_z"])[:, 1]
            if inward @ -n < 0.95:
                continue
            face = np.array(o["center"]) + inward * o["size"][1] / 2
            e = abs(n @ face - plane)
            if best is None or e < best[0]:
                best = (float(e), float(abs(o["size"][0] - length)), o)
        out.append(best)
    return out


def match_boxes(room, objects):
    """Per true box: (center error, sorted size error, object)."""
    found = [o for o in objects if o["kind"] == "box"]
    out = []
    for c, s, r in room.boxes:
        if not found:
            out.append(None)
            continue
        o = min(found, key=lambda o: np.linalg.norm(np.array(o["center"])[:2] - c[:2]))
        dims = np.array(o["size"])
        # the fit may call either horizontal side x
        e = min(np.abs(dims - s).max(), np.abs(dims[[1, 0, 2]] - s).max())
        out.append((float(np.linalg.norm(np.array(o["center"]) - c)), float(e), o))
    return out
