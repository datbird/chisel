"""Fit floor, walls, ceiling and upright boxes to a point cloud. numpy only.

    from chisel_scan.fit import fit_room
    result = fit_room(points, normals=None, colors=None)   # points in meters, Z up
    result["objects"]    # place-file objects, floor at z = 0
    result["transform"]  # 4x4 from the input's coordinates to the objects' coordinates
"""
import math

import numpy as np

from . import geom, place

WALL_T = 0.1   # walls have no measurable thickness from inside; assumed
SLAB_T = 0.05


def _thin(points, limit, size=0.015):
    """Voxel average until at most `limit` points are left. Returns index-free arrays."""
    pts = points
    while True:
        pts = geom.voxel_down(points, size)[0]
        if len(pts) <= limit:
            return pts, size
        size *= max(1.15, math.sqrt(len(pts) / limit))


def drop_stray(points, cell=0.1, share=0.12):
    """Mask of points with company. Lone points (through windows, reflections) would hide real walls."""
    q = np.floor(points / cell).astype(np.int64) + (1 << 19)
    key = (q[:, 0] << 40) | (q[:, 1] << 20) | q[:, 2]
    cells, inv, n = np.unique(key, return_inverse=True, return_counts=True)
    near = np.zeros(len(cells))
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            for k in (-1, 0, 1):
                want = cells + (i << 40) + (j << 20) + k
                at = np.minimum(np.searchsorted(cells, want), len(cells) - 1)
                near += np.where(cells[at] == want, n[at], 0)
    mine = near[inv]
    return mine >= max(3, share * np.median(mine))


def manhattan_frame(normals, rng):
    """The three square directions most normals agree with."""
    n = normals[rng.choice(len(normals), min(len(normals), 4000), replace=False)]
    best, frame = -1, np.eye(3)
    for _ in range(400):
        a = n[rng.integers(len(n))]
        perp = n[np.abs(n @ a) < 0.12]
        if not len(perp):
            continue
        b = perp[rng.integers(len(perp))]
        b = geom.unit(b - a * (a @ b))
        f = np.stack([a, b, np.cross(a, b)])
        score = (np.abs(n @ f.T).max(1) > 0.97).sum()
        if score > best:
            best, frame = score, f
    for _ in range(3):
        d = n @ frame.T
        near = np.abs(d).max(1) > 0.96
        axis = np.abs(d[near]).argmax(1)
        sign = np.sign(d[near][np.arange(near.sum()), axis])
        h = np.zeros((3, 3))
        for i in range(3):
            h[i] = (n[near][axis == i] * sign[axis == i, None]).sum(0)
        u, _, vt = np.linalg.svd(h)
        frame = u @ vt
    return frame


def refine_up(up, normals):
    """Level surfaces should line up with up, wall normals should be square to it."""
    for limit in (20, 12, 7):
        d = np.abs(normals @ up)
        level = normals[d > math.cos(math.radians(limit))]
        side = normals[d < math.sin(math.radians(limit))]
        if len(level) + len(side) < 20:
            break
        m = level.T @ level - side.T @ side
        v = np.linalg.eigh(m)[1][:, -1]
        v = v if v @ up > 0 else -v
        if v @ up < math.cos(math.radians(25)):
            break
        up = v
    return up


def guess_up(points, normals, rng):
    """Which way is up with no cameras. Furniture stands on the floor and nothing touches the ceiling,
    so the floor is the face with far more sides of things ending at it than the face opposite."""
    frame = manhattan_frame(normals, rng)
    local = points @ frame.T
    ndot = np.abs(normals @ frame.T)
    lo, hi = np.percentile(local, 0.5, axis=0), np.percentile(local, 99.5, axis=0)
    best, up = -np.inf, frame[2]
    for i in range(3):
        others = [k for k in range(3) if k != i]
        inner = ((local[:, others] > lo[others] + 0.15) & (local[:, others] < hi[others] - 0.15)).all(1)
        side = inner & (ndot[:, i] < 0.3)
        low = (side & (local[:, i] > lo[i] + 0.02) & (local[:, i] < lo[i] + 0.2)).sum()
        high = (side & (local[:, i] < hi[i] - 0.02) & (local[:, i] > hi[i] - 0.2)).sum()
        # bare rooms have neither: they are usually flatter than they are wide
        score = abs(int(low) - int(high)) / len(points) + 0.002 / max(hi[i] - lo[i], 0.1)
        if score > best:
            best, up = score, frame[i] if low >= high else -frame[i]
    return up


def _slabs(z, level, xy, cell=0.1):
    """Heights holding level surface, each with the floor area it covers."""
    z, xy = z[level], xy[level]
    if not len(z):
        return []
    step = 0.02
    k = np.round(z / step).astype(int)
    out = []
    for b in np.unique(k):
        m = np.abs(k - b) <= 2
        area = len(np.unique(geom.voxel_keys(np.c_[xy[m], np.zeros(m.sum())], cell))) * cell * cell
        out.append((float(np.median(z[m])), area))
    return out


def find_levels(points, normals):
    """Floor and ceiling heights. Ceiling is None when none was seen."""
    slabs = _slabs(points[:, 2], np.abs(normals[:, 2]) > 0.9, points[:, :2])
    if not slabs:
        raise ValueError("no floor found: the cloud has no level surface")
    top = max(a for _, a in slabs)
    good = [s for s in slabs if s[1] >= max(min(0.4, top), 0.2 * top)]
    low = min(z for z, _ in good)
    floor = max((s for s in good if s[0] < low + 0.1), key=lambda s: s[1])[0]
    high = [s for s in good if s[0] > floor + 1.8]
    ceil = None
    if high:
        peak = max(z for z, _ in high)
        ceil = max((s for s in high if s[0] > peak - 0.1), key=lambda s: s[1])[0]
    return floor, ceil


def _ransac_lines(xy, n2, tol, rng, min_points, count=24):
    """Vertical planes seen from above, strongest first. Returns index arrays."""
    left = np.arange(len(xy))
    out = []
    while len(out) < count and len(left) >= min_points:
        pick = left[rng.choice(len(left), min(len(left), 300), replace=False)]
        q, m = xy[left], n2[left]
        off = np.abs(q @ n2[pick].T - (xy[pick] * n2[pick]).sum(1))
        hit = (off < tol) & (np.abs(m @ n2[pick].T) > 0.85)
        best = int(hit.sum(0).argmax())
        inl = hit[:, best]
        for _ in range(3):
            if inl.sum() < 3:
                break
            c = q[inl].mean(0)
            w, v = np.linalg.eigh((q[inl] - c).T @ (q[inl] - c))
            n = v[:, 0]
            inl = (np.abs((q - c) @ n) < tol) & (np.abs(m @ n) > 0.8)
        if inl.sum() < min_points:
            break
        out.append(left[inl])
        left = left[~inl]
    return out


def find_walls(points, normals, floor, ceil, noise, inside, rng, sparse=False):
    z = points[:, 2]
    top = ceil if ceil is not None else float(np.percentile(z, 99.5))
    body = (z > floor + 0.08) & (z < (ceil - 0.05 if ceil is not None else np.inf))
    cand = body & (np.abs(normals[:, 2]) < (0.5 if sparse else 0.3))
    pts, n2 = points[cand], geom.unit(normals[cand][:, :2])
    tol = max(0.03, 2.5 * noise)
    height = top - floor
    walls = []
    everything = points[body]
    for idx in _ransac_lines(pts[:, :2], n2, tol, rng, 12 if sparse else 40):
        q = pts[idx]
        c = q[:, :2].mean(0)
        w, v = np.linalg.eigh((q[:, :2] - c).T @ (q[:, :2] - c))
        n, d = v[:, 0], v[:, 1]
        t = (q[:, :2] - c) @ d
        order = np.argsort(t)
        cuts = np.where(np.diff(t[order]) > 1.6)[0] + 1
        for part in np.split(order, cuts):
            if len(part) < (12 if sparse else 40):
                continue
            seg = q[part]
            t0, t1 = float(np.percentile(t[part], 0.3)), float(np.percentile(t[part], 99.7))
            if t1 - t0 < 0.45 or seg[:, 2].max() - seg[:, 2].min() < 0.8:
                continue
            if np.percentile(seg[:, 2], 98) < floor + min(1.6, 0.6 * height):
                continue
            cells = len(np.unique(geom.voxel_keys(np.c_[t[part], seg[:, 2], np.zeros(len(part))], 0.15)))
            if cells * 0.15 ** 2 < (0.25 if sparse else 0.4):
                continue
            rel = everything[:, :2] - c
            along, off = rel @ d, rel @ n
            span = (along > t0 + 0.1) & (along < t1 - 0.1)
            if inside is not None:
                sign = 1.0 if np.median((inside[:, :2] - c) @ n) >= 0 else -1.0
            else:
                sign = 1.0 if (off[span] > tol).sum() >= (off[span] < -tol).sum() else -1.0
            # a room wall has nothing behind it, furniture faces do
            behind = (span & (off * sign < -max(0.12, 3 * tol))).sum()
            if behind > max(4, 0.08 * len(part)):
                continue
            walls.append({"c": c, "n": n * sign, "p": sorted([c + d * t0, c + d * t1], key=tuple), "pts": seg})
    # merge repeats of one wall
    merged = []
    for w in sorted(walls, key=lambda w: -len(w["pts"])):
        for m in merged:
            d = np.array([-m["n"][1], m["n"][0]])
            if w["n"] @ m["n"] > 0.98 and abs((w["c"] - m["c"]) @ m["n"]) < max(0.1, 2 * tol):
                t = np.array([(p - m["c"]) @ d for p in (*m["p"], *w["p"])])
                gap = max(min((p - m["c"]) @ d for p in w["p"]) - max((p - m["c"]) @ d for p in m["p"]),
                          min((p - m["c"]) @ d for p in m["p"]) - max((p - m["c"]) @ d for p in w["p"]))
                if gap < 1.6:
                    m["p"] = [m["c"] + d * t.min(), m["c"] + d * t.max()]
                    m["pts"] = np.vstack([m["pts"], w["pts"]])
                    break
        else:
            merged.append(w)
    return merged


def _direction(w):
    """Along-wall direction whose left side points out of the room (local +y is outward)."""
    return np.array([-w["n"][1], w["n"][0]])


def snap_corners(walls, reach=0.6):
    """Move wall ends onto the corner where two walls meet. Marks which ends were confirmed."""
    for w in walls:
        d = _direction(w)
        w["t"] = sorted(float(p @ d) for p in w["p"])
        w["corner"] = [False, False]
    pairs = []
    for i, a in enumerate(walls):
        for j in range(i + 1, len(walls)):
            b = walls[j]
            m = np.stack([a["n"], b["n"]])
            if abs(np.linalg.det(m)) < 0.45:
                continue
            x = np.linalg.solve(m, [a["n"] @ a["c"], b["n"] @ b["c"]])
            ends, dist = [], 0.0
            for w in (a, b):
                t = float(x @ _direction(w))
                e = 0 if abs(t - w["t"][0]) < abs(t - w["t"][1]) else 1
                ends.append((w, e, t))
                dist = max(dist, abs(t - w["t"][e]))
            if dist < reach:
                pairs.append((dist, i, j, ends))
    for _, _, _, ends in sorted(pairs, key=lambda p: p[0]):
        if any(w["corner"][e] for w, e, _ in ends):
            continue
        for w, e, t in ends:
            w["t"][e] = t
            w["corner"][e] = True


def add_missing_walls(walls, floor_xy, angle):
    """Close sides of the room that were never seen, using the floor's extent. These are guesses."""
    R = geom.rot_z(angle)[:2, :2]
    ends = []
    for w in walls:
        base = w["n"] * (w["n"] @ w["c"])
        d = _direction(w)
        ends += [base + d * t for t in w["t"]]
    all_xy = np.vstack([floor_xy, ends]) @ R
    lo, hi = np.percentile(all_xy, 0.2, axis=0), np.percentile(all_xy, 99.8, axis=0)
    lo, hi = np.minimum(lo, (np.array(ends) @ R).min(0)), np.maximum(hi, (np.array(ends) @ R).max(0))
    new = []
    for axis, value, sign in ((0, lo[0], 1), (0, hi[0], -1), (1, lo[1], 1), (1, hi[1], -1)):
        n = R[:, axis] * sign
        if any(w["n"] @ n > 0.9 and abs((w["c"] @ R[:, axis]) - value) < 0.35 for w in walls):
            continue
        other = 1 - axis
        a, b = np.zeros(2), np.zeros(2)
        a[axis], a[other], b[axis], b[other] = value, lo[other], value, hi[other]
        a, b = R @ a, R @ b
        new.append({"c": (a + b) / 2, "n": n, "p": [a, b], "pts": None})
    return new


def _face(local, axis, side, extreme, noise, depth, height):
    """Position of one box face, found as a sheet of points near the outer edge, or None if not seen.
    Stray points beyond it (common in video and at depth edges) do not move it."""
    sign = 1 if side else -1
    v = local[:, axis] * sign
    edge = extreme * sign
    near = np.flatnonzero((v > edge - depth) & (v <= edge + 0.02))
    if len(near) < 8:
        return None
    step = max(0.01, noise)
    lo = edge - depth
    hist = np.bincount(((v[near] - lo) / step).astype(int), minlength=int((depth + 0.02) / step) + 2)
    win = np.convolve(hist, np.ones(3), "same")
    typical = float(np.median(win[win > 0]))
    other = [2] if axis < 2 else [0, 1]
    for i in range(len(win) - 1, -1, -1):
        if win[i] < max(12, 3 * typical, 0.35 * win.max()):
            continue
        while i > 0 and win[i - 1] > win[i]:
            i -= 1
        m = near[np.abs((v[near] - lo) / step - (i + 0.5)) <= 1.5]
        # a face has height (or, for a top, breadth); a line of points is just an edge
        span = np.percentile(local[m][:, other], 95, axis=0) - np.percentile(local[m][:, other], 5, axis=0)
        if span.min() > (max(0.08, 0.4 * height) if axis < 2 else 0.08):
            return float(np.median(v[m])) * sign
    return None


def fit_box(pts, walls, angle, noise, floor_tol):
    """One upright box around a cluster. Returns center, size, rot, seen faces and rms."""
    a = geom.box_angle(pts[:, :2])
    if abs((a - angle + 45) % 90 - 45) < 5:
        a = angle % 90
    R = geom.rot_z(a)
    local = pts @ R
    lo, hi = np.percentile(local, 0.5, axis=0), np.percentile(local, 99.5, axis=0)
    seen = np.zeros((3, 2), bool)
    bound = [lo.copy(), hi.copy()]
    # never look past the middle, or a thin box finds its other face
    depth = np.clip(0.45 * (hi - lo), 0.03, 0.2)
    for i in range(3):
        for s, side in enumerate(bound):
            f = _face(local, i, s, side[i], noise, depth[i], hi[2])
            if f is not None:
                seen[i, s] = True
                side[i] = f
    lo, hi = bound
    at_wall = np.zeros((2, 2), bool)
    stretched = 0.0
    for w in walls:
        if w["pts"] is None:
            continue
        nl = w["n"] @ R[:2, :2]
        i = int(np.abs(nl).argmax())
        if abs(nl[i]) < 0.98:
            continue
        s = 0 if nl[i] > 0 else 1     # the face that looks toward this wall
        value = (w["n"] @ w["c"]) / nl[i]
        side = lo if s == 0 else hi
        if seen[i, s]:
            continue                  # a face that was seen wins over the wall
        mid = (R[:2, :2] @ ((lo + hi)[:2] / 2)) @ _direction(w)
        if abs(side[i] - value) < max(0.07, 2 * noise + 0.04) and w["t"][0] - 0.1 < mid < w["t"][1] + 0.1:
            at_wall[i, s] = True
            stretched = max(stretched, abs(side[i] - value))
            side[i] = value
    if lo[2] < max(0.2, floor_tol * 2):
        lo[2] = 0.0
    size = np.maximum(hi - lo, 0.02)
    center = R @ ((lo + hi) / 2)
    q = local - (lo + hi) / 2
    d = np.abs(np.abs(q) - size / 2).min(1)
    rms = float(np.sqrt(np.mean(np.minimum(d, 0.12) ** 2)))
    # longer side on local x
    if size[1] > size[0]:
        size = size[[1, 0, 2]]
        a += 90
        seen, at_wall = seen[[1, 0, 2]], at_wall[[1, 0]]
    return center, size, (a + 90) % 180 - 90, seen, at_wall, rms, stretched


def _color(colors):
    return None if colors is None or not len(colors) else [round(float(v), 3) for v in np.median(colors, axis=0)]


def fit_room(points, normals=None, colors=None, up="z", inside=None, err_floor_cm=1.0, sparse=False,
             seed=0):
    """Points in meters. `up` is "z", "auto", one of x y -x -y -z, or a vector. `inside` are points known
    to be in the room (camera positions)."""
    rng = np.random.default_rng(seed)
    points = np.asarray(points, float)
    ok = np.isfinite(points).all(1)
    points = points[ok]
    normals = None if normals is None else geom.unit(np.asarray(normals, float)[ok])
    colors = None if colors is None else np.asarray(colors, float)[ok]
    if len(points) >= 50:
        keep = drop_stray(points, 0.25 if sparse else 0.1, 0.08 if sparse else 0.12)
        points = points[keep]
        normals = None if normals is None else normals[keep]
        colors = None if colors is None else colors[keep]
    if len(points) < 50:
        raise ValueError(f"too few points to fit a room ({len(points)})")
    origin = points.mean(0)
    points = points - origin
    inside = None if inside is None or not len(inside) else np.asarray(inside, float) - origin
    warnings = []

    work, size = _thin(points, 16000)
    spread = 0.0
    if normals is None:
        wn, sp = geom.estimate_normals(work, 16 if sparse else 12)
        spread = float(np.median(sp))
    else:
        pick = geom.voxel_index(points, size)
        work, wn = points[pick], normals[pick]

    if isinstance(up, str) and up == "auto":
        u = guess_up(work, wn, rng)
        warnings.append("up direction was guessed from the shape of the cloud")
    elif isinstance(up, str):
        u = np.eye(3)["xyz".index(up[-1])] * (-1 if up.startswith("-") else 1)
    else:
        u = geom.unit(up)
    u = refine_up(u, wn)
    R = geom.rotation_between(u, [0, 0, 1])
    points, work, wn = points @ R.T, work @ R.T, wn @ R.T
    normals = None if normals is None else normals @ R.T
    inside = None if inside is None else inside @ R.T

    floor, ceil = find_levels(work, wn)
    fz = points[np.abs(points[:, 2] - floor) < 0.06]
    if len(fz) > 100:
        n, d, _ = geom.fit_plane(fz)
        n, d = (n, d) if n[2] > 0 else (-n, -d)
        if n[2] > math.cos(math.radians(3)):   # take out any tilt the normals missed
            T = geom.rotation_between(n, [0, 0, 1])
            points, work, wn, R = points @ T.T, work @ T.T, wn @ T.T, T @ R
            normals = None if normals is None else normals @ T.T
            inside = None if inside is None else inside @ T.T
            floor, ceil = find_levels(work, wn)

    band = lambda h: points[np.abs(points[:, 2] - h) < 0.04]
    floor_pts = band(floor)
    floor = float(np.median(floor_pts[:, 2]))
    noise = float(1.48 * np.median(np.abs(floor_pts[:, 2] - floor)))
    floor_rms = float(np.sqrt(np.mean((floor_pts[:, 2] - floor) ** 2)))
    ceil_rms = None
    if ceil is not None:
        ceil_pts = band(ceil)
        ceil = float(np.median(ceil_pts[:, 2]))
        ceil_rms = float(np.sqrt(np.mean((ceil_pts[:, 2] - ceil) ** 2)))

    walls = find_walls(work, wn, floor, ceil, noise, inside, rng, sparse)
    # refine each wall on the full cloud
    tol = max(0.03, 2.5 * noise)
    for w in walls:
        d = _direction(w)
        t = sorted(float(p @ d) for p in w["p"])
        rel = points[:, :2] - w["c"]
        along = points[:, :2] @ d
        m = (np.abs(rel @ w["n"]) < tol) & (along > t[0]) & (along < t[1]) & (points[:, 2] > floor + 0.08) \
            & (points[:, 2] < (ceil - 0.05 if ceil is not None else np.inf))
        if m.sum() > 30:
            xy = points[m, :2]
            c = xy.mean(0)
            v = np.linalg.eigh((xy - c).T @ (xy - c))[1][:, 0]
            if abs(v @ w["n"]) > 0.99:
                w["c"], w["n"] = c, v * np.sign(v @ w["n"])
            w["rms"] = float(np.sqrt(np.mean(((xy - w["c"]) @ w["n"]) ** 2)))
            w["count"] = int(m.sum())
        else:
            xy = w["pts"][:, :2]
            w["rms"] = float(np.sqrt(np.mean(((xy - w["c"]) @ w["n"]) ** 2)))
            w["count"] = len(xy)
    snap_corners(walls)

    height = ceil - floor if ceil is not None else None
    if height is None:
        tops = [np.percentile(w["pts"][:, 2], 99.8) for w in walls]
        height = float(max(tops) if tops else np.percentile(points[:, 2], 99.5)) - floor
        if inside is not None:       # the room reaches over the camera at least
            height = max(height, float(inside[:, 2].max()) - floor + 0.3)
        warnings.append("no ceiling was seen: room height is a lower bound taken from the highest wall points")

    angle = 0.0
    if walls:
        long = max(walls, key=lambda w: w["t"][1] - w["t"][0])
        angle = math.degrees(math.atan2(long["n"][1], long["n"][0])) % 90
    if len(walls) >= 2:
        for g in add_missing_walls(walls, floor_pts[:, :2], angle):
            walls.append(g)
        real = [w for w in walls if w["pts"] is not None]
        guesses = [w for w in walls if w["pts"] is None]
        if guesses:
            warnings.append(f"{len(guesses)} wall(s) were never seen and are filled in as guesses")
            keep = [list(w["corner"]) for w in real]
            snap_corners(walls)
            for w, k in zip(real, keep):
                w["corner"] = k                       # a guess does not confirm a corner
    else:
        warnings.append("fewer than two walls were found")

    # everything that is not floor, ceiling or wall
    wall_tol = max(0.045, 3 * noise)
    z = points[:, 2]
    keep = z > floor + max(0.04, 3 * noise)
    if ceil is not None:
        keep &= z < ceil - 0.08
    for w in walls:
        if w["pts"] is None:
            continue
        along = points[:, :2] @ _direction(w)
        off = (points[:, :2] - w["c"]) @ w["n"]
        keep &= ~((off < wall_tol) & (along > w["t"][0] - 0.15) & (along < w["t"][1] + 0.15))
    corners = []
    for w in walls:
        base = w["n"] * (w["n"] @ w["c"])
        corners += [base + _direction(w) * t for t in w["t"]]
    if len(walls) >= 3:
        A = geom.rot_z(angle)[:2, :2]
        c2 = np.array(corners) @ A
        p2 = points[:, :2] @ A
        keep &= ((p2 > c2.min(0) - 0.05) & (p2 < c2.max(0) + 0.05)).all(1)
    clutter = points[keep]
    ccol = None if colors is None else colors[keep]

    boxes = []
    if len(clutter) >= 20:
        csize = 0.012
        while True:
            thin, thin_col = geom.voxel_down(clutter, csize, ccol)
            if len(thin) <= 16000:
                break
            csize *= max(1.15, math.sqrt(len(thin) / 16000))
        if normals is None:
            cn, sp = geom.estimate_normals(thin, 16 if sparse else 12)
            gap = float(np.median(sp)) * 0.6
        else:
            pick = geom.voxel_index(clutter, csize)
            thin, cn = clutter[pick], normals[keep][pick]
            thin_col = None if ccol is None else ccol[pick]
            gap = csize
        cell = min(0.3 if sparse else 0.15, max(0.07, 1.8 * gap, 1.6 * csize))
        label = geom.components(thin, cell)
        floor_local = thin - [0, 0, floor]
        for k in range(label.max() + 1):
            m = label == k
            if m.sum() < 25:
                continue
            ext = np.ptp(floor_local[m], axis=0)
            if max(ext) < 0.12 or (floor_local[m, 2].max() < 0.06):
                continue
            center, bsize, rot, seen, at_wall, rms, stretched = fit_box(floor_local[m], walls, angle, noise, wall_tol)
            if bsize[2] < 0.05 or (bsize[0] * bsize[1] < 0.01):
                continue
            if inside is not None:   # the camera cannot have been inside a thing
                q = (inside - [0, 0, floor] - center) @ geom.rot_z(rot)
                if (np.abs(q) < bsize / 2 - 0.05).all(1).any():
                    continue
            # a thin skin floating on a wall is wall noise or a picture, not a thing
            if bsize[1] < 0.1 and center[2] - bsize[2] / 2 > 0.2 and any(
                    abs((center[:2] - w["c"]) @ w["n"]) < 0.15 for w in walls):
                continue
            boxes.append((center, bsize, rot, seen, at_wall, rms, stretched, int(m.sum()),
                          None if thin_col is None else _color(thin_col[m])))

    # build the objects, floor at z = 0
    objects = []
    err = lambda rms: math.hypot(rms * 100, err_floor_cm)
    wall_color = None
    ring = sorted(walls, key=lambda w: math.atan2(*(w["c"] - np.mean(corners, 0))[::-1])) if walls else []
    for i, w in enumerate(ring, 1):
        d = _direction(w)
        t0, t1 = w["t"]
        mid = w["n"] * (w["n"] @ w["c"]) + d * (t0 + t1) / 2 - w["n"] * WALL_T / 2
        if w["pts"] is None:
            ev = place.evidence("guessed", "never seen: closes the room at the edge of the floor")
        else:
            if colors is not None:
                m = (np.abs((points[:, :2] - w["c"]) @ w["n"]) < tol) & (z > floor + 0.1) \
                    & (points[:, :2] @ d > t0) & (points[:, :2] @ d < t1)
                wall_color = _color(colors[m])
            if all(w["corner"]) and w["count"] >= (25 if sparse else 100):
                ev = place.evidence("measured", f"plane fit to {w['count']} points, both ends at corners; thickness assumed",
                                    err(w["rms"]))
            else:
                why = "one or both ends were not seen: length is a lower bound" if not all(w["corner"]) else "few points"
                ev = place.evidence("estimated", f"partial plane fit; {why}", err(max(w["rms"], 0.03)))
        objects.append(place.obj(f"Wall_{i}", "wall", [*mid, height / 2], [t1 - t0, WALL_T, height],
                                 math.degrees(math.atan2(d[1], d[0])), ev,
                                 color=wall_color if w["pts"] is not None else None))

    A = geom.rot_z(angle)[:2, :2]
    ext = (np.array(corners) if len(walls) >= 3 else floor_pts[:, :2]) @ A
    lo, hi = ext.min(0), ext.max(0)
    mid = A @ ((lo + hi) / 2)
    fcol = None if colors is None else _color(colors[np.abs(z - floor) < 0.03])
    objects.append(place.obj("Floor", "floor", [*mid, -SLAB_T / 2], [*(hi - lo), SLAB_T], angle,
                             place.evidence("measured", "plane fit to floor points; outline is the wall rectangle",
                                            err(floor_rms)), color=fcol))
    if ceil is not None:
        ev = place.evidence("measured", "plane fit to ceiling points", err(math.hypot(ceil_rms, floor_rms)))
        col = None if colors is None else _color(colors[np.abs(z - ceil) < 0.03])
    else:
        ev, col = place.evidence("guessed", "never seen: placed at the highest wall point"), None
    objects.append(place.obj("Ceiling", "ceiling", [*mid, height + SLAB_T / 2], [*(hi - lo), SLAB_T], angle, ev, color=col))

    boxes.sort(key=lambda b: -float(np.prod(b[1])))
    # video leaves few points on furniture: typical box error in the tests was up to 25 cm
    unseen = 0.25 if sparse else 0.08
    for i, (center, bsize, rot, seen, at_wall, rms, stretched, count, col) in enumerate(boxes, 1):
        bounded = seen[:2] | at_wall
        sides = int(seen[:2].sum())
        top = bool(seen[2, 1])
        # measured means every dimension ends on a face that was actually seen
        if top and sides == 4 and rms < max(0.03, 2 * noise):
            ev = place.evidence("measured", f"top and all 4 sides fitted to {count} points", err(rms))
        else:
            why = []
            if not top:
                why.append("top not seen")
            if at_wall.any():
                why.append("a side against a wall was not seen and is assumed to touch it")
            if not bounded.any(axis=1).all():
                why.append("depth seen from one side only, may be larger")
            elif sides < 4:
                why.append(f"only {sides} of 4 sides seen")
            if rms >= max(0.03, 2 * noise):
                why.append("irregular shape, the box only resembles it")
            ev = place.evidence("estimated", "; ".join(why),
                                err(max(rms, unseen if sides < 4 else 0.03, stretched)))
        objects.append(place.obj(f"Box_{i}", "box", center, bsize, rot, ev, color=col))

    # keep the input's x and y: only tilt it upright and drop the floor to zero
    offset = R @ origin
    for o in objects:
        o["center"][0] = round(o["center"][0] + float(offset[0]), 4)
        o["center"][1] = round(o["center"][1] + float(offset[1]), 4)
    M = np.eye(4)
    M[:3, :3] = R
    M[2, 3] = -(floor + offset[2])
    return {"objects": objects, "transform": M, "warnings": warnings, "height": float(height),
            "noise": noise, "walls": len([w for w in walls if w["pts"] is not None])}
