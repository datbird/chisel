"""Small geometry helpers. numpy only."""
import math

import numpy as np


def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def rot_z(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])


def rotation_between(a, b):
    """Smallest rotation taking direction a onto direction b."""
    a, b = unit(a), unit(b)
    v, c = np.cross(a, b), float(a @ b)
    if c < -0.999999:
        p = unit(np.cross(a, [1, 0, 0] if abs(a[0]) < 0.9 else [0, 1, 0]))
        return 2 * np.outer(p, p) - np.eye(3)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


def voxel_keys(points, size):
    """One int64 per point naming its voxel."""
    q = np.floor(np.asarray(points) / size).astype(np.int64) + (1 << 19)
    return (q[:, 0] << 40) | (q[:, 1] << 20) | q[:, 2]


def voxel_index(points, size):
    """Indices of one point per voxel."""
    return np.sort(np.unique(voxel_keys(points, size), return_index=True)[1])


def voxel_down(points, size, *extra):
    """Average the points (and any matching arrays) in each voxel."""
    _, inv, n = np.unique(voxel_keys(points, size), return_inverse=True, return_counts=True)
    out = []
    for a in (points, *extra):
        if a is None:
            out.append(None)
            continue
        s = np.stack([np.bincount(inv, weights=a[:, i], minlength=len(n)) for i in range(a.shape[1])], 1)
        out.append(s / n[:, None])
    return out


def estimate_normals(points, k=12, chunk=1000):
    """Normals from the k nearest neighbors (brute force, keep under ~30k points). Sign is arbitrary."""
    p = np.asarray(points, float)
    p = p - p.mean(0)
    f = p.astype(np.float32)
    sq = (f * f).sum(1)
    k = min(k, len(p))
    normals, spread = np.zeros_like(p), np.zeros(len(p))
    for i in range(0, len(p), chunk):
        d = sq[i:i + chunk, None] + sq[None, :] - 2 * f[i:i + chunk] @ f.T
        nb = np.argpartition(d, k - 1, axis=1)[:, :k]
        q = p[nb]
        q = q - q.mean(1, keepdims=True)
        _, v = np.linalg.eigh(np.einsum("nki,nkj->nij", q, q))
        normals[i:i + chunk] = v[:, :, 0]
        spread[i:i + chunk] = np.sqrt(np.maximum(np.take_along_axis(d, nb, 1).max(1), 0))
    return normals, spread


def fit_plane(points):
    """Least squares plane n.x = d. Returns n, d, rms."""
    c = points.mean(0)
    q = points - c
    w, v = np.linalg.eigh(q.T @ q)
    n = v[:, 0]
    return n, float(n @ c), float(math.sqrt(max(w[0], 0) / len(points)))


def box_angle(xy):
    """Angle in degrees, 0 to 90, at which most points lie along the sides of a rectangle. Unlike the
    tightest rectangle, a few stray points do not turn it."""
    if len(xy) > 1500:
        xy = xy[np.linspace(0, len(xy) - 1, 1500).astype(int)]

    def score(deg):
        r = np.radians(deg)
        c, s = np.cos(r), np.sin(r)
        total = 0.0
        for v in (np.outer(xy[:, 0], c) + np.outer(xy[:, 1], s), np.outer(xy[:, 1], c) - np.outer(xy[:, 0], s)):
            lo, hi = np.percentile(v, [1.5, 98.5], axis=0)
            total = total + 1 / np.maximum(np.minimum(np.abs(v - lo), np.abs(hi - v)), 0.015)
        return total.sum(0)

    coarse = np.arange(0, 90, 1.0)
    best = coarse[int(score(coarse).argmax())]
    fine = best + np.arange(-1, 1.01, 0.1)
    return float(fine[int(score(fine).argmax())] % 90)


def components(points, cell):
    """Label points by 26-connected occupied voxels."""
    q = np.floor(points / cell).astype(np.int64)
    cells, inv = np.unique(q, axis=0, return_inverse=True)
    index = {tuple(c): i for i, c in enumerate(cells.tolist())}
    steps = [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if i or j or k]
    label = [-1] * len(cells)
    n = 0
    for start, c in enumerate(index):
        if label[index[c]] >= 0:
            continue
        label[index[c]] = n
        stack = [c]
        while stack:
            x, y, z = stack.pop()
            for i, j, k in steps:
                t = index.get((x + i, y + j, z + k))
                if t is not None and label[t] < 0:
                    label[t] = n
                    stack.append((x + i, y + j, z + k))
        n += 1
    return np.array(label)[inv]


def box_hit(origin, dirs, boxes):
    """First hit of rays against upright boxes [(center, size, rot_z)]. Returns distance and box index."""
    dirs = np.atleast_2d(dirs)
    origin = np.broadcast_to(origin, dirs.shape)
    best, which = np.full(len(dirs), np.inf), np.full(len(dirs), -1)
    for i, (c, s, r) in enumerate(boxes):
        R = rot_z(r)
        o, d = (origin - c) @ R, dirs @ R
        d = np.where(np.abs(d) < 1e-9, 1e-9, d)
        h = np.asarray(s) / 2
        a, b = (-h - o) / d, (h - o) / d
        near, far = np.minimum(a, b).max(1), np.maximum(a, b).min(1)
        hit = (far >= near) & (near > 1e-4) & (near < best)
        best[hit], which[hit] = near[hit], i
    return best, which
