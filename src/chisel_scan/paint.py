"""Color surfaces from the video: every spot takes the frames that saw it best."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .look import project

MAX_FRAMES = 28


def _score(scan, P, N, frames):
    """How well each frame shows each point: 0 when it does not. Pixels per meter, times facing."""
    ref = np.median([scan.cams[f]["sharp"] for f in frames]) or 1.0
    out = np.zeros((len(frames), len(P)), np.float32)
    for i, f in enumerate(frames):
        c = scan.cams[f]
        px, z = project(c, P)
        to = c["M"][:3, 3] - P
        facing = (to * N).sum(1) / np.maximum(np.linalg.norm(to, axis=1), 1e-6)
        ok = (z > 0.15) & (facing > 0.12) & (px > 0).all(1) & (px[:, 0] < c["w"]) & (px[:, 1] < c["h"])
        edge = np.minimum(px, [c["w"], c["h"]] - px).min(1) / (0.08 * c["w"])
        out[i] = np.where(ok, c["fx"] / np.maximum(z, 0.4) * facing * min(1.6, 0.15 + c["sharp"] / ref) ** 2
                          * np.clip(edge, 0.05, 1), 0)
    return out


def _visible(scan, f, P, hide):
    """False where the LiDAR saw something else in front of the point."""
    D, conf = scan.depth(f)
    c = scan.cams[f]
    px, z = project(c, P)
    i = (px[:, 1] * D.shape[0] / c["h"]).astype(int).clip(0, D.shape[0] - 1)
    j = (px[:, 0] * D.shape[1] / c["w"]).astype(int).clip(0, D.shape[1] - 1)
    d = D[i, j]
    room = np.where(conf[i, j] > 0, hide + 0.02 * z, hide + 0.25)
    return (d <= 0) | (d > z - room)


def choose(scan, P, N, hide, only=None):
    if only:
        return [scan.cam(f)["frame"] for f in only]
    frames = [f for f in (scan.depths or scan.frames.tolist()) if f in scan.vt]
    pick = np.linspace(0, len(P) - 1, min(len(P), 600)).astype(int)
    S = _score(scan, P[pick], N[pick], frames)
    if scan.depths:
        for i in np.argsort(-S.sum(1))[:120]:
            if S[i].any():
                S[i] *= _visible(scan, frames[i], P[pick], hide)
        S[np.argsort(-S.sum(1))[120:]] = 0
    best, taken = np.zeros(len(pick), np.float32), []
    while len(taken) < MAX_FRAMES:              # each next frame is the one that adds most
        gain = np.maximum(S - best, 0).sum(1)
        i = int(gain.argmax())
        if gain[i] <= 0.004 * max(1e-6, best.sum()):
            break
        taken.append(frames[i])
        best = np.maximum(best, S[i])
    return taken


def _look(scan, P, N, frames, pics, hide, only, back):
    """Score and color of every point in every frame."""
    S = _score(scan, P, -N if back else N, frames)
    C = np.zeros((len(frames), len(P), 3), np.float32)
    for i, f in enumerate(frames):
        m = np.nonzero(S[i] > 0)[0]
        if len(m) and f in scan.depths and not only:
            S[i, m] *= _visible(scan, f, P[m], hide)
            m = m[S[i, m] > 0]
        if len(m):
            C[i, m] = _bilinear(pics[f], project(scan.cams[f], P[m])[0], scan.cams[f])
    return S, C


def sample(scan, P, N, hide=0.08, only=None):
    """Colors 0 to 255 for world points with normals, and which points were seen at all."""
    P, N = np.asarray(P, np.float32), np.asarray(N, np.float32)
    frames = choose(scan, P, N, hide, only)
    if not frames:
        return np.zeros((len(P), 3), np.float32), np.zeros(len(P), bool)
    pics = scan.images(frames)
    pick = np.linspace(0, len(P) - 1, min(len(P), 6000)).astype(int)
    # when the caller chose the frame, take it from whichever side it sees
    back = bool(only) and not _score(scan, P[pick], N[pick], frames).any()
    S, C = _look(scan, P[pick], N[pick], frames, pics, hide, only, back)
    gains = _even(C, S)[:, None, :]
    col, seen = np.zeros((len(P), 3), np.float32), np.zeros(len(P), bool)

    def part(k):                                  # in pieces, so a big wall does not fill the memory
        S, C = _look(scan, P[k], N[k], frames, pics, hide, only, back)
        best = S.max(0)
        W = (S / np.maximum(best, 1e-9)) ** 10    # nearly the best frame alone, soft at the seams
        got = np.einsum("fp,fpc->pc", W, C * gains) / np.maximum(W.sum(0), 1e-9)[:, None]
        seen[k] = best > 0
        col[k] = np.clip(got, 0, 255) * (best > 0)[:, None]

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(part, [slice(i, i + 100_000) for i in range(0, len(P), 100_000)]))
    return col, seen


def _bilinear(im, px, c):
    h, w = im.shape[:2]
    x = (px[:, 0] * w / c["w"] - 0.5).clip(0, w - 1.001)
    y = (px[:, 1] * h / c["h"] - 0.5).clip(0, h - 1.001)
    i, j = y.astype(int), x.astype(int)
    a, b = (y - i)[:, None], (x - j)[:, None]
    return (im[i, j] * (1 - a) * (1 - b) + im[i, j + 1] * (1 - a) * b
            + im[i + 1, j] * a * (1 - b) + im[i + 1, j + 1] * a * b)


def _even(C, S):
    """Per-frame gains that make overlapping frames agree, as the phone changes exposure all the time."""
    c, on = C, (S > 0) & (C.max(2) < 250) & (C.min(2) > 5)
    g = np.ones((len(C), 3), np.float32)
    for _ in range(12):
        n = np.maximum(on.sum(0), 1)
        mean = (c * g[:, None] * on[..., None]).sum(0) / n[:, None]
        for f in range(len(C)):
            m = on[f] & (on.sum(0) > 1)
            if m.sum() > 20:
                g[f] = np.clip(np.median(mean[m] / np.maximum(c[f][m], 1), 0), 0.4, 2.5)
        g /= np.exp(np.log(g).mean(0))
    return g


def _raster(uv, w, h):
    """Texture pixels of each UV triangle: flat index, triangle, barycentric weights."""
    q = uv * [w, h] - 0.5
    idx, tri, bary = [], [], []
    for t, (a, b, c) in enumerate(q):
        det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if abs(det) < 1e-9:
            continue
        x0, y0 = np.floor(np.minimum(np.minimum(a, b), c)).astype(int) - 1
        x1, y1 = np.ceil(np.maximum(np.maximum(a, b), c)).astype(int) + 1
        X, Y = np.meshgrid(np.arange(max(0, x0), min(w, x1 + 1)), np.arange(max(0, y0), min(h, y1 + 1)))
        X, Y = X.ravel(), Y.ravel()
        u = ((X - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (Y - a[1])) / det
        v = ((b[0] - a[0]) * (Y - a[1]) - (X - a[0]) * (b[1] - a[1])) / det
        slack = 1.0 * max(np.abs(b - a).max(), np.abs(c - a).max()) / abs(det)      # one pixel past the edge
        m = (u >= -slack) & (v >= -slack) & (u + v <= 1 + slack)
        if m.any():
            idx.append(Y[m] * w + X[m])
            tri.append(np.full(m.sum(), t))
            bary.append(np.stack([1 - u - v, u, v], 1)[m])
    if not idx:
        raise ValueError("the object has no usable UV map")
    idx, tri, bary = np.concatenate(idx), np.concatenate(tri), np.vstack(bary)
    inside = bary.min(1)
    order = np.lexsort((-inside, idx))            # the triangle a pixel is really in wins over a neighbor's rim
    first = np.unique(idx[order], return_index=True)[1]
    keep = order[first]
    return idx[keep], tri[keep], bary[keep]


def fill(im, known):
    """Fill unknown pixels smoothly from the known ones around them."""
    if known.all() or not known.any():
        return im
    levels = [(im * known[..., None], known.astype(np.float32))]
    while min(levels[-1][1].shape) > 1:
        c, a = levels[-1]
        h, w = (a.shape[0] + 1) // 2 * 2, (a.shape[1] + 1) // 2 * 2
        c = np.pad(c, ((0, h - c.shape[0]), (0, w - c.shape[1]), (0, 0)))
        a = np.pad(a, ((0, h - a.shape[0]), (0, w - a.shape[1])))
        s = lambda x: x[::2, ::2] + x[1::2, ::2] + x[::2, 1::2] + x[1::2, 1::2]
        n = s(a)
        levels.append((s(c * a[..., None]) / np.maximum(n, 1e-6)[..., None], np.minimum(n, 1.0)))
    c = levels[-1][0]
    total = levels[-1][1][..., None]
    c = np.where(total > 0, c, (levels[-1][0] * total).sum((0, 1)) / max(total.sum(), 1e-6))
    for fine, a in reversed(levels[:-1]):
        up = np.repeat(np.repeat(c, 2, 0), 2, 1)[:a.shape[0], :a.shape[1]]
        c = fine * a[..., None] + up * (1 - a[..., None])
    return c


def mesh(scan, q):
    """Paint a mesh: q["mesh"] is an .npz with tri (n,3,3), normal (n,3) and uv (n,3,2) in the place's axes."""
    from PIL import Image
    with np.load(q["mesh"]) as z:
        tri, normal, uv = z["tri"].astype(float), z["normal"].astype(float), z["uv"].astype(float)
    w = h = int(q["res"])
    eyes = np.array([scan.cams[f]["M"][:3, 3] for f in (q.get("frames") or scan.frames[::10]) if f in scan.cams])
    if not q.get("frames"):                      # nobody ever looked at the far side, so do not search for it
        ahead = ((eyes[None] - tri[:, :1]) * normal[:, None]).sum(2).max(1) > 0
    else:
        ahead = np.ones(len(tri), bool)
    whole = float(np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum())
    if not ahead.any():
        raise ValueError("no video frame shows this object without something in front of it")
    part = float(np.linalg.norm(np.cross(tri[ahead, 1] - tri[ahead, 0], tri[ahead, 2] - tri[ahead, 0]), axis=1).sum())
    tri, normal, uv = tri[ahead], normal[ahead], uv[ahead]
    idx, t, b = _raster(uv, w, h)
    P = np.einsum("nk,nkc->nc", b, tri[t])
    col, seen = sample(scan, P, normal[t], q.get("hide", 0.08), q.get("frames"))
    if not seen.any():
        raise ValueError("no video frame shows this object without something in front of it")
    im, known = np.zeros((h * w, 3)), np.zeros(h * w, bool)
    im[idx], known[idx] = col, seen
    im = fill(im.reshape(h, w, 3), known.reshape(h, w))
    Image.fromarray(np.clip(im[::-1] + 0.5, 0, 255).astype(np.uint8)).save(q["dest"])
    return {"seen": round(float(seen.mean()) * part / max(whole, 1e-9), 3), "res": w}
