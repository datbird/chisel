"""Read point clouds and meshes (.ply .obj .npz) and write .ply. numpy only."""
import numpy as np

_TYPES = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2", "int16": "i2",
          "ushort": "u2", "uint16": "u2", "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
          "float": "f4", "float32": "f4", "double": "f8", "float64": "f8"}


def sample_mesh(verts, tris, colors=None, count=150000):
    """Points spread over triangles by area, with face normals."""
    a, b, c = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    cross = np.cross(b - a, c - a)
    area = np.linalg.norm(cross, axis=1)
    keep = area > 0
    a, b, c, cross, area, tris = a[keep], b[keep], c[keep], cross[keep], area[keep], tris[keep]
    if not len(tris):
        raise ValueError("mesh has no usable faces")
    rng = np.random.default_rng(0)
    i = rng.choice(len(area), count, p=area / area.sum())
    r1, r2 = np.sqrt(rng.random(count)), rng.random(count)
    w = np.stack([1 - r1, r1 * (1 - r2), r1 * r2], 1)
    pts = w[:, :1] * a[i] + w[:, 1:2] * b[i] + w[:, 2:] * c[i]
    col = None if colors is None else (colors[tris[i]] * w[:, :, None]).sum(1)
    return pts, cross[i] / area[i, None], col


def _fan(faces):
    return np.array([(f[0], f[k], f[k + 1]) for f in faces for k in range(1, len(f) - 1)], int)


def read_ply(path):
    with open(path, "rb") as fh:
        if fh.readline().strip() != b"ply":
            raise ValueError(f"{path} is not a PLY file")
        fmt, elements = None, []
        while True:
            line = fh.readline()
            if not line:
                raise ValueError("PLY header never ends")
            w = line.decode("ascii", "replace").split()
            if not w:
                continue
            if w[0] == "format":
                fmt = w[1]
            elif w[0] == "element":
                elements.append((w[1], int(w[2]), []))
            elif w[0] == "property":
                elements[-1][2].append((w[-1], w[1:-1]))
            elif w[0] == "end_header":
                break
        data = {}
        order = {"binary_little_endian": "<", "binary_big_endian": ">", "ascii": "="}[fmt]
        lines = iter(fh.read().split(b"\n")) if fmt == "ascii" else None
        for name, n, props in elements:
            lists = any(t[0] == "list" for _, t in props)
            if fmt == "ascii":
                rows = [next(lines).split() for _ in range(n)]
                if lists:
                    data[name] = [[int(v) for v in r[1:1 + int(r[0])]] for r in rows]
                else:
                    arr = np.array(rows, float).reshape(n, len(props))
                    data[name] = {p: arr[:, i] for i, (p, _) in enumerate(props)}
            elif not lists:
                dt = np.dtype([(p, order + _TYPES[t[0]]) for p, t in props])
                data[name] = np.frombuffer(fh.read(dt.itemsize * n), dt, n)
            else:
                faces = []
                for _ in range(n):
                    first = None
                    for _name, t in props:
                        if t[0] != "list":
                            fh.read(np.dtype(_TYPES[t[0]]).itemsize)
                            continue
                        head, item = np.dtype(order + _TYPES[t[1]]), np.dtype(order + _TYPES[t[2]])
                        cnt = int(np.frombuffer(fh.read(head.itemsize), head)[0])
                        values = np.frombuffer(fh.read(item.itemsize * cnt), item)
                        first = values.astype(int).tolist() if first is None else first
                    faces.append(first)
                data[name] = faces
    v = data.get("vertex")
    if v is None:
        raise ValueError("PLY has no vertices")
    names = [p for p, _ in next(e for e in elements if e[0] == "vertex")[2]]
    col3 = lambda keys: np.stack([np.asarray(v[k], float) for k in keys], 1)
    pts = col3("xyz")
    normals = col3(("nx", "ny", "nz")) if "nx" in names else None
    colors = None
    if "red" in names:
        colors = col3(("red", "green", "blue"))
        if colors.max() > 1.5:
            colors = colors / 255.0
    if data.get("face"):
        return sample_mesh(pts, _fan(data["face"]), colors)
    return pts, normals, colors


def read_obj(path):
    verts, cols, faces = [], [], []
    with open(path, errors="replace") as fh:
        for line in fh:
            w = line.split()
            if not w:
                continue
            if w[0] == "v":
                verts.append([float(x) for x in w[1:4]])
                if len(w) >= 7:
                    cols.append([float(x) for x in w[4:7]])
            elif w[0] == "f":
                idx = [int(x.split("/")[0]) for x in w[1:]]
                faces.append([i - 1 if i > 0 else len(verts) + i for i in idx])
    if not verts:
        raise ValueError(f"{path} has no vertices")
    v = np.array(verts)
    c = np.array(cols) if len(cols) == len(verts) else None
    if faces:
        return sample_mesh(v, _fan(faces), c)
    return v, None, c


def read_npz(path):
    z = np.load(path, allow_pickle=False)
    if "points" not in z:
        raise ValueError("npz needs a 'points' array")
    colors = z["colors"].astype(float) if "colors" in z else None
    if colors is not None and colors.max() > 1.5:
        colors = colors / 255.0
    return z["points"].astype(float), z["normals"].astype(float) if "normals" in z else None, colors


def read(path):
    """points, normals or None, colors (0..1) or None."""
    ext = str(path).rsplit(".", 1)[-1].lower()
    pts, normals, colors = {"ply": read_ply, "obj": read_obj, "npz": read_npz}[ext](path)
    ok = np.isfinite(pts).all(1)
    return pts[ok], None if normals is None else normals[ok], None if colors is None else colors[ok]


def write_ply(path, points, colors=None):
    fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    if colors is not None:
        fields += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
    a = np.zeros(len(points), np.dtype(fields))
    for i, k in enumerate("xyz"):
        a[k] = points[:, i]
    if colors is not None:
        for i, k in enumerate(("red", "green", "blue")):
            a[k] = np.clip(colors[:, i] * 255, 0, 255)
    head = ["ply", "format binary_little_endian 1.0", f"element vertex {len(points)}"]
    head += [f"property {'uchar' if t == 'u1' else 'float'} {n}" for n, t in fields] + ["end_header", ""]
    with open(path, "wb") as fh:
        fh.write("\n".join(head).encode())
        fh.write(a.tobytes())
