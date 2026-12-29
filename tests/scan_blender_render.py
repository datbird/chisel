"""Render a made-up textured room to PNG frames. Run inside Blender:

    blender -b --factory-startup -t 4 --python scan_blender_render.py -- spec.json outdir
"""
import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

sys.path.insert(0, str(Path(__file__).parent))
import scan_synth as synth  # noqa: E402


def noise(rng, h, w, cell):
    g = rng.random((h // cell + 2, w // cell + 2))
    y, x = np.arange(h) / cell, np.arange(w) / cell
    y0, x0 = y.astype(int), x.astype(int)
    fy, fx = (y - y0)[:, None], (x - x0)[None, :]
    a = g[y0][:, x0] * (1 - fx) + g[y0][:, x0 + 1] * fx
    b = g[y0 + 1][:, x0] * (1 - fx) + g[y0 + 1][:, x0 + 1] * fx
    return a * (1 - fy) + b * fy


def texture(rng, width, height, base, grain, tiles=None, patches=0, px=220):
    """An sRGB image of a surface `width` x `height` meters."""
    h, w = max(8, int(height * px)), max(8, int(width * px))
    n = sum(noise(rng, h, w, c) - 0.5 for c in (2, 6, 22, 90)) * grain
    img = np.clip(np.array(base) + n[..., None], 0, 1)
    for _ in range(patches):        # posters, switches, scuffs
        ph, pw = int(rng.uniform(0.15, 0.5) * px), int(rng.uniform(0.15, 0.6) * px)
        if ph >= h or pw >= w:
            continue
        y, x = rng.integers(h - ph), rng.integers(w - pw)
        art = sum(noise(rng, ph, pw, c) - 0.5 for c in (3, 9, 30))
        img[y:y + ph, x:x + pw] = np.clip(rng.random(3) + art[..., None] * 0.9, 0, 1)
    if tiles:
        t = int(tiles * px)
        shade = rng.uniform(-0.08, 0.08, (h // t + 1, w // t + 1))
        img = np.clip(img + shade[np.arange(h) // t][:, np.arange(w) // t][..., None], 0, 1)
        line = max(2, int(0.008 * px))
        img[(np.arange(h) % t) < line] = 0.12
        img[:, (np.arange(w) % t) < line] = 0.12
    return img


def material(name, img):
    h, w = img.shape[:2]
    im = bpy.data.images.new(name, w, h, alpha=True)
    im.pixels.foreach_set(np.dstack([img, np.ones((h, w))]).astype(np.float32).ravel())
    im.pack()
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    tex, emit, out = (nt.nodes.new(t) for t in ("ShaderNodeTexImage", "ShaderNodeEmission", "ShaderNodeOutputMaterial"))
    tex.image = im
    nt.links.new(tex.outputs["Color"], emit.inputs["Color"])
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return m


def quad(name, corners, mat):
    me = bpy.data.meshes.new(name)
    me.from_pydata([list(c) for c in corners], [], [[0, 1, 2, 3]])
    uv = me.uv_layers.new()
    for i, c in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))):
        uv.data[i].uv = c
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)


def surface(name, origin, u, v, rng, **kw):
    origin, u, v = np.array(origin, float), np.array(u, float), np.array(v, float)
    img = texture(rng, np.linalg.norm(u), np.linalg.norm(v), **kw)
    quad(name, [origin, origin + u, origin + u + v, origin + v], material(name, img))


def build(spec):
    rng = np.random.default_rng(spec.get("seed", 7))
    room = synth.Room(**spec["room"])
    w, d, h = room.w, room.d, room.h
    plain = spec.get("plain_walls", False)
    R, W = room.R, room.world
    X, Y, Z = R[:, 0] * w, R[:, 1] * d, np.array([0, 0, h])
    o = W([-w / 2, -d / 2, 0])
    surface("floor", o, X, Y, rng, base=(0.5, 0.42, 0.33), grain=0.35, tiles=0.6)
    surface("ceiling", o + Z, X, Y, rng, base=(0.82, 0.82, 0.8), grain=0.02 if plain else 0.14)
    for i, (start, u) in enumerate(((o, X), (o + X, Y), (o + X + Y, -X), (o + Y, -Y))):
        surface(f"wall{i}", start, u, Z, rng, base=rng.uniform(0.45, 0.75, 3), grain=0.015 if plain else 0.22,
                patches=1 if plain else 9)
    for k, (c, s, r) in enumerate(room.boxes):
        B = synth.Rz(r)
        ax = [B[:, 0] * s[0], B[:, 1] * s[1], np.array([0, 0, s[2]])]
        low = c - (ax[0] + ax[1] + ax[2]) / 2
        base = rng.uniform(0.25, 0.75, 3)
        surface(f"b{k}top", low + ax[2], ax[0], ax[1], rng, base=base, grain=0.45, patches=2)
        for j, (start, u) in enumerate(((low, ax[0]), (low + ax[0], ax[1]), (low + ax[0] + ax[1], -ax[0]),
                                        (low + ax[1], -ax[1]))):
            surface(f"b{k}s{j}", start, u, ax[2], rng, base=base, grain=0.45, patches=1)
    return room


def main():
    spec_path, out = sys.argv[sys.argv.index("--") + 1:][:2]
    spec = json.loads(Path(spec_path).read_text())
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob)
    room = build(spec)
    scene = bpy.context.scene
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam.data.lens, cam.data.sensor_width = spec.get("lens", 24), 36
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 6
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 1
    scene.render.threads_mode, scene.render.threads = "FIXED", 4
    scene.render.use_persistent_data = True
    scene.view_settings.view_transform = "Standard"
    scene.render.resolution_x, scene.render.resolution_y = spec.get("size", [960, 720])
    scene.render.image_settings.file_format = "PNG"
    poses = synth.walk(room, spec.get("frames", 90), loop=spec.get("loop", 0.6), sweep=spec.get("sweep", 1.0))
    for i, M in enumerate(poses):
        cam.matrix_world = Matrix(M.tolist())
        scene.render.filepath = str(Path(out) / f"{i:05d}.png")
        bpy.ops.render.render(write_still=True)


main()
