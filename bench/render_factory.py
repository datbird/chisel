"""Render every factory run the same way and measure its meshes. Run inside Blender:

blender -b --python bench/render_factory.py -- <tag folder>
"""

import json
import sys
from pathlib import Path

import bmesh
import bpy

root = Path(sys.argv[-1])
stats = {}
for path in sorted(root.glob("*/final.blend")):
    bpy.ops.wm.open_mainfile(filepath=str(path))
    scene = bpy.context.scene
    dg = bpy.context.evaluated_depsgraph_get()
    tris = objs = solid = 0
    for o in scene.objects:
        if o.type != "MESH" or o.hide_render:
            continue
        bm = bmesh.new()
        bm.from_object(o, dg)
        objs += 1
        tris += sum(len(f.verts) - 2 for f in bm.faces)
        solid += bool(bm.faces) and all(e.is_manifold for e in bm.edges)
        bm.free()
    stats[path.parent.name] = {
        "objects": objs, "manifold": solid, "triangles": tris,
        "materials": len({s.material.name for o in scene.objects for s in o.material_slots if s.material}),
        "camera": scene.camera.name if scene.camera else None,
    }
    if scene.camera is None:
        continue
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = True
    r = scene.render
    r.engine = "CYCLES"
    scene.cycles.device = "GPU"
    scene.cycles.samples = 96
    scene.cycles.use_denoising = True
    r.resolution_x, r.resolution_y, r.resolution_percentage = 1280, 720, 100
    r.image_settings.file_format = "PNG"
    r.filepath = str(root / f"{path.parent.name}.png")
    bpy.ops.render.render(write_still=True)
(root / "stats.json").write_text(json.dumps(stats, indent=2))
print("STATS", json.dumps(stats))
