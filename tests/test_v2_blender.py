"""Headless Blender integration tests covering Chisel v2 Foundation and Phases 1 to 7."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ADDON_ROOT = REPO_ROOT / "addon"
if str(ADDON_ROOT) not in sys.path:
    sys.path.insert(0, str(ADDON_ROOT))

import bmesh
import bpy

from chisel.engine import Engine
from chisel.prefs import ChiselConfig
from chisel.vision import write_rgba_png


def _clear_scene() -> None:
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for col in list(bpy.data.collections):
        bpy.data.collections.remove(col)
    for pool in (
        bpy.data.meshes,
        bpy.data.materials,
        bpy.data.lights,
        bpy.data.cameras,
        bpy.data.armatures,
        bpy.data.images,
        bpy.data.node_groups,
        bpy.data.actions,
    ):
        for item in list(pool):
            if item.users == 0:
                pool.remove(item)


def _assert(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_phase1_efficiency_and_perception(tmp: Path) -> None:
    _clear_scene()
    cfg = ChiselConfig.for_profile("lean", approval_gate="off")
    eng = Engine(tmp / "p1", config=cfg)

    # Ping reports profile and toggles
    p = eng.ping()
    _assert(p["profile"] == "lean" and p["version"] == "0.3.2", f"bad ping: {p}")

    # Scratch variable _cutter does not survive into scene; boolean with pre-applied materials must not crash depsgraph
    res = eng.eval(
        "_cutter = cyl(.2, 2) | mat('CutMat', '#ff0000', .5, 0)\n"
        "block = box(1, 1, 1) | bevel(all, .02) | mat('BlockMat', '#224488', .3, .1) - _cutter\n"
    )
    _assert(res["ok"], f"scratch eval failed: {res}")
    _assert("_cutter" not in bpy.data.objects, "scratch var leaked into scene")
    _assert("block" in bpy.data.objects, "block missing")

    # dry_run validates and restores scene cleanly
    dry = eng.eval("ghost = box(.5, .5, .5) | at(2, 0, 0)", dry_run=True)
    _assert(dry["ok"] and dry["dry_run"], f"dry_run failed: {dry}")
    _assert("ghost" not in bpy.data.objects, "dry_run left ghost object behind")
    _assert(dry["summary"].startswith("dry-run ok"), f"bad dry summary: {dry['summary']}")

    # Inline measure, clearance, raycast
    res2 = eng.eval(
        "other = box(.5, .5, .5) | at(2, 0, 0)\n"
        "measure(block, other)\n"
        "clearance(block, other)\n"
        "raycast((0, -5, 0), (0, 1, 0))\n"
    )
    _assert(res2["ok"], f"measure eval failed: {res2}")
    notes_joined = "\n".join(res2["notes"])
    _assert("measure(" in notes_joined, f"missing measure note: {notes_joined}")
    _assert("clearance(" in notes_joined, f"missing clearance note: {notes_joined}")
    _assert("raycast" in notes_joined, f"missing raycast note: {notes_joined}")

    # inspect fields: basic, ascii, rna, handle paging
    basic = eng.inspect(fields="basic")
    _assert("tris" not in basic["objects"][0], f"basic should omit tris: {basic}")
    asc = eng.inspect(fields="ascii")
    _assert("ascii top" in asc["ascii"] and "legend:" in asc["ascii"], f"bad ascii: {asc}")
    rna = eng.inspect(fields="rna:Object", limit=10)
    _assert(rna["kind"] == "type" and len(rna["properties"]) > 0, f"bad rna: {rna}")

    paged = eng.inspect(limit=1)
    _assert(paged["count"] == 1 and "handle" in paged, f"missing handle: {paged}")
    page2 = eng.inspect(fields=f"handle:{paged['handle']}", limit=1, offset=1)
    _assert(page2["count"] == 1 and page2["objects"][0]["name"] != paged["objects"][0]["name"], f"bad handle page: {page2}")

    # Multi-view contact sheet + wireframe overlay capture
    cap4 = eng.capture(filename="sheet4.png", mode="sheet4", size=256)
    _assert(cap4["mode"] == "sheet4" and cap4["tiles"] == 4, f"bad sheet4: {cap4}")
    _assert((tmp / "p1" / "sheet4.png").is_file(), "sheet4 PNG missing")

    cap_w = eng.capture(filename="wire.png", view="iso", size=128, overlay="wireframe")
    _assert((tmp / "p1" / "wire.png").is_file(), "wire PNG missing")
    _assert(all(m.name != "_ChiselWireDiag" for m in bpy.data.objects["block"].modifiers), "wire diag mod leaked")

    # strict_manifold_gate toggle
    bad_open = eng.eval(
        "python(\"\"\"\n"
        "import bmesh, bpy\n"
        "bm = bmesh.new()\n"
        "bmesh.ops.create_cube(bm, size=1.0)\n"
        "bm.faces.ensure_lookup_table()\n"
        "bm.faces.remove(bm.faces[0])\n"
        "m = bpy.data.meshes.new('open_box')\n"
        "bm.to_mesh(m)\n"
        "bm.free()\n"
        "o = bpy.data.objects.new('open_box', m)\n"
        "bpy.context.scene.collection.objects.link(o)\n"
        "\"\"\")"
    )
    _assert(not bad_open["ok"], "python() should be blocked by default")


def test_phase2_safety_and_toggles(tmp: Path) -> None:
    _clear_scene()
    cfg = ChiselConfig.for_profile(
        "lean",
        approval_gate="destructive",
        scratch_collection_mode=True,
        allow_python=True,
        python_ast_sandbox=True,
        interrupt_on_user_edit=True,
    )
    eng = Engine(tmp / "p2", config=cfg)

    # Scratch collection sandbox routes new objects to _Chisel_Draft
    r1 = eng.eval("draft_box = box(1, 1, 1)")
    _assert(r1["ok"], f"draft_box failed: {r1}")
    _assert("_Chisel_Draft" in bpy.data.collections, "_Chisel_Draft missing")
    _assert("draft_box" in bpy.data.collections["_Chisel_Draft"].objects, "draft_box not in _Chisel_Draft")

    # Named checkpoint and revert (revert is destructive -> approval gate)
    r_cp = eng.eval("checkpoint('v1')\nsecond = box(.5, .5, .5) | at(2, 0, 0)")
    _assert(r_cp["ok"] and "second" in bpy.data.objects, f"checkpoint failed: {r_cp}")

    r_rev_blocked = eng.eval("revert('v1')")
    _assert(not r_rev_blocked["ok"] and r_rev_blocked["hint"]["code"] == "APPROVAL_REQUIRED", f"expected approval gate: {r_rev_blocked}")
    eng.approve()
    r_rev_ok = eng.eval("revert('v1')")
    _assert(r_rev_ok["ok"], f"revert after approve failed: {r_rev_ok}")
    _assert("second" not in bpy.data.objects and "draft_box" in bpy.data.objects, "revert did not restore v1")

    # Python AST sandbox blocks os import, allows math
    r_bad_py = eng.eval("python('import os')")
    _assert(not r_bad_py["ok"] and r_bad_py["hint"]["code"] == "PERMISSION_DENIED", f"sandbox failed: {r_bad_py}")
    r_ok_py = eng.eval("python('import math\\nresult = math.sqrt(9)')")
    _assert(r_ok_py["ok"], f"safe python failed: {r_ok_py}")

    # User-edit detection warns when external edit occurs
    bpy.data.objects["draft_box"].location.x += 5.0
    r_edit = eng.eval("third = box(.3, .3, .3) | at(-2, 0, 0)")
    _assert(r_edit["ok"], f"r_edit failed: {r_edit}")
    _assert(any("draft_box: moved 5 m" in w for w in r_edit["warnings"]), f"missing external edit warn: {r_edit['warnings']}")

    # approval_gate='all' returns structured APPROVAL_REQUIRED response without crashing
    eng.set_config(approval_gate="all")
    r_all_blk = eng.eval("gated = box(.2, .2, .2)")
    _assert(not r_all_blk["ok"] and r_all_blk["hint"]["code"] == "APPROVAL_REQUIRED", f"expected approval_gate=all block: {r_all_blk}")
    eng.approve()
    r_all_ok = eng.eval("gated = box(.2, .2, .2)")
    _assert(r_all_ok["ok"], f"approval_gate=all retry failed: {r_all_ok}")


def test_phase3_scene_and_modifiers(tmp: Path) -> None:
    _clear_scene()
    cfg = ChiselConfig.for_profile("studio", approval_gate="off")
    eng = Engine(tmp / "p3", config=cfg)

    # prefer_modifiers=True keeps live modifier on subdivide/mirror
    r1 = eng.eval(
        "floor = box(4, 4, .2) | at(z1=0)\n"
        "hero = box(1, 1, 1) | at(0, 0, 2) | subdivide(1) | col('HeroCol')\n"
        "hero_copy = hero | instance()\n"
        "hero | snap_surface(floor, '-z')\n"
        "hero | mod('BEVEL', name='EdgeBev', width=.05, segments=2)\n"
        "hero | list_mods()\n"
        "pin((0, 0, 1.2), 'check bevel')\n"
    )
    _assert(r1["ok"], f"phase3 failed: {r1}")
    hero_obj = bpy.data.objects["hero"]
    _assert(len(hero_obj.modifiers) >= 2, f"expected live modifiers: {[m.name for m in hero_obj.modifiers]}")
    # hero was dropped onto the floor after the copy was made, and the copy must stay where it was
    copy_z = [(bpy.data.objects["hero_copy"].matrix_world @ v.co).z for v in bpy.data.objects["hero_copy"].data.vertices]
    _assert(abs((min(copy_z) + max(copy_z)) / 2 - 2) < 1e-3, f"the copy moved with hero: {min(copy_z)}..{max(copy_z)}")
    _assert("HeroCol" in bpy.data.collections and "hero" in bpy.data.collections["HeroCol"].objects, "col failed")
    _assert("_Chisel_Pins" in bpy.data.collections, "pin collection missing")

    # Apply modifier explicitly
    r2 = eng.eval("hero | apply_mod('EdgeBev')")
    _assert(r2["ok"], f"apply_mod failed: {r2}")
    _assert("EdgeBev" not in hero_obj.modifiers, "EdgeBev still present after apply_mod")


def test_phase4_mesh_uv_and_export(tmp: Path) -> None:
    _clear_scene()
    # First confirm toggle OFF blocks mesh_check
    eng_lean = Engine(tmp / "p4_lean", config=ChiselConfig.for_profile("lean", approval_gate="off"))
    blocked = eng_lean.eval("b = box(1, 1, 1)\nb | mesh_check()")
    _assert(not blocked["ok"] and "module_mesh_uv=False" in blocked["error"], f"expected toggle block: {blocked}")

    # Now enable studio (module_mesh_uv=True)
    _clear_scene()
    eng = Engine(tmp / "p4", config=ChiselConfig.for_profile("studio", approval_gate="off"))
    r = eng.eval(
        "part = box(1, 1, 1) | at(z0=0)\n"
        "part | mesh_check()\n"
        "part | mesh_repair()\n"
        "vox = box(.5, .5, .5) | at(2, 0, .25) | remesh_voxel(0.1)\n"
        "part | uv_seams(60) | uv_unwrap(66, .02) | uv_pack(.01) | uv_texel_density(512, 1024)\n"
    )
    _assert(r["ok"], f"phase4 mesh/uv failed: {r}")
    _assert(len(bpy.data.objects["part"].data.uv_layers) >= 1, "UV layer missing")

    # Export with Godot GLB and 3D-print mm STL presets
    g_out = eng.export(str(tmp / "p4" / "part_godot.glb"), fmt="glb", preset="godot")
    _assert(g_out["bytes"] > 0 and g_out["preset"] == "godot", f"bad godot export: {g_out}")
    stl_out = eng.export(str(tmp / "p4" / "part_mm.stl"), fmt="stl", preset="print_mm")
    _assert(stl_out["bytes"] > 0 and stl_out["preset"] == "print_mm", f"bad stl export: {stl_out}")


def test_phase5_nodes_pbr_and_render(tmp: Path) -> None:
    _clear_scene()
    # Confirm compositor toggle OFF blocks compositor_dump even when module_nodes=True
    eng = Engine(tmp / "p5", config=ChiselConfig.for_profile("studio", approval_gate="off"))
    comp_blocked = eng.eval("compositor_dump()")
    _assert(not comp_blocked["ok"] and "allow_compositor_edits=False" in comp_blocked["error"], f"expected comp block: {comp_blocked}")

    # Create tiny temp PBR folder with PNG textures
    pbr_dir = tmp / "pbr_tex"
    pbr_dir.mkdir(parents=True, exist_ok=True)
    px = bytes([180, 120, 90, 255] * 4)
    write_rgba_png(pbr_dir / "wood_albedo.png", 2, 2, px)
    write_rgba_png(pbr_dir / "wood_roughness.png", 2, 2, px)
    write_rgba_png(pbr_dir / "wood_normal.png", 2, 2, px)

    r = eng.eval(
        f"crate = box(1, 1, 1) | at(z0=0)\n"
        f"crate | pbr_folder('WoodMat', '{pbr_dir.as_posix()}')\n"
        f"nodes_dump(crate, 'shader')\n"
        f"node_patch(crate, [('set', 'Principled BSDF', 'Metallic', 0.1)], 'shader')\n"
        f"light_rig('3point', 1.2, crate)\n"
        f"light_add('POINT', (2, 2, 3), 150, temp=3200)\n"
        f"world_sky(30, 45)\n"
        f"render_setup('cycles', samples=16, denoise=False, transparent=True, res=(320, 240))\n"
    )
    _assert(r["ok"], f"phase5 failed: {r}")
    _assert("WoodMat" in bpy.data.materials, "WoodMat missing")
    _assert(bpy.context.scene.render.film_transparent is True, "transparent film not set")
    _assert(bpy.context.scene.render.resolution_x == 320, "resolution not set")

    # Unlock compositor toggle and test compositor patch
    eng.set_config(allow_compositor_edits=True)
    rc = eng.eval("compositor_patch([('add', 'CompositorNodeGlare', 'MyGlare')])\ncompositor_dump()")
    _assert(rc["ok"], f"compositor patch failed: {rc}")


def test_phase6_rig_and_anim(tmp: Path) -> None:
    _clear_scene()
    eng = Engine(tmp / "p6", config=ChiselConfig.for_profile("full", approval_gate="off", allow_python=True))
    r = eng.eval(
        "char = box(.5, .3, 1.6) | at(z0=0)\n"
        "char2 = box(.5, .3, 1.6) | at(1.5, 0, 0) | subdivide(1)\n"
        "python(\"o=bpy.data.objects['char']\\ng=o.vertex_groups.new(name='spine')\\ng.add([v.index for v in o.data.vertices], 1.0, 'REPLACE')\")\n"
        "char2 | weights_transfer(char)\n"
        "rig_add('basic', 1.7, 'HeroRig')\n"
        "pose_normalize('HeroRig', 'a')\n"
        "char | weights_check()\n"
        "char | weights_normalize()\n"
        "char | shapekey('Smile', 0.5, (0, 0, .05))\n"
        "char | keyframe('location', 1, (0, 0, 0), 'LINEAR')\n"
        "char | keyframe('location', 20, (1, 0, 0), 'BEZIER')\n"
        "char | nla_push('WalkStrip', 1)\n"
        "cam_rig((3, -3, 1.5), char, lens=50, dof=4.0, fstop=2.8)\n"
    )
    _assert(r["ok"], f"phase6 failed: {r}")
    _assert("spine" in bpy.data.objects["char2"].vertex_groups, "weights_transfer failed")
    _assert("HeroRig" in bpy.data.objects and bpy.data.objects["HeroRig"].type == "ARMATURE", "armature missing")
    _assert(bpy.data.objects["char"].data.shape_keys is not None, "shape keys missing")
    _assert(bpy.context.scene.camera is not None, "camera rig missing")


def test_phase7_assets_gen3d_and_memory(tmp: Path) -> None:
    _clear_scene()
    # Export a local GLB asset first
    asset_dir = tmp / "local_assets"
    asset_dir.mkdir(parents=True, exist_ok=True)
    prep = Engine(tmp / "p7_prep", config=ChiselConfig.for_profile("lean", approval_gate="off"))
    prep.eval("prop = box(.4, .4, .8) | at(0, 0, 2)")
    glb_path = asset_dir / "crate_prop.glb"
    prep.export(str(glb_path), fmt="glb", preset="raw")

    _clear_scene()
    cfg = ChiselConfig.for_profile(
        "full",
        approval_gate="off",
        module_assets=True,
        asset_local_dirs=str(asset_dir),
        module_gen3d=True,
        gen3d_allow_paid_apis=False,
    )
    eng = Engine(tmp / "p7", config=cfg)

    # Local asset search and normalized import
    r_a = eng.eval(
        f"asset_search('crate', 'local')\n"
        f"asset_import('{glb_path.as_posix()}', 'local', True)\n"
    )
    _assert(r_a["ok"], f"asset import failed: {r_a}")
    _assert(any(o.type == "MESH" for o in bpy.context.scene.objects), "imported mesh missing")

    # Paid gen3d blocked when gen3d_allow_paid_apis=False
    r_g1 = eng.eval("gen3d_submit('a mug', 'meshy', confirm_cost=0.10)")
    _assert(not r_g1["ok"] and "gen3d_allow_paid_apis" in r_g1["error"], f"expected paid block: {r_g1}")

    # Enabling gen3d_allow_paid_apis STILL forces ApprovalRequiredError with cost
    eng.set_config(gen3d_allow_paid_apis=True)
    r_g2 = eng.eval("gen3d_submit('a mug', 'meshy', confirm_cost=0.20)")
    _assert(not r_g2["ok"] and r_g2["hint"]["code"] == "APPROVAL_REQUIRED", f"expected cost approval gate: {r_g2}")

    # Macro memory save, list, get, delete
    r_m = eng.eval(
        "memo_save('mug_recipe', 'cyl(.04, .09)', 'standard mug')\n"
        "memo_list()\n"
        "memo_get('mug_recipe')\n"
        "memo_delete('mug_recipe')\n"
    )
    _assert(r_m["ok"], f"memory ops failed: {r_m}")
    _assert(any("mug_recipe" in n for n in r_m["notes"]), f"missing memo note: {r_m['notes']}")


def test_online_access_setting(tmp: Path) -> None:
    from chisel.modules import assets, gen3d

    _assert(not bpy.app.online_access, "this test needs Blender's factory settings, which are offline")
    for call in (lambda: assets._http_get_json("https://example.invalid/x"),
                 lambda: gen3d._http_json("https://example.invalid/x")):
        try:
            call()
        except PermissionError as exc:
            _assert("Allow Online Access" in str(exc), f"unhelpful message: {exc}")
        else:
            raise AssertionError("went online while Blender is set to offline")
    try:
        gen3d._http_json("http://127.0.0.1:9/x", timeout=1)     # nothing listens there
    except RuntimeError as exc:
        _assert("worker request failed" in str(exc), f"a local worker must still be tried: {exc}")


def test_bvh_overlap_and_api_ergonomics(tmp: Path) -> None:
    _clear_scene()
    eng = Engine(tmp / "ergo", config=ChiselConfig.for_profile("full", approval_gate="off"))

    # 1. Bulb inside hollow shelled lamp shade: AABBs overlap, meshes do NOT.
    r1 = eng.eval(
        "Shade = cyl(0.20, 0.25) | at(z0=0.0) | shell(0.015, open=bottom)\n"
        "Bulb = sphere(0.05) | at(0, 0, 0.10)\n"
    )
    _assert(r1["ok"], f"shade+bulb failed: {r1}")
    _assert(not any("overlaps" in w for w in r1["warnings"]), f"false-positive shade/bulb overlap: {r1['warnings']}")

    # 2. Mug sitting flush inside a recessed coaster rim: coplanar contact, zero penetration.
    _clear_scene()
    r2 = eng.eval(
        "Coaster = (cyl(0.06, 0.02) | at(z0=0)) - (cyl(0.05, 0.015) | at(z0=0.008))\n"
        "Mug = cyl(0.04, 0.09) | at(z0=0.008)\n"
    )
    _assert(r2["ok"], f"coaster+mug failed: {r2}")
    _assert(not any("overlaps" in w for w in r2["warnings"]), f"false-positive coaster/mug overlap: {r2['warnings']}")

    # 3. Genuine penetration + small solid enclosed inside solid both still trigger overlap.
    _clear_scene()
    r3 = eng.eval(
        "Outer = box(1.0, 1.0, 1.0) | at(0, 0, 0.5)\n"
        "Inner = box(0.2, 0.2, 0.2) | at(0, 0, 0.5)\n"
        "Cross = box(0.5, 0.5, 0.5) | at(0.6, 0, 0.5)\n"
    )
    _assert(r3["ok"], f"real overlap scene failed: {r3}")
    _assert(any("Outer overlaps Inner" in w or "Inner overlaps Outer" in w for w in r3["warnings"]), r3["warnings"])
    _assert(any("Outer overlaps Cross" in w or "Cross overlaps Outer" in w for w in r3["warnings"]), r3["warnings"])

    # 4. Standalone col('Props'), light_add | at() | rot() | scale(), zero-arg mesh_check(), kind='world'
    _clear_scene()
    r4 = eng.eval(
        "col('Props')\n"
        "Crate = box(0.5, 0.5, 0.5) | bevel(edges, 0.02) | at(0.5, -0.25, z0=0) | col('Props')\n"
        "light_add('SUN', pos=(0, 0, 5), energy=3.0, name='KeySun')\n"
        "KeySun | at(1, 2, 6) | rot(x=45, z=30) | scale(2)\n"
        "mesh_check()\n"
        "mesh_check('Crate')\n"
        "node_patch('World', [('set', 'Background', 'Strength', 0.4)], kind='world')\n"
        "nodes_dump('World', kind='world')\n"
    )
    _assert(r4["ok"], f"ergonomics ops failed: {r4}")
    _assert("Props" in bpy.data.collections, "standalone col('Props') did not create collection")
    crate_obj = bpy.context.scene.objects.get("Crate")
    _assert(crate_obj is not None, "Crate missing")
    _assert(eng.inspect(limit=200)["count"] >= 1, "inspect(limit=200) failed")
    _assert("light_add" in eng.spec("light_add")["text"], "spec('light_add') alias failed")
    _assert("bevel" in eng.spec("mat")["text"], "spec('mat') core fallback failed")
    sun_obj = bpy.context.scene.objects.get("KeySun")
    _assert(sun_obj is not None and abs(sun_obj.location.x - 1.0) < 1e-4, f"KeySun move failed: {sun_obj}")
    _assert(abs(sun_obj.rotation_euler.x) > 0.1, f"KeySun rot failed: {sun_obj.rotation_euler}")
    _assert(any("mesh_check scene: 1/1 manifold" in n for n in r4["notes"]), r4["notes"])
    _assert(any("node_patch world:" in n for n in r4["notes"]), r4["notes"])

    # 5. Calibrated world_sky strength=0.08, sun_disc, auto-aimed SUN, sRGB hex -> linear, smooth shading
    _clear_scene()
    r5 = eng.eval(
        "world_sky(35, 20)\n"
        "light_add('SUN', pos=(10, -8, 12), energy=2.5, name='AimedSun')\n"
        "Orb = sphere(0.5) | mat('HexGrey', '#808080', 0.5, 0.0)\n"
        "Pillar = cyl(0.3, 1.0) | at(x=2) | mat('LinGrey', (0.5, 0.5, 0.5), 0.5, 0.0)\n"
        "FlatOrb = sphere(0.3) | at(x=-2) | shade_smooth(False)\n"
    )
    _assert(r5["ok"], f"lighting/color/smooth test failed: {r5}")
    bg_node = next(n for n in bpy.context.scene.world.node_tree.nodes if n.type == "BACKGROUND")
    _assert(abs(bg_node.inputs["Strength"].default_value - 0.08) < 1e-4, f"unexpected sky strength: {bg_node.inputs['Strength'].default_value}")
    aimed = bpy.context.scene.objects["AimedSun"]
    _assert(abs(aimed.rotation_euler.x) > 0.1 or abs(aimed.rotation_euler.y) > 0.1, f"SUN was not auto-aimed: {aimed.rotation_euler}")
    hex_bsdf = next(n for n in bpy.data.materials["HexGrey"].node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    lin_bsdf = next(n for n in bpy.data.materials["LinGrey"].node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    hex_r = hex_bsdf.inputs["Base Color"].default_value[0]
    lin_r = lin_bsdf.inputs["Base Color"].default_value[0]
    _assert(0.20 < hex_r < 0.23, f"expected sRGB #808080 -> linear ~0.216, got {hex_r}")
    _assert(abs(lin_r - 0.5) < 1e-4, f"expected linear tuple 0.5 unchanged, got {lin_r}")
    orb_polys = bpy.context.scene.objects["Orb"].data.polygons
    _assert(all(p.use_smooth for p in orb_polys), "sphere should default to smooth shading")
    pillar_polys = bpy.context.scene.objects["Pillar"].data.polygons
    _assert(any(p.use_smooth for p in pillar_polys) and any(not p.use_smooth for p in pillar_polys), "cyl should have smooth barrel + flat caps")
    flat_polys = bpy.context.scene.objects["FlatOrb"].data.polygons
    _assert(all(not p.use_smooth for p in flat_polys), "shade_smooth(False) should flatten all faces")

    # 6. Sculpting ops: variable-radius tube, loft, metaball, organic_join, deformers, text, mat_proc, look_dev, target+cycles capture
    _clear_scene()
    r6 = eng.eval(
        "Tail = tube([(0,0,0), (0,0.4,0.1), (0,0.9,0.05)], [0.14, 0.08, 0.02], segs=20, smooth=2) | mat_proc('GatorScales', 'scales', color='#3b6e3c', scale=14, bump=0.35)\n"
        "Coat = loft([[(-.2,-.15,0),(.2,-.15,0),(.2,.15,0),(-.2,.15,0)], [(-.14,-.1,.6),(.14,-.1,.6),(.14,.1,.6),(-.14,.1,.6)]]) | subdivide(2) | bend(18, 'z', toward='y') | taper(0.85, 'z') | twist(10, 'z') | displace(6, 0.008) | at(x=1.2) | mat_proc('TrenchFabric', 'fabric', color='#9c8362', rough=0.8)\n"
        "Head = metaball([(0,0,0.2,0.18), (0,0.22,0.18,0.13), (0,0.40,0.16,0.09)], res=0.03) | at(x=-1.2) | mat_proc('HeadLeather', 'leather', color='#4a3222')\n"
        "A = sphere(0.2) | at(x=2.4, z=0.2)\n"
        "B = sphere(0.16) | at(x=2.62, z=0.28)\n"
        "Merged = organic_join([A, B], voxel=0.025, smooth=3)\n"
        "Sign = text('PLATFORM 9', size=0.25, depth=0.03, bevel=0.003) | at(0, -1.0, 0.5) | mat_proc('SignGlow', 'emissive', color='#ffcc66', emission=5.0)\n"
        "world_sky(25, 40)\n"
        "cam_rig((0, -3.5, 1.0), (0, 0, 0.4), lens=50)\n"
        "look_dev(exposure=0.1, look='AgX - Medium High Contrast', bloom=0.2, fog=0.005, dof_dist=3.5, fstop=2.8)\n"
    )
    _assert(r6["ok"], f"sculpt/look_dev test failed: {r6}")
    for nm in ("Tail", "Coat", "Head", "Merged", "Sign"):
        _assert(nm in bpy.context.scene.objects, f"missing sculpt object {nm}")
    _assert("A" not in bpy.context.scene.objects and "B" not in bpy.context.scene.objects, "organic_join should consume inputs")
    cap_tgt = eng.capture(filename="sculpt_target.png", view="iso", size=256, engine="cycles", target="Tail")
    _assert((tmp / "ergo" / cap_tgt["file"]).is_file(), "target+cycles capture failed")


def test_clay_silhouette_brushes_and_quality_factory(tmp: Path) -> None:
    _clear_scene()
    cfg = ChiselConfig.for_profile("studio", approval_gate="off", workflow_mode="factory")
    eng = Engine(tmp / "factory", config=cfg)

    # 1. Factory export gate blocks export before workflow_start
    blocked = False
    try:
        eng.export(str(tmp / "factory" / "blocked.glb"), fmt="glb")
    except PermissionError as exc:
        blocked = "Quality Factory export gate blocked" in str(exc)
    _assert(blocked, "Factory mode should block export before workflow passes")

    # 2. Start Quality Factory with Creative Brief + build hero + backdrop
    r_start = eng.eval(
        "workflow_start(\n"
        "  'Sculpted hero bust',\n"
        "  style='stylized-realism',\n"
        "  brief=[\n"
        "    'Recessed eye sockets under sculpted brow ridge',\n"
        "    'Readable dynamic profile in solid black silhouette',\n"
        "  ],\n"
        "  items=[('hero', 'Hero bust', 'Hero*', True)],\n"
        "  min_score=4,\n"
        "  max_rounds=3,\n"
        ")\n"
        "HeroHead = sphere(0.25, segs=24, rings=16) | at(0, 0, 1.5) | mat('Green', '#3b6e3c', 0.5, 0.0)\n"
        "BgWall = box(4, 0.2, 3) | at(0, 2.0, 1.5) | mat('Wall', '#888888', 0.8, 0.0)\n"
        "light_add('SUN', pos=(4, -4, 6), energy=2.0, name='SceneSun')\n"
    )
    _assert(r_start["ok"], f"factory start/build failed: {r_start}")
    _assert(any("FACTORY STARTED" in n for n in r_start["notes"]), f"missing start note: {r_start['notes']}")

    # 3. Clay & Silhouette overlays isolate Hero*, render PNGs, and restore scene state cleanly
    orig_head_mats = [m.name for m in bpy.context.scene.objects["HeroHead"].data.materials]
    orig_world = bpy.context.scene.world
    cap_clay = eng.capture(filename="hero_clay.png", mode="sheet4", size=256, overlay="clay", target="Hero*")
    cap_sil = eng.capture(filename="hero_sil.png", view="right", size=256, overlay="silhouette", target="Hero*")
    _assert((tmp / "factory" / cap_clay["file"]).is_file(), "clay capture missing")
    _assert((tmp / "factory" / cap_sil["file"]).is_file(), "silhouette capture missing")
    _assert(
        [m.name for m in bpy.context.scene.objects["HeroHead"].data.materials] == orig_head_mats,
        "clay/silhouette did not restore HeroHead materials",
    )
    _assert(not bpy.context.scene.objects["BgWall"].hide_render, "BgWall stayed hidden after target isolation")
    _assert(not bpy.context.scene.objects["SceneSun"].hide_render, "SceneSun stayed hidden after clay overlay")
    _assert(bpy.context.scene.world == orig_world, "scene.world was not restored after clay/silhouette")

    # 4. Blind critic packet + local sculpt brushes (mirror_x=True) + conform() shrinkwrap + standalone mat_proc()
    r_crit = eng.eval("workflow_critic('hero')")
    _assert(r_crit["ok"] and any("BLIND_CRITIC_PACKET" in n for n in r_crit["notes"]), f"critic packet failed: {r_crit}")

    before_verts = [v.co.copy() for v in bpy.context.scene.objects["HeroHead"].data.vertices]
    r_sculpt = eng.eval(
        "HeroHead = HeroHead"
        " | sculpt_inflate((0.08, -0.22, 1.54), 0.08, -0.025, mirror_x=True)"
        " | sculpt_push((0.08, -0.22, 1.60), 0.08, (0, -0.03, 0.015), mirror_x=True)"
        " | sculpt_smooth((0.08, -0.22, 1.54), 0.09, iters=2, factor=0.5, mirror_x=True)\n"
        "HeroBand = torus(0.32, 0.015, axis='z') | at(0, 0, 1.5) | conform(HeroHead, 0.005)\n"
        "mat_proc('StandaloneScaleMat', 'scales', color='#3b6e3c', scale=20)\n"
        "HeroBand = HeroBand | mat_proc('ClothBand', 'fabric', color='#c2a376', scale=30)\n"
    )
    _assert(r_sculpt["ok"], f"local sculpt/conform/mat_proc failed: {r_sculpt}")
    after_verts = [v.co.copy() for v in bpy.context.scene.objects["HeroHead"].data.vertices]
    max_delta = max((a - b).length for a, b in zip(after_verts, before_verts))
    _assert(max_delta > 0.01, f"sculpt brushes did not deform HeroHead (max_delta={max_delta})")
    _assert("StandaloneScaleMat" in bpy.data.materials, "standalone mat_proc did not create named material")
    cloth_nodes = {n.type for n in bpy.data.materials["ClothBand"].node_tree.nodes}
    _assert("TEX_NOISE" in cloth_nodes and "TEX_WAVE" not in cloth_nodes, f"fabric should use noise not wave: {cloth_nodes}")

    # 5. Re-capture clay + silhouette after sculpt refinement, run critic, pass hero + final reviews (with visual evidence), then export succeeds
    eng.capture(filename="hero_clay2.png", mode="sheet4", size=256, overlay="clay", target="Hero*")
    eng.capture(filename="hero_sil2.png", view="right", size=256, overlay="sil", target="Hero*")
    r_crit2 = eng.eval("workflow_critic('hero')")
    _assert(r_crit2["ok"], f"hero critic2 failed: {r_crit2}")
    r_rev = eng.eval("workflow_review('hero', scores=[(0, 5, 'sculpted brow and eye sockets'), (1, 4, 'clean profile')], flaws=[], from_critic=True)")
    _assert(r_rev["ok"] and any("PASSED [hero" in n for n in r_rev["notes"]), f"hero review failed: {r_rev}")

    # Batching two workflow_review calls in one eval is blocked
    r_batch = eng.eval(
        "workflow_review('hero', scores=[(0, 4, 'ok')])\n"
        "workflow_review('final', scores=[(0, 4, 'ok')])\n"
    )
    _assert(not r_batch["ok"] and "batching multiple workflow_review" in r_batch["error"], f"expected batch block: {r_batch}")

    eng.capture(filename="final_shot.png", view="iso", size=256, overlay="none")
    eng.eval("workflow_critic('final')")
    r_fin = eng.eval("workflow_review('final', scores=[(0, 5, 'hero front face framed clearly'), (1, 4, 'clean light')], flaws=[], from_critic=True)")
    _assert(r_fin["ok"] and any("ALL GATES PASSED" in n for n in r_fin["notes"]), f"final review failed: {r_fin}")

    exp = eng.export(str(tmp / "factory" / "approved.glb"), fmt="glb")
    _assert(Path(exp["path"]).is_file(), "approved factory export failed")

    # 6. Toggling workflow_mode('off') allows direct export without gates
    r_off = eng.eval("workflow_mode('off')")
    _assert(r_off["ok"] and eng.config.workflow_mode == "off", f"workflow_mode('off') failed: {r_off}")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="chisel-v2-test-") as td:
        tmp = Path(td)
        for fn in (
            test_phase1_efficiency_and_perception,
            test_phase2_safety_and_toggles,
            test_phase3_scene_and_modifiers,
            test_phase4_mesh_uv_and_export,
            test_phase5_nodes_pbr_and_render,
            test_phase6_rig_and_anim,
            test_phase7_assets_gen3d_and_memory,
            test_online_access_setting,
            test_bvh_overlap_and_api_ergonomics,
            test_clay_silhouette_brushes_and_quality_factory,
        ):
            print(f"RUN {fn.__name__} ...", flush=True)
            fn(tmp)
            print(f"PASS {fn.__name__}", flush=True)
    print("ALL CHISEL V2 BLENDER TESTS PASSED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
