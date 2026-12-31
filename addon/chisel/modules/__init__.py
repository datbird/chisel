"""On-demand module spec registry and capability gate for Chisel v2."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..prefs import ChiselConfig

MODULE_SPECS: dict[str, str] = {
    "scene": (
        "Scene, modifiers & grounding (?scene):\n"
        "col(name) instance(name=) rename_batch(prefix,names=) purge_orphans()\n"
        "snap_ground(z=0) snap_surface(target,axis='-z') pin(pos,note)\n"
        "mod(type,name=,...,apply=False) apply_mod(name=) list_mods()\n"
        "measure(a,b) clearance(a,b) raycast(origin,dir) checkpoint(name) revert(name)\n"
        "ack(name,...) # accept a user edit before changing that object, ack() for all\n"
        "evidence('measured'|'estimated'|'guessed',reason,err_cm=) # how you know its size and place"
    ),
    "sculpt": (
        "Organic sculpting, brushes, deformers & 3D text (?sculpt, requires module_mesh_uv):\n"
        "tube(pts,r=[r0,r1,...],segs=24,smooth=2) loft(rings,cap=True,smooth=True)\n"
        "metaball([(x,y,z,r),...],res=.025) organic_join([s1,s2,...],voxel=.015,smooth=4)\n"
        "sculpt_push(pos,r,delta,mirror_x=False) sculpt_inflate(pos,r,amt,mirror_x=False)\n"
        "sculpt_smooth(pos,r,iters=3,mirror_x=False) conform(target,offset=.004)\n"
        "bend(angle,axis='z',toward=) taper(factor,axis='z') twist(angle,axis='z')\n"
        "displace(scale=8,strength=.01,detail=3) text('LABEL',size=.2,depth=.02,bevel=.002)"
    ),
    "parts": (
        "Many parts as one object, and plants (?parts):\n"
        "join(a,b,c,...) one object, nothing cut, every part keeps its material. Fast: use it instead of\n"
        "  a+b+c+... unless you need one closed skin (+ cuts, and takes minutes for dozens of parts)\n"
        "b = a | at(..) moves a. For another one: b = a | instance() | at(..)\n"
        "Ball | scatter(Tree,n=80,out=.01,vary=.25,z0=,z1=,align=False,seed=0) copies all around an object,\n"
        "  as one object: ornaments, bulbs, buttons\n"
        "plant('fir'|'leafy'|'grass',h=1.8,r=.5,full=1,color=,seed=0) whole plant on z=0 at the origin:\n"
        "  fir = Christmas tree with needles, leafy = houseplant, grass = blades. Then | at(x,y,z)"
    ),
    "details": (
        "Close-up character parts (?details, requires module_mesh_uv):\n"
        "eyelids(eye,open=.6,look=(0,-1,0),thick=.12,lower=.35) # fits a round eyeball\n"
        "necktie(pos,length=.45,width=.085,drape=Chest,swing=0) # pos = top of knot\n"
        "Check with capture(target='Eye*,Lid*'), it frames small parts up close"
    ),
    "mesh": (
        "Mesh repair, shading & retopo (?mesh, requires module_mesh_uv):\n"
        "mesh_check() mesh_repair(merge_dist=1e-5,fill_holes=True,fix_normals=True)\n"
        "shade_smooth(smooth=True,angle=35) remesh_voxel(voxel_size=.02) retopo_quad(faces=2000)"
    ),
    "uv": (
        "UV pipeline (?uv, requires module_mesh_uv):\n"
        "uv_seams(angle=60) uv_unwrap(angle=66,margin=.02) uv_pack(margin=.01)\n"
        "uv_texel_density(px_per_m=512,tex_size=1024)"
    ),
    "nodes": (
        "Nodes & PBR (?nodes, requires module_nodes):\n"
        "mat_proc(name,kind,color=,color2=,scale=12,bump=.2,rough=.5,metal=0,sss=0,coat=0,emission=0)\n"
        "  kinds: scales,leather,fabric,metal,concrete,tile,wood,glass,emissive,noise\n"
        "nodes_dump(target,kind='shader') node_patch(target,ops,kind='shader')\n"
        "ops: [('add',idname,name),('set',node,sock,val),('link',n1,s1,n2,s2),('unlink',n,s),('remove',name)]\n"
        "pbr_folder(name,folder) compositor_dump() compositor_patch(ops)"
    ),
    "render": (
        "Lighting, World & Render (?render, requires module_lighting_render):\n"
        "light_rig(preset='3point',energy=1.0,target=) light_add(type,pos,energy,color=,temp=,target=)\n"
        "world_hdri(path,rot_z=0,strength=1.0) world_sky(elevation=35,rot_z=0,strength=0.08,sun_disc=True) # includes sun\n"
        "render_setup(engine='eevee',samples=32,denoise=True,transparent=False,res=)\n"
        "look_dev(exposure=0,look='AgX - Medium High Contrast',bloom=0,fog=0,fog_color='#c8d8e8',dof_dist=0,fstop=2.8)"
    ),
    "rig": (
        "Rigging, weights, shape keys & animation (?rig, requires module_rig_anim):\n"
        "rig_add(preset='basic',height=1.7) pose_normalize(pose='a')\n"
        "weights_check() weights_normalize() weights_transfer(src)\n"
        "shapekey(name,value=0) keyframe(prop,frame,value=,interp='BEZIER')\n"
        "nla_push(name,start=1) cam_rig(pos,target,lens=50,dof=0,fstop=2.8)"
    ),
    "assets": (
        "Asset libraries (?assets, requires module_assets):\n"
        "asset_search(query,provider='local',limit=10)\n"
        "asset_import(path_or_url,provider='local',normalize=True)"
    ),
    "gen3d": (
        "Generative 3D bridge (?gen3d, requires module_gen3d):\n"
        "gen3d_submit(prompt,provider='local',image=,confirm_cost=0)\n"
        "gen3d_status(job_id) gen3d_import(job_id,retopo_faces=0)"
    ),
    "real": (
        "Real places from a scan or phone video (?real, requires module_real_place):\n"
        "place_solve(path,known='floor tile=0.6@x1,y1,x2,y2,frame',marks=,max_frames=) -> job id\n"
        "  path: .chiselcap, RoomPlan .json, video, .ply, or a mesh scan (.usdz .glb .obj)\n"
        "place_status(job) place_import(job|place.json|RoomPlan .usdz)\n"
        "capture(view='camera@<frame>',mode='compare') shows the video frame and the render together\n"
        "Then refine: fix what differs, keep evidence() honest, repeat. ?scan has the tools for detail"
    ),
    "scan": (
        "Every detail out of a solved scan (?scan, requires module_real_place, after place_import):\n"
        "LOOK. Each picture tells its name (v1, v2, ...). Give spots as plain pixels of that picture:\n"
        "capture(view='scan') 12 frames, view='scan#2'..'scan#4' more\n"
        "capture(view='scan@<frame>') one frame. Zoom: capture(view='scan@v3',target='x0,y0,x1,y1')\n"
        "capture(view='scan@Wall_1'|'scan@Floor'|'scan@Ceiling') the surface as one flat photo, ruler in meters\n"
        "capture(view='cloud@top'|'cloud@front'|'cloud@Wall_1',target='x0,y0,z0,x1,y1,z1' meters) LiDAR\n"
        "capture(view='camera@<frame>'|'camera@v3',mode='compare',target='x0,y0,x1,y1') video beside your model\n"
        "MEASURE:\n"
        "scan_point('v3',x,y) -> position. Zoom in first. Shiny, glass, thin or sharp edges: same spot in 2+\n"
        "  frames taken from different places, scan_point(('v3',x,y),('v5',x,y)); or on something built:\n"
        "  scan_point('v3',x,y,on=Wall_1 or a height). LiDAR pictures work too: scan_point('v7',x,y)\n"
        "scan_box('v3',x0,y0,x1,y1) -> [low,high] corners of the thing there\n"
        "scan_find((x,y,z) or object) best frames of a place, with its full-frame pixel: scan_point(410,x,y)\n"
        "BUILD: model the shape, then color it from the video:\n"
        "obj | scan_mat('wood',frame='v3',area=(x0,y0,x1,y1)) clean repeating texture at real size: detail is\n"
        "  generated, colors come from that part of the video (left out: from every frame that shows obj)\n"
        "  kinds: wood planks weave knit plush carpet leather plaster stone concrete metal paper\n"
        "  'copy' repeats the pattern inside area (stripes, prints): take a bit more than one full repeat. color='#..' or [dark,mid,light] sets it\n"
        "  yourself, grain='x', size=meters, rough=, bump=1. Use this for furniture, floors, cloth\n"
        "obj | scan_paint(frame=None,res=None) the video itself: for one-off looks (art, screens, clutter)\n"
        "  needs the object where it really is; keeps shadows and anything standing in front\n"
        "?parts has join() for objects of many parts, scatter() and plant() for trees and houseplants\n"
        "scan_cutout('v3',[(x,y),...],on=None,thick=.01,alpha=1) flat things: art, stockings, curtains, signs\n"
        "FIND EVERYTHING:\n"
        "scan_item('Bench',frame='v3',objects='Bench*',note='',skip='why') keep the list of what you see\n"
        "scan_check() things not built, views not looked at, LiDAR points with no object\n"
        "Steps: 1 all scan pages, walls, floor, ceiling. 2 scan_item() everything: furniture, trim and\n"
        "crown molding, alcoves and bumped-out walls, windows with blinds and curtains, doors, lights, vents,\n"
        "switches, art, plants, small things. 3 zoom, measure, build each as its own object with its hidden\n"
        "sides complete and a material that fits (look close: wood, woven, knit?), tag what is guessed. 4 compare from 2+ frames, fix. 5 scan_check() until nothing\n"
        "important is left. RoomPlan can be wrong (a TV as a window): trust the video."
    ),
    "memory": (
        "Macro & critique memory (?memory, requires module_macro_memory):\n"
        "memo_save(key,code,note='') memo_get(key) memo_list() memo_delete(key)"
    ),
    "concept": (
        "Concept art anchor (?concept): workflow_ref('front','front.png') sets art for a view\n"
        "(iso front right back left top camera). capture(view='front',mode='compare') shows art and\n"
        "model together. workflow_critic() passes the art to the critic."
    ),
    "workflow": (
        "Quality Factory (?workflow): Director/Builder/Critic loop.\n"
        "1. workflow_start(goal,style='stylized-realism',brief=[3+ artistic goals],items=[('hero','desc','Hero*')])\n"
        "2. Build per item (spawn workers if harness supports subagents; Director runs Chisel in col()).\n"
        "3. Hero gates: capture(mode='sheet4',overlay='clay',target=) + capture(view='right',overlay='sil',target=).\n"
        "4. workflow_critic(id) -> blind visual review -> workflow_review(id,scores,flaws,from_critic=True).\n"
        "5. Sculpt fixes until >=4/5, then final review + export.\n"
        "Ops: workflow_mode(m) workflow_item(id,st) workflow_status(); ?concept"
    ),
}


def require_flag(cfg: ChiselConfig, flag: str, feature: str) -> None:
    """Raise PermissionError when a gated module or feature toggle is disabled."""
    if not getattr(cfg, flag, False):
        raise PermissionError(
            f"{feature} is disabled ({flag}=False); enable it in Chisel preferences or --profile"
        )


_OP_TO_MODULE: dict[str, str] = {
    "col": "scene", "instance": "scene", "rename_batch": "scene", "purge_orphans": "scene",
    "snap_ground": "scene", "snap_surface": "scene", "pin": "scene",
    "mod": "scene", "apply_mod": "scene", "list_mods": "scene",
    "measure": "scene", "clearance": "scene", "raycast": "scene",
    "checkpoint": "scene", "revert": "scene", "ack": "scene", "evidence": "scene",
    "mesh_check": "mesh", "mesh_repair": "mesh", "remesh_voxel": "mesh", "retopo_quad": "mesh",
    "shade_smooth": "mesh",
    "loft": "sculpt", "metaball": "sculpt", "organic_join": "sculpt",
    "sculpt_push": "sculpt", "sculpt_inflate": "sculpt", "sculpt_smooth": "sculpt", "conform": "sculpt",
    "join": "parts", "scatter": "parts", "plant": "parts",
    "eyelids": "details", "necktie": "details",
    "bend": "sculpt", "taper": "sculpt", "twist": "sculpt", "displace": "sculpt", "text": "sculpt",
    "uv_seams": "uv", "uv_unwrap": "uv", "uv_pack": "uv", "uv_texel_density": "uv",
    "nodes_dump": "nodes", "node_patch": "nodes", "mat_proc": "nodes", "pbr_folder": "nodes",
    "compositor_dump": "nodes", "compositor_patch": "nodes",
    "light_rig": "render", "light_add": "render", "world_hdri": "render",
    "world_sky": "render", "render_setup": "render", "look_dev": "render",
    "rig_add": "rig", "pose_normalize": "rig", "weights_check": "rig",
    "weights_normalize": "rig", "weights_transfer": "rig", "shapekey": "rig",
    "keyframe": "rig", "nla_push": "rig", "cam_rig": "rig",
    "asset_search": "assets", "asset_import": "assets",
    "gen3d_submit": "gen3d", "gen3d_status": "gen3d", "gen3d_import": "gen3d",
    "memo_save": "memory", "memo_get": "memory", "memo_list": "memory", "memo_delete": "memory",
    "place_solve": "real", "place_status": "real", "place_import": "real",
    "scan_point": "scan", "scan_box": "scan", "scan_find": "scan", "scan_paint": "scan",
    "scan_cutout": "scan", "scan_mat": "scan", "scan_item": "scan", "scan_check": "scan",
    "workflow_mode": "workflow", "workflow_start": "workflow", "workflow_item": "workflow",
    "workflow_review": "workflow", "workflow_critic": "workflow", "workflow_status": "workflow",
    "workflow_ref": "concept",
}

_CORE_OPS = frozenset({
    "core", "spec", "box", "cyl", "cone", "sphere", "torus", "plane", "profile",
    "revolve", "tube", "bevel", "shell", "extrude", "inset", "subdivide", "smooth",
    "mirror", "array", "decimate", "at", "on", "align", "gap", "place", "rot",
    "scale", "mat", "parent", "hide", "delete", "edges", "faces",
})


def subspec_text(topic: str, cfg: ChiselConfig | None = None) -> str:
    """Return a compact sub-spec for ?<topic> or list enabled modules for ?modules."""
    key = topic.strip().lower().lstrip("?")
    if key in ("modules", "mods", "all", "list"):
        active = cfg.enabled_modules() if cfg is not None else ["scene"]
        lines = [f"enabled modules: {', '.join(active)}"]
        lines.append("call eval('?<module>') for ops: " + ", ".join(MODULE_SPECS.keys()))
        return "\n".join(lines)
    if key in MODULE_SPECS:
        return MODULE_SPECS[key]
    if key in _OP_TO_MODULE:
        return MODULE_SPECS[_OP_TO_MODULE[key]]
    if key in _CORE_OPS:
        sp = repo_spec_path()
        if sp.is_file():
            return sp.read_text(encoding="utf-8")
        return "Core op (call eval('?') for the full core Chisel spec)."
    known = ", ".join(sorted(MODULE_SPECS.keys()))
    raise ValueError(f"unknown spec topic '{topic}'; try ?modules or one of: {known}")


def repo_spec_path() -> Path:
    return Path(__file__).resolve().parents[1] / "spec.md"
