# Chisel Development Log

## 2026-12-02 - Repo Init & Phase 0 Start
- Target machine: Windows 11 PC (Blender 5.3.0, local `127.0.0.1` loopback).
- Confirmed Forma (`wrong-nebula/forma`) switched to GPL-3.0-or-later on 2026-12-02; Phase 0 uses clean-room task definitions and a clean-room Blender-native verifier.

## 2026-12-03 - Phase 0 Baseline Complete
- Ran all 12 clean-room tasks on the Windows PC (Blender 5.3.0) across `frugal-blender-mcp` (4 tools) and `blender-lab-mcp` (26 tools, raw `bpy`) using Claude Sonnet 5.5 and Gemini Flash (`gemini-4-carbon-medium`), up to 3 attempts per task (stopping on first pass).
- Saved full results in `bench/results/baseline.json`.
- Caught and fixed one brittle linear-wall solid probe in `bench/tasks/pedestal_bowl.json` (`[0.625, 0.0, 0.95]`) that rejected valid curved bowls.

### Summary Table

| Baseline | Model | Pass@1 | Pass@3 | Attempt 1 Mean Total Tokens | Attempt 1 Mean Output Tokens | All Attempts Total Tokens | Total Time | Cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `blender-lab` | Sonnet 5.5 | 12/12 (100%) | 12/12 (100%) | 33,724 | 1,817 | 404,686 | 147.8s | $0.64 |
| `frugal` | Sonnet 5.5 | 12/12 (100%) | 12/12 (100%) | 30,650 | 2,225 | 367,803 | 204.7s | $0.66 |
| `blender-lab` | Gemini Flash | 9/12 (75.0%) | 10/12 (83.3%) | 224,511 | 12,773 | 3,400,715 | 3,482s | - |
| `frugal` | Gemini Flash | 8/12 (66.7%) | 10/12 (83.3%) | 261,968 | 13,307 | 4,493,689 | 4,168s | - |

### Key Findings
- `frugal` did not deliver meaningful efficiency gains over raw `bpy`: on Sonnet it used 9% fewer total tokens but 22% more output tokens and slightly higher cost ($0.66 vs $0.64); on Flash it scored lower Pass@1 (8/12 vs 9/12) and burned 32% more total tokens across attempts (4.49M vs 3.40M).
- Both baselines failed `subdiv_mug` and `pedestal_bowl` on Flash (0/3 attempts, spiraling into 24k-token thinking loops trying to write curved `bmesh` code).
- Sonnet's fixed Claude Code session prompt accounts for ~16k-20k tokens per run; Phase 5 should report both full-session tokens and modeling-delta / output tokens alongside Pass@1.

## 2026-12-03 - Phase 1 Skeleton Complete
- Built `addon/chisel/` Blender 4.2+ extension (`blender_manifest.toml`, MIT-credited `transport.py`, safe recursive-descent `lang/parse.py`, `engine.py`, sidebar panel, and `headless_host.py`).
- Built `src/chisel_mcp/` thin stdio relay (`pyproject.toml`, MIT-credited `client.py` + `server.py`, `headless.py` auto-start, 4 tools + `chisel://spec`).
- Measured token budgets: tool definitions + instructions = 836 chars (~262 tokens < 400); `spec/spec.md` = 1,000 chars (~313 tokens < 400).
- Verified 33/33 unit tests on Linux and Windows, headless Blender 5.3.0 integration test (`eval`, `inspect`, `export`, `capture`), and end-to-end stdio MCP auto-start with clean Blender exit.
- Added `.github/workflows/ci.yml` for Blender 4.2 and 5.3 headless tests.

## 2026-12-03 - Phases 2, 3, and 4 Complete
- Phase 2 (`addon/chisel/lang/runtime.py`, `ops.py`, `eval.py`): implemented bmesh primitives (`box`, `cyl`, `cone`, `sphere`, `torus`, `plane`, `profile`, watertight `revolve`, Chaikin-smoothed `tube`), mesh ops (`bevel`, `shell` with `open=`/`floor=`, `extrude`, `inset`, `subdivide`, `smooth`, `mirror`, `array`, `decimate`, `mat`, `parent`, `hide`, `delete`, gated `python`), and EXACT/FLOAT/FAST booleans with operand consumption and template caching.
- Phase 3 (`addon/chisel/lang/select.py`, `place.py`): implemented strict edge/face selectors (`vertical`, `horizontal`, `top`, `bottom`, `sides`, `top_rim`, `bottom_rim`, `outer_rim`, `corners`, `faces()`, `edges()`) and world-baked placement (`at`, `on`, `align`, `gap`, `place` with XY inset, `rot`, `scale`).
- Phase 4 (`addon/chisel/check.py`, `rollback.py`, `summary.py`): implemented deep pre-batch `SceneSnapshot` rollback, solid manifold gate (sheets exempt), strict interior AABB overlap warnings, live `undo_push`, and plain-text `eval` summaries (`eval("?")` returns `spec/spec.md`).
- Fixed headless Linux `capture()` timeout in Blender 5.3.0 CI by rendering directly with fast CPU Cycles (8 samples, no denoising, 2 bounces) on Linux background runs.
- Verified: 35/35 unit tests (tool schema ~271 tokens, uncontaminated `spec/spec.md` ~370 tokens), 10-object summary ~121 tokens (< 150), all 3 Blender test suites passing on Windows Blender 5.3.0 (including 12/12 benchmark shapes passing `bench/verify.py` in 1 to 7 lines each).
- Wired `chisel` baseline and extra model tiers (`haiku`, `hydrogen`) into `bench/run.py` for Phase 5.

## 2026-12-03 - Phase 5 Benchmark Complete (Go/Stop Gate)
- Fixed headless Linux Cycles detection (`bpy.types.RenderEngine.__subclasses__()`) and tightened `spec/spec.md` to 385 `tiktoken` tokens (`< 400`); GitHub Actions CI green on `unit`, `blender 4.2.3`, and `blender 5.3.0` (`6954411`).
- Ran all 12 tasks on the Windows PC (Blender 5.3.0) with `chisel` across Claude Sonnet 5.5, Claude Haiku (3rd model tier, compared head-to-head against `blender-lab`), and Gemini Flash (`gemini-4-carbon-medium`).
- Saved merged results in `bench/results/chisel.json`.

### Head-to-Head Comparison (12 tasks on the Windows PC, Blender 5.3.0)

| Model | Server | Pass@1 | Pass@3 | A1 Mean Total Tokens | A1 Mean Output Tokens | All Attempts Total Tokens | All Attempts Output Tokens | Total Time | Cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Sonnet 5.5 | `chisel` | 12/12 (100%) | 12/12 (100%) | 27,058 | 1,094 | 324,695 | 13,130 | 121.5s | $0.510 |
| Sonnet 5.5 | `frugal` | 12/12 (100%) | 12/12 (100%) | 30,650 | 2,225 | 367,803 | 26,698 | 204.7s | $0.657 |
| Sonnet 5.5 | `blender-lab` | 12/12 (100%) | 12/12 (100%) | 33,724 | 1,817 | 404,686 | 21,803 | 147.8s | $0.636 |
| Claude Haiku | `chisel` | 12/12 (100%) | 12/12 (100%) | 38,950 | 2,348 | 467,400 | 28,179 | 170.3s | $0.039 |
| Claude Haiku | `blender-lab` | 12/12 (100%) | 12/12 (100%) | 114,933 | 7,400 | 1,379,196 | 88,801 | 426.7s | $0.092 |
| Gemini Flash | `chisel` | 10/12 (83.3%) | 11/12 (91.7%) | 254,304 | 9,999 | 4,533,823 | 156,515 | 3,651.5s | - |
| Gemini Flash | `blender-lab` | 9/12 (75.0%) | 10/12 (83.3%) | 224,511 | 12,773 | 3,400,715 | 193,341 | 3,482.1s | - |
| Gemini Flash | `frugal` | 8/12 (66.7%) | 10/12 (83.3%) | 261,968 | 13,307 | 4,493,689 | 229,806 | 4,168.3s | - |

### Gate Analysis
- **Pass@1 gate (equal or higher than raw `bpy`):** PASS on all 3 models (Sonnet 12/12, Haiku 12/12, Flash 10/12 Pass@1 and 11/12 Pass@3 vs 9/12 and 10/12 on `blender-lab`; Chisel solved `pedestal_bowl` on Attempt 1 where both baselines failed 0/3).
- **3x total-token gate:** HIT on Claude Haiku (2.95x total tokens, 3.15x output tokens, 2.50x faster, 2.35x cheaper; >4.6x fewer modeling tokens excluding Claude Code's ~18k fixed prompt). MISSED on Sonnet 5.5 (1.25x total, 1.66x output, bounded by ~18k fixed Claude Code prompt per cold-start session) and Gemini Flash (1.24x fewer output tokens, but 1.33x higher total tokens due to `agy` lazy MCP discovery wasting 2-3 turns on `import bpy` first and `subdiv_mug` burning 1.82M tokens across 3 failed attempts).

## 2026-12-03 - Chisel v2 Modular Architecture (Branch `v2`, v0.2.0)
- Built Foundation (`prefs.py`, `compat.py`, `modules/__init__.py`) with `lean` / `studio` / `full` profiles, Blender `AddonPreferences`, N-panel toggle/approval/presence UI, and zero-token-tax on-demand `?module` sub-specs (base 4-tool MCP schema stays <400 tokens).
- Phase 1 efficiency & perception (`vision.py`, `engine.py`, `lang/gbnf.py`, `src/chisel_mcp/`): multi-view/frame-strip contact sheets (`sheet4`, `sheet6`, `frames`), diagnostic overlays (`wireframe`, `xray`, `clip`, `labels`), field-filtered `inspect()`, ASCII spatial projections, live `rna:` introspection, handle paging, `_` scratch variables, inline `measure`/`clearance`/`raycast`, `dry_run`, structured `{code, line, fix}` errors, `--gbnf` grammar export, crash-log tailing, and `CHISEL_HEADLESS=1`.
- Phase 2 reliability & safety (`safety.py`, `compat.py`, `transport.py`): `temp_override` + active mode/selection/shading preservation, Blender 4.2/5.x API shims, render-aware queue, named `checkpoint`/`revert`, `_Chisel_Draft` scratch collection sandbox, N-panel `approval_gate` (`off`/`destructive`/`all`), user-edit detection, AST-sandboxed `python()`, and single-turn undo toggle.
- Phase 3 to 7 toggleable capability modules (`addon/chisel/modules/`):
  - `scene_ops.py`: collections, linked instancing, batch rename, orphan purge, BVHTree `snap_ground`/`snap_surface`, 3D review pins, and non-destructive modifier stack (`mod`/`apply_mod`/`list_mods` + `prefer_modifiers`).
  - `mesh_uv.py` & `export_presets.py`: mesh diagnostics/repair, voxel/quad retopo, UV seams/unwrap/pack/texel density (`module_mesh_uv`), and `unity`/`unreal`/`godot`/`print_mm` export presets with preflight checks.
  - `nodes.py` & `render.py`: compact shader/geometry/compositor node serialization & socket-validated patching, automatic PBR folder wiring (`sRGB`/`Non-Color`), studio lighting rigs, Kelvin lights, HDRI/sky worlds, and render presets (`module_nodes`, `allow_compositor_edits`, `module_lighting_render`).
  - `rig_anim.py`: basic/Rigify armature setup, A/T-pose normalization, weight diagnostics/normalization/transfer, shape keys, Blender 4.2/5.x keyframes, NLA push, and camera rigs (`module_rig_anim`).
  - `assets.py`, `gen3d.py`, `memory.py`: offline-first local & remote asset libraries with per-provider toggles and normalized import, isolated-worker / cost-gated async generative 3D bridge, and local JSON macro memory (all external/paid bridges OFF by default).

## 2026-12-29 - User edits, evidence tags, safe overwrite
- User-edit detection (`records.py`, `edits.py`) replaces `scene_fingerprint()`. It names each change ("chair: moved 0.3 m, material Oak to Walnut") for transforms, mesh, sculpting, UVs, materials and their nodes, modifiers, weights, shape keys, keys, constraints, parents, collections, lights, cameras and curves.
- Edited objects are locked. A batch that changes one, by any route including `python()` or a shared material, rolls back. `ack('name')` unlocks it, but only after the edit was reported. Toggles: `interrupt_on_user_edit`, `lock_user_edits`.
- Rollback now also restores modifier settings, materials, lights, cameras, curves and actions. Before, a failed batch could leave those changed.
- Chisel's own version of each object is stored in the .blend (`chisel_baseline`), so edits made in another session are seen too.
- Exporting over a .blend that the user changed (`merge.py`) keeps their file as `name.user-<time>.blend`, then carries their edits into the new one. On a clash the user's version wins and the export says so. Limit: vertex weights over 20,000 vertices are compared by group name only.
- `evidence('measured'|'estimated'|'guessed', reason, err_cm=)` tags objects. `measured` needs a real reason and an error. Every export writes `name.evidence.md`, and flags objects changed after tagging.
- `scripts/test.sh` runs all suites on all local Blenders at once (about 25 s).

## 2026-12-29 - Packaging (Phase 6, version 0.3.0)
- The wheel now ships the add-on and the language spec, so `pip install` alone gives a working headless setup. The spec moved to `addon/chisel/spec.md`, because an installed add-on could not find it before.
- `scripts/build.sh` makes the add-on zip and the wheel. `scripts/check_install.py` drives an installed copy over stdio. CI runs it on both Blenders.
- Added a Claude Code skill (`integrations/claude`) and an Antigravity rule (`integrations/agy`).

## 2026-12-29 - Close-up details and concept art anchor
- `eyelids(eye, open=)` wraps a round eyeball with upper and lower lids: almond opening, rolled rim, crease. `necktie(pos, drape=Chest)` makes a knot, dimple and tapered blade in one solid that follows the chest.
- `workflow_ref('front', 'front.png')` anchors a view to concept art. `capture(view='front', mode='compare')` puts the art and the model together, and the blind critic gets the art too. Chisel does not generate the art.
- `capture()` now frames small objects. Before, anything under about 25 cm was rendered tiny, so close-up reviews of eyes and ties saw almost nothing.

## 2026-12-29 - Six-model Quality Factory benchmark ("Alligator Late for His Train")
All six models passed their own gates and exported a GLB and a .blend. Same prompt, all at once on one Windows PC. Renders side by side: `bench/results/factory-2026-12-29.jpg` (opus, fable / sonnet, neon / carbon, hydrogen).

| Model | Minutes | Output tokens | Total tokens | Cost | Manifold objects | Triangles |
| --- | --- | --- | --- | --- | --- | --- |
| opus | 18 | 123k | 6.9M | $6.03 | 252/252 | 666k |
| fable | 24 | 126k | 10.7M | $11.56 | 195/196 | 276k |
| sonnet | 9 | 67k | 3.9M | $1.67 | 165/165 | 518k |
| neon | 17 | 88k | 7.4M | - | 99/99 | 195k |
| carbon | 42 | 197k | 18.5M | - | 171/171 | 250k |
| hydrogen | 6 | 46k | 4.5M | - | 151/151 | 56k |

- No outside critic scored them. Each model judged its own captures, so "passed" is not a ranking.
- Runs over 10 minutes (all but sonnet and hydrogen) hit the bug below and could lose their scene partway. Their time, tokens and cost are too high to compare fairly.
- Every model named the same gap: no UVs, so procedural materials do not reach Godot. Added to the pending list.
- **Bug found and fixed:** background Blender quit 10 minutes after it started, even in the middle of work, and the next call opened an empty scene without a word. It now lives as long as `chisel-mcp` does. If Blender ever dies, the next call says the scene is gone.
- **Bug found and fixed:** with newer `mcp` versions agents saw "Error executing tool export" without the reason.

## 2026-12-29 - Chisel Capture iPhone app (`ios/ChiselCapture`)
- Room (RoomPlan), Object (Object Capture) and Video (ARKit) modes. Writes one `.chiselcap` package and shares it by Files or AirDrop. No network use.
- 28 unit tests and 8 UI tests pass in the simulator with a simulated camera. The device build compiles. Never run on a real iPhone.
- Object mode carries no video, poses or depth, because Apple's Object Capture does not share its session.

## 2026-12-29 - Baked materials for game exports
- GLB exports with the `godot`, `unity` and `unreal` presets bake procedural materials to textures (`addon/chisel/bake.py`) in a hidden Blender, on a copy of the file. `raw` exports and FBX do not bake.
- All objects are joined into one mesh for the bake, with their own texture coordinates stored on the points. Baking them one by one took 9.5 minutes on a 151-object scene.
- Checked by rendering the scene and the re-imported GLB from the same camera: mean color error 0.2%, roughness 0.4%. The benchmark's sonnet scene (12 materials) bakes in 91 seconds to a 25 MB file.
- If a bake fails, the export still writes the plain GLB and says the materials were not baked.

## 2026-12-29 - Real places, end to end
- `chisel-scan` (`src/chisel_scan`, extra `[scan]`) turns a `.chiselcap`, RoomPlan JSON, point cloud, mesh scan or phone video into `place.json`. Accuracy and limits are in `docs/scan.md`.
- `place_solve`, `place_status` and `place_import` (`?real`) run it from Blender and build walls with clean openings, furniture boxes and the phone's camera path. `capture(view='camera@N', mode='compare')` shows the video frame and the render together, lit from the camera when the room has no light.
- `scripts/check_place.py` runs synthetic captures through the whole chain: RoomPlan 6 s, LiDAR depth 18 s, mesh scan, all walls within 5 cm. The packages the iPhone app makes in the simulator solve too.
- LiDAR scans are tagged `measured`, as the plan asked. When no depth data confirms the scan, the reason says the error is Apple's typical one and not checked.
- Every scan so far is synthetic. Nothing real has been through it.

## 2026-12-30 - 0.3.1: first real room
- A real iPhone LiDAR capture was solved. RoomPlan's floor outline stops at the walls, so in an open-plan room the floor and ceiling missed the part without walls. They now cover the whole scanned floor.
- Asset and 3D generation calls respect Blender's Allow Online Access setting. A worker on the same computer still works offline. The background Blender runs in online mode, because factory settings are offline.

## 2026-12-31 - 0.3.2: detail from a scan
- A solved place now keeps the whole scan (video, every camera position, depth, a colored LiDAR cloud) in `scan/`. Before, an agent could see only the few frames the solver had picked, at small size.
- New `?scan` tools. Look: any frame with zoom, a wall, floor or ceiling as one flat photo with a ruler, LiDAR views, exact compare on any frame. Every picture has a name, and spots are given as its pixels. Measure: `scan_point`, `scan_box`, `scan_find`. Build: `scan_paint` colors an object from the video, `scan_mat` generates clean textures (wood, planks, weave, knit, plush, carpet, leather, plaster, stone, concrete, metal, paper) in the colors of the video, or repeats a pattern from it. `scan_cutout` cuts out flat things. Find everything: `scan_item`, `scan_check`.
- Solved rooms are turned so the longest wall runs along x or y (`turned` in the place file). The ceiling goes where the depth saw it, not at RoomPlan's wall tops.
- **Bug found and fixed:** copies made with `instance()` shared one mesh, so moving or changing one moved them all.
- **Bug found and fixed:** the clay, silhouette and x-ray previews forgot which part of an object had which material, so an object with several materials came back in one color and was then reported as edited by the user.
- `join` puts many parts together as one object without cutting, `scatter` spreads small things over a surface, `plant` grows a fir, a houseplant or grass (`?parts`). An agent had tried to unite 67 branches with exact booleans and hit the 3 minute limit.
- Proof: a fresh Sonnet with only the Chisel tools and a solved iPhone scan built 181 separate objects of the TV wall, window wall and ceiling in about 20 minutes, with no hints.
- Overlap warnings only name objects the batch changed.
