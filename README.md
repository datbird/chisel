# Chisel

Chisel lets an AI agent model in Blender with short, checked programs instead of long Python scripts. It has two parts: a Blender add-on, and `chisel-mcp`, a small MCP server with four tools (`eval`, `inspect`, `capture`, `export`).

    mug = revolve([(0,0),(.04,0),(.04,.1),(0,.1)]) | shell(.004, open=top) | mat('Glaze','#3366aa',.2)

Every batch is checked for broken geometry. If one line fails, the whole batch rolls back.

## Install

You need Blender 4.2 or newer and Python 3.11 or newer.

1. Install the server:

       pip install chisel-mcp

2. Add it to your agent. For Claude Code:

       claude mcp add chisel -- chisel-mcp --profile studio

   For another MCP client, run the command `chisel-mcp` with the arguments `--profile studio`.

That is enough for headless work: `chisel-mcp` starts its own Blender in the background. If it cannot find Blender, set `CHISEL_BLENDER_EXE` to the program's path.

Chisel goes online only for asset libraries or 3D generation that you turn on. In your own Blender window it also needs Preferences > System > Allow Online Access.

To work live in your own Blender window, also install the add-on:

1. In Blender, open Edit > Preferences > Get Extensions, open the menu at the top right, and choose Install from Disk. Pick `chisel-0.3.2.zip` from the [releases page](https://github.com/datbird/chisel/releases).
2. In the 3D view press N, open the Chisel tab, and click Start Bridge.

Optional: copy `integrations/claude/chisel` to `~/.claude/skills/` for Claude Code, or add `integrations/agy/chisel.md` to your Antigravity rules.

## Profiles

`--profile` picks how much is switched on. The tool list stays under 400 tokens in all of them. Agents read more only when they ask, with `eval('?modules')`.

| Profile | Adds |
| --- | --- |
| `lean` (default) | Modeling language, checks, rollback, previews |
| `studio` | Modifiers, mesh repair, UVs, materials, lights, real places |
| `full` | Rigging, animation, saved macros |

`python()`, compositor edits, asset downloads and paid 3D services are off in every profile. Turn them on in the add-on preferences.

## Your edits are safe

- When you change an object by hand, Chisel tells the agent what changed ("chair: moved 0.3 m, material Oak to Walnut") and locks the object. The agent must acknowledge the edit before it can touch it.
- When Chisel saves over a `.blend` you changed, it keeps your file as `name.user-<time>.blend` and carries your edits into the new one. If both sides changed the same thing, yours wins and the export says so.

## Evidence

Objects can carry a tag that says how their size and place are known: `measured`, `estimated` or `guessed`, with a reason and an error in cm. Exports write the tags to `name.evidence.md`, and flag objects that changed after they were tagged.

## Game exports

Game engines cannot read Blender's procedural materials. When you export a GLB with the `godot`, `unity` or `unreal` preset, Chisel bakes them to textures: color, roughness, metal, normals, glow and transparency. It works on a copy in a second, hidden Blender, so your open file does not change. A big scene takes one to three minutes.

Very large surfaces come out coarse, and the export names them. Only materials built on one Principled BSDF can be baked. The add-on preferences turn baking off or change the largest texture (2048 pixels).

## Real places

Chisel rebuilds a real room as clean, editable boxes from a LiDAR scan, a phone video, or a package from the Chisel iPhone app (`ios/ChiselCapture`). It needs the solver:

    pip install 'chisel-mcp[scan]'    # also needs ffmpeg

The scan stays with the room, so an agent can go back to it for detail: zoom into any frame, see a wall as one flat photo with a ruler, measure a spot, color an object from the video, give it a clean wood, cloth or leather texture in the colors the video shows, and list what is not built yet (`eval('?scan')`).

See `docs/scan.md` for use and accuracy, and `docs/capture-format.md` for the file formats. A LiDAR scan is far better than video, which gives walls well and furniture only roughly. Trees, terrain, water, glass and crowds fit badly. A video with nothing of known size in it gives only relative sizes.

## Develop

- `addon/chisel/`: the add-on. `src/chisel_mcp/`: the server. `src/chisel_scan/`: the solver. `ios/`: the iPhone app.
- `pytest tests --ignore-glob='*_blender.py'` runs the plain tests.
- `scripts/test.sh` runs every Blender suite on every Blender in `~/.cache/blender-test/<version>/` at once.
- `scripts/build.sh` builds the add-on zip and the wheel. `scripts/check_install.py` checks an installed copy.
- `bench/` holds 12 modeling tasks, a verifier and past results. `docs/log.md` is the history and `docs/PENDING.md` the open list.

## License

The server and the solver are MIT. The Blender add-on (`addon/chisel`) is GPL-3.0-or-later, as Blender add-ons must be.

## NOTICE

The loopback socket transport (`addon/chisel/transport.py`), local client (`src/chisel_mcp/client.py`), and schema-trimming `LeanFastMCP` pattern (`src/chisel_mcp/server.py`) are adapted from [frugal-blender-mcp](https://github.com/mohakmalviya/frugal-blender-mcp) (MIT License, Copyright (c) 2026 Mohak Malviya).

`src/chisel_scan/marks_solver.py` is ported from `solve_scene.py` in
[blender-anything](https://github.com/TiElixir/blender-anything):

    MIT License

    Copyright (c) 2026 BLENDER-ANYTHING contributors

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
