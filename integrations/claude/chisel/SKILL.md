---
name: chisel
description: Model, edit, render or export 3D in Blender through the Chisel MCP tools (eval, inspect, capture, export), or rebuild a real room from a scan or phone video. Use for any Blender, 3D model, game prop, 3D print, GLB or .blend request when the chisel tools are available.
---

# Chisel

Chisel runs short pipe-language programs in Blender. Units are meters and Z is up.

1. Call `eval('?')` once for the language. Call `eval('?modules')` to see what else is switched on, then `eval('?<module>')` for its ops.
2. Build in small batches with names you will reuse: `leg = cyl(.03,.7) | at(z0=0)`. A failed batch rolls back completely, so fix the line it names and send it again.
3. Check with numbers first (`inspect`), then look (`capture(mode='sheet4')`). Fix what you see before you add more.
4. Export with a preset for the target: `unity`, `unreal`, `godot` or `print_mm`.

## Respect the user's edits

A `user edit` warning means the person changed that object by hand. It is locked. Build around it. Only when the task needs that object changed, call `ack('name')`, then edit from their version. Do not call `ack()` to clear a warning.

`export(path, 'blend')` over a file they changed keeps a copy of it and carries their edits over. Tell them what it reports under `user_edits`.

## Say how you know

When sizes come from the real world, tag them: `chair | evidence('measured', 'tape measure', err_cm=1)`. Use `estimated` for one photo or a partial view, and `guessed` for what nobody saw. "Looks right" is never `measured`. Exports write the table next to the file.

## Real places

`eval('?real')` rebuilds a room from a `.chiselcap` package, a LiDAR scan or a phone video. Start `place_solve`, poll `place_status`, then `place_import`. Compare with `capture(view='camera@<frame>', mode='compare')`, fix the largest difference, and repeat. Pass on every warning about scale.
