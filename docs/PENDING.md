# Chisel pending features

One list of what is still to do. Done work goes in `docs/log.md`.

## Features

- **Real places: prove and improve** (built 2026-12-29, see `docs/scan.md`). Left to do:
  - Run a real phone video through it (a real iPhone room scan is done).
  - Furniture from video is rough: worst boxes are over 50 cm off in clutter, more than the 25 cm their tag says.
  - Plain walls in a video fail (with a warning). L-shaped rooms get a rectangular floor. Doors and windows come only from RoomPlan.
  - Hand marks are a separate solve. They do not fill gaps in an automatic one yet.

- **Detail from a scan** (built 2026-12-31, `?scan`). Left to do:
  - Soft and complex things (pets, pillows, toys) need an image-to-3D generator. `gen3d_submit` can call one on your own computer, but none is set up.
  - Video without LiDAR: the tools work on the solved frames only, and `scan_point` needs two frames.

- **Chisel iPhone app: first real capture** (app built 2026-12-29, `ios/ChiselCapture`). Left to do:
  - Try all three modes on a LiDAR iPhone: package opens in Chisel, depth is recorded in Room mode, a tape-measured length matches, a call or screen lock keeps the capture, a 10-minute scan does not stall.

## Quality and benchmarks

- Baked exports: bake for FBX too, and open a baked GLB in Godot itself. So far it was only checked by re-importing it into Blender.
- Rerun the long factory models (opus, fable, neon, carbon) for fair time and cost numbers, now that Blender no longer quits after 10 minutes.
