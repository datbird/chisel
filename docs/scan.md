# chisel-scan: room scan or phone video to a place file

`chisel-scan` turns a capture into `place.json` (walls, floor, ceiling and upright boxes at true scale, each
with an evidence tag). The formats are in `docs/capture-format.md`.

    pip install -e '.[scan]'            # numpy, pillow, pycolmap; ffmpeg must be on PATH

    chisel-scan solve room.chiselcap -o out            # RoomPlan, LiDAR depth, or video with ARKit poses
    chisel-scan solve room.json -o out                 # RoomPlan CapturedRoom on its own
    chisel-scan solve scan.ply -o out --up z           # .ply .obj .npz (--up auto guesses)
    chisel-scan solve clip.mp4 -o out --known "floor tile=0.6@410,655,530,640,42"
    chisel-scan solve clip.mp4 -o out --known "height=2.5"
    chisel-scan grid clip.mp4 --frames 0,30,60 -o marks    # frames with a pixel grid, to read marks
    chisel-scan solve clip.mp4 -o out --marks marks.json   # when the automatic solve fails

`--known` pixels are pixels of the video as `grid` shows it (for a capture package use `grid --stored`).
Progress is in `out/status.json`; the last stdout line is compact JSON. Solves use at most 4 CPU cores.
`from chisel_scan.fit import fit_room` needs numpy only, so Blender's Python can use it.

`--marks` takes the scene format of blender-anything (`room`, `points`, `grids`, `relations`, `cameras`;
frame keys are video frame numbers), plus `"boxes": [{"name": "Desk", "points": [...]}]`. It is a solve of
its own: it does not fill gaps in an automatic one.

Film slowly, move sideways as well as turning, and keep the floor and textured things in view. Plain walls
give no video points; trees, water, glass and crowds fit badly; touching things merge into one box.

Tests: `pytest tests/test_scan_*.py`. The video tests also need pycolmap and Blender (set `BLENDER`) and
take about 30 minutes; `-m "not slow"` skips them.

## How good is it

Measured on synthetic rooms with known truth. One real iPhone LiDAR room has been solved (2026-12-30): its walls
agree with the phone's own depth data within 5 cm. Nobody checked it with a tape measure. RoomPlan took a wall TV for a window.

| Input | Walls and height | Boxes (center) |
| --- | --- | --- |
| Point cloud or LiDAR depth | within 0.2 cm | within 3 cm |
| Video, textured room, one known size | within 2 cm | 1 to 20 cm, worst over 50 cm in clutter |
| Video, plain walls | fails, with a warning | fails |
| Hand marks | within 2 cm | within 1 cm for the marked desk |

- Doors and windows come only from RoomPlan. An L-shaped room gets a rectangular floor.
- A box in a video is usually seen from two or three sides, so it is `estimated` with `err_cm` 25. The worst ones in clutter are further off.
- 60 frames of video take about 4 minutes on 4 cores.
