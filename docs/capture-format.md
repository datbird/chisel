# Capture formats

Two formats connect the iPhone app, the solver and Blender. Change them here first, then in code.

    iPhone app -> capture package -> chisel-scan -> place file -> Blender (place_import)

## 1. Capture package (`.chiselcap`)

A zip, or the same files in a plain folder. World space is ARKit: metres, Y up, right handed.
Every entry except `manifest.json` is optional. Readers use what is there and never fail on extra files.

- `manifest.json`

      {"format": "chisel-capture", "version": 1, "mode": "room|subject|video",
       "created": "2026-12-29T03:00:00Z", "device": "iPhone17,1", "os": "27.1",
       "lidar": true, "units": "m", "up": "y",
       "known_sizes": [{"label": "floor tile", "meters": 0.6}],
       "notes": "free text", "warnings": ["12 blurred frames"]}

- `video.mov`: the recording.
- `poses.jsonl`: one JSON object per video frame, in frame order.

      {"frame": 0, "t": 0.0, "transform": [16 floats, column major, camera to world],
       "intrinsics": [fx, fy, cx, cy], "width": 1920, "height": 1440,
       "tracking": "normal|limited|none", "exposure": 0.008, "iso": 200}

  The camera looks down its own -Z with +Y up (ARKit, same as Blender). Intrinsics are pixels of the
  stored video frame, before any rotation tag. `t` is seconds from the first frame.
- `depth/NNNNNN.png`: 16-bit grey, millimetres, 0 means no reading. The number is the video frame.
- `confidence/NNNNNN.png`: 8-bit grey, values 0, 1, 2 (ARKit low, medium, high).
- `room.json`: Apple RoomPlan `CapturedRoom`, encoded with `JSONEncoder`.
- `room.usdz`: the RoomPlan export of the same room.
- `model.usdz`: the Object Capture result (subject mode).

## 2. Place file (`place.json`)

Written by `chisel-scan`, read by Blender. World space is Blender: metres, Z up, floor at z = 0.
ARKit to Blender is `(x, y, z) -> (x, -z, y)`. File paths are relative to `place.json`.

    {"format": "chisel-place", "version": 1, "units": "m", "up": "z",
     "source": "roomplan|mesh|video|arkit-video|marks",
     "scale": {"known": true, "source": "LiDAR", "error_pct": 1.0},
     "objects": [
       {"name": "Wall_1", "kind": "wall|floor|ceiling|door|window|opening|box",
        "category": "table", "center": [x, y, z], "size": [sx, sy, sz], "rot_z": 0.0,
        "wall": "Wall_1", "color": [r, g, b],
        "evidence": {"level": "measured|estimated|guessed", "reason": "...", "err_cm": 1.2}}],
     "cameras": [
       {"frame": 0, "t": 0.0, "matrix": [[4 rows of 4, camera to world]],
        "intrinsics": [fx, fy, cx, cy], "width": 1920, "height": 1440,
        "exposure": 0.008, "iso": 200, "image": "frames/000000.jpg"}],
     "points": "points.ply",
     "turned": 16.25,
     "model": "model.usdz",
     "warnings": ["sizes are relative: no known size was given"]}

- `size` is in the object's own axes and `rot_z` is degrees about Z. A wall's thickness is its local y.
- `wall` names the parent of a door, window or opening. Other optional fields: `category`, `color`,
  `points`, `model`, `cameras`. `color` is sRGB, 0 to 1.
- `evidence` is required on every object:
  - `measured`: a real measurement placed it. `err_cm` is required.
  - `estimated`: worked out from one view or a partial fit. `err_cm` when known.
  - `guessed`: never seen, filled in.
- With `scale.known` false, `err_cm` is in hundredths of a scene unit, and a warning says so.
- `turned` is how many degrees the solver turned the scan about Z, so that the longest wall runs along x or y.
- `scan/` beside the place file holds the whole scan for the `?scan` tools (see `docs/scan.md`).
