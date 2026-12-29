"""Make test videos with known camera paths using a headless Blender."""
import json
import os
import shutil
import subprocess
from pathlib import Path

import scan_synth as synth

HERE = Path(__file__).parent


def blender():
    for c in (os.environ.get("BLENDER"), shutil.which("blender"),
              str(Path.home() / ".cache/blender-test/5.3.0/blender")):
        if c and Path(c).exists():
            return c
    return None


def render(spec, outdir):
    """Video, true camera matrices and intrinsics for a room spec. Cached by folder."""
    outdir = Path(outdir)
    video = outdir / "video.mp4"
    frames = outdir / "png"
    if not video.exists() or json.loads((outdir / "spec.json").read_text()) != json.loads(json.dumps(spec)):
        shutil.rmtree(frames, ignore_errors=True)
        frames.mkdir(parents=True)
        (outdir / "spec.json").write_text(json.dumps(spec))
        with open(outdir / "blender.txt", "w") as log:
            subprocess.run([blender(), "-b", "--factory-startup", "-t", "4", "--python-exit-code", "1", "--python",
                            str(HERE / "scan_blender_render.py"), "--", str(outdir / "spec.json"), str(frames)],
                           check=True, stdout=log, stderr=log, timeout=900)
        degrade = ["-vf", spec["degrade"]] if spec.get("degrade") else []
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "30", "-i", str(frames / "%05d.png"), *degrade,
                        "-threads", "4", "-c:v", "libx264", "-crf", str(spec.get("crf", 16)), "-pix_fmt", "yuv420p",
                        str(video)], check=True)
    room = synth.Room(**spec["room"])
    poses = synth.walk(room, spec.get("frames", 90), loop=spec.get("loop", 0.6), sweep=spec.get("sweep", 1.0))
    w, h = spec.get("size", [960, 720])
    f = spec.get("lens", 24) / 36 * w
    return video, room, poses, [f, f, w / 2, h / 2]
