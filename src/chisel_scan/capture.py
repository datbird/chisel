"""Read a capture package (.chiselcap zip or folder) and fuse its depth maps."""
import json
import zipfile
from pathlib import Path

import numpy as np

from . import geom, place


class Capture:
    def __init__(self, path, workdir):
        path = Path(path)
        if path.is_file():
            root = Path(workdir) / "capture"
            with zipfile.ZipFile(path) as z:
                z.extractall(root)       # zipfile drops absolute paths and ".."
            if not (root / "manifest.json").exists():
                inner = list(root.glob("*/manifest.json"))
                root = inner[0].parent if inner else root
        else:
            root = path
        self.root = root
        if not (root / "manifest.json").exists():
            raise ValueError(f"{path} is not a capture package: no manifest.json")
        self.manifest = json.loads((root / "manifest.json").read_text())
        if self.manifest.get("format") != "chisel-capture":
            raise ValueError("manifest.json is not a chisel-capture manifest")
        if self.manifest.get("version", 1) != 1:
            raise ValueError(f"capture version {self.manifest['version']} is newer than this reader")
        have = lambda name: root / name if (root / name).exists() else None
        self.video = have("video.mov")
        self.model = have("model.usdz")
        self.room = json.loads((root / "room.json").read_text()) if have("room.json") else None
        self.poses = {}
        if have("poses.jsonl"):
            for line in (root / "poses.jsonl").read_text().splitlines():
                if line.strip():
                    p = json.loads(line)
                    self.poses[int(p["frame"])] = p
        self.depth = {int(f.stem): f for f in sorted((root / "depth").glob("*.png"))} if have("depth") else {}

    def camera(self, frame, image=None, size=None):
        """Place-file camera for one pose. size = (w, h) of the saved image, if it differs."""
        p = self.poses[frame]
        w, h = p["width"], p["height"]
        fx, fy, cx, cy = p["intrinsics"]
        if size and tuple(size) != (w, h):
            sx, sy = size[0] / w, size[1] / h
            fx, fy, cx, cy, w, h = fx * sx, fy * sy, cx * sx, cy * sy, size[0], size[1]
        return place.camera(frame, p.get("t", 0), place.arkit_matrix(p["transform"]), [fx, fy, cx, cy], w, h,
                            p.get("exposure"), p.get("iso"), image)

    def fuse(self, max_frames=90, voxel=0.012):
        """Depth maps plus poses -> points in Blender world."""
        from PIL import Image
        frames = [f for f in sorted(self.depth) if f in self.poses
                  and self.poses[f].get("tracking", "normal") != "none"]
        if not frames:
            raise ValueError("no depth map has a matching tracked pose")
        frames = [frames[i] for i in np.unique(np.linspace(0, len(frames) - 1, max_frames).astype(int))]
        chunks, total = [], 0
        for f in frames:
            d = np.asarray(Image.open(self.depth[f]), float) / 1000.0
            h, w = d.shape
            p = self.poses[f]
            fx, fy, cx, cy = p["intrinsics"]
            sx, sy = w / p["width"], h / p["height"]
            good = (d > 0.1) & (d < 8.0)
            conf = self.root / "confidence" / f"{f:06d}.png"
            if conf.exists():
                good &= np.asarray(Image.open(conf)) >= 1
            # depth edges smear between near and far surfaces
            jump = np.zeros_like(d)
            jump[1:-1, 1:-1] = np.maximum(np.abs(d[2:, 1:-1] - d[:-2, 1:-1]), np.abs(d[1:-1, 2:] - d[1:-1, :-2]))
            good &= jump < 0.08 * np.maximum(d, 0.5)
            v, u = np.nonzero(good)
            z = d[v, u]
            cam = np.stack([(u + 0.5 - cx * sx) / (fx * sx) * z, -(v + 0.5 - cy * sy) / (fy * sy) * z, -z], 1)
            M = place.arkit_matrix(p["transform"])
            chunks.append(geom.voxel_down(cam @ M[:3, :3].T + M[:3, 3], voxel)[0])
            total += len(chunks[-1])
            if total > 1_500_000:
                chunks = [geom.voxel_down(np.vstack(chunks), voxel)[0]]
                total = len(chunks[0])
        return geom.voxel_down(np.vstack(chunks), voxel)[0]
