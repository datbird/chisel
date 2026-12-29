# Chisel Capture

iPhone app that records a room or an object and saves one `.chiselcap` package for Chisel.
The package format is `docs/capture-format.md` at the repo root.

Personal TestFlight tool. No account, no network use, no analytics.

## Modes

| Mode | Needs | Package contents |
|---|---|---|
| Room | LiDAR (RoomPlan) | video, poses, depth, confidence, `room.json`, `room.usdz` |
| Object (`subject` in the manifest) | LiDAR (Object Capture) | `model.usdz`, `images/`, `object_poses.json` |
| Video | any iPhone with ARKit | video, poses; depth and confidence with LiDAR |

Apple's Object Capture does not share its ARKit session, so Object mode has no video, poses or
depth, and the manifest says so in `warnings`. `images/` and `object_poses.json` are extra files.
The poses in `object_poses.json` are in the model's own space, not ARKit world space.

`video.mov` holds the sensor's landscape pixels with a rotation tag. The intrinsics in
`poses.jsonl` describe the stored pixels.

## Layout

- `App/Core`: manifest, pose math, advice rules, capabilities, depth PNGs, zip writer, capture store.
- `App/Capture`: frame recorder, ARKit, RoomPlan and Object Capture, and the simulator demo.
- `App/UI`: screens.
- `Tests`, `UITests`: unit tests, and UI tests that click through every screen.
- `scripts`: build and test, package validator, icon.

The Xcode project is generated from `project.yml` with XcodeGen and is not committed.

## Build and test

These scripts send the build to a Mac over SSH with a private helper (`ios-host.sh`). With Xcode on
your own Mac, run `xcodegen generate` and open the project instead.

    ./scripts/ios-build.sh test     # unit and UI tests, light and dark screenshots, package check
    ./scripts/ios-build.sh device   # unsigned Release build for a real iPhone
    IOS_TEAM=<team ID> ./scripts/ios-testflight.sh <build number>

Screenshots and pulled packages land in `~/gitrepos/chisel-ios-shots` (set `OUT` to change).

Check any package by hand (needs Pillow and ffprobe):

    python3 scripts/validate_chiselcap.py "Kitchen walk.chiselcap"

The simulator has no camera, so it runs a demo source with made-up frames, poses and depth.
Launch arguments: `-resetData`, `-demoNoLiDAR`, `-demoCameraDenied`, `-demoLowDisk`,
`-demoInterrupt`. None of the demo code is in a device build.

## Check on a real LiDAR iPhone

The simulator cannot prove any of these.

1. Video: record a room for a minute. Playback is upright and smooth, and the package passes
   `validate_chiselcap.py`. Poses should cover the walk without jumps.
2. Video on an iPhone without LiDAR: records, has no depth, and Room and Object are grayed out.
3. Room: the scan overlay draws, Done produces `room.json` and `room.usdz`.
4. Room: the package also has `video.mov`, poses and **depth**. If the review screen says
   "No depth was recorded", RoomPlan's session did not provide it.
5. Room: wall positions in `room.json` line up with the camera path in `poses.jsonl`.
6. Object: aim, box, capture, finish, model builds, and "View 3D model" opens it.
7. Scale: a measured length in the depth images and in `room.json` matches a tape measure.
8. Take a call and lock the phone while recording. The capture is kept and says why it stopped.
9. Force-quit while recording, reopen. The capture is listed and plays.
10. Deny camera access, then allow it in Settings and come back.
11. A long scan (10 minutes): the phone does not stall, and the "frames skipped" note stays absent.
12. AirDrop a capture to the Mac and save one to Files.
