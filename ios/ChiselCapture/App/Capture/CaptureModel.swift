import SwiftUI
import simd

// Drives a video or room capture from permission to a finished folder.
@MainActor @Observable
final class CaptureModel {
    enum Phase: Equatable {
        case preparing, denied, noSpace, ready, recording, saving
        case done(Capture)
        case failed(String)
    }

    private(set) var phase: Phase = .preparing
    private(set) var advice = ""
    private(set) var elapsed = 0.0

    let mode: CaptureMode
    let environment: AppEnvironment
    let store: CaptureStore
    private(set) var source: (any FrameSource)?

    private var recorder: FrameRecorder?
    private var capture: Capture?
    private var hold = AdviceHold()
    private var roomHint: RoomHint?
    private var previous: (FrameSample.Motion)?
    private var startTime: TimeInterval?
    private var lastFrame = Date()
    private var sawDepth = false
    private var watchdog: Task<Void, Never>?
    private var ticks = 0

    init(mode: CaptureMode, environment: AppEnvironment, store: CaptureStore) {
        self.mode = mode
        self.environment = environment
        self.store = store
    }

    func prepare() async {
        guard source == nil, phase == .preparing else { return }
        guard await environment.cameraAllowed() else {
            phase = .denied
            return
        }
        guard environment.freeSpace() >= DiskSpace.neededToStart else {
            phase = .noSpace
            return
        }
        let source = environment.frameSource(for: mode)
        source.onFrame = { [weak self] in self?.handle($0) }
        source.onHint = { [weak self] in self?.roomHint = $0 }
        source.onFailure = { [weak self] message in self?.failed(message) }
        self.source = source
        advice = AdviceRules.advise(AdviceInput(mode: mode, hasLiDAR: environment.support.lidar, elapsed: 0)).text
        source.start()
        phase = .ready
        UIApplication.shared.isIdleTimerDisabled = true
    }

    func startRecording() {
        guard phase == .ready, let source else { return }
        do {
            let manifest = environment.manifest(mode: mode)
            let capture = try store.create(manifest: manifest, name: CaptureStore.defaultName(mode: mode, date: Date()))
            let recorder = FrameRecorder(capture: capture)
            recorder.onFailure = { [weak self] message in
                Task { @MainActor in await self?.stop(reason: nil, message: message) }
            }
            self.capture = capture
            self.recorder = recorder
        } catch {
            phase = .failed("Could not start the capture. \(error.localizedDescription)")
            return
        }
        startTime = nil
        elapsed = 0
        sawDepth = false
        lastFrame = Date()
        phase = .recording
        source.beginScan()
        watch()
    }

    private func handle(_ sample: FrameSample) {
        lastFrame = Date()
        ticks += 1
        if phase == .recording {
            recorder?.submit(sample)
            if sample.depth != nil { sawDepth = true }
            if startTime == nil { startTime = sample.time }
            // Publish a few times a second, not every frame.
            if ticks % 8 == 0 { elapsed = sample.time - (startTime ?? sample.time) }
        }
        guard phase == .ready || phase == .recording else { return }

        var input = AdviceInput(mode: mode, recording: phase == .recording, tracking: sample.tracking,
                                ambientLumens: sample.ambientLumens, hasLiDAR: environment.support.lidar,
                                roomHint: roomHint, elapsed: phase == .recording ? elapsed : Double(ticks) / 30)
        // Speed over about a quarter second, so one shaky frame does not flash a warning.
        if let p = previous {
            guard sample.time - p.time >= 0.25 else { return }
            let v = PoseMath.speeds(from: p.transform, at: p.time, to: sample.transform, at: sample.time)
            input.linearSpeed = v.linear
            input.angularSpeed = v.angular
            input.blurPixels = PoseMath.blurPixels(linear: v.linear, angular: v.angular,
                                                   exposure: sample.exposure ?? 0, fx: Double(sample.intrinsics[0]))
        }
        previous = FrameSample.Motion(transform: sample.transform, time: sample.time)
        let next = hold.update(AdviceRules.advise(input), now: sample.time).text
        if next != advice {
            advice = next
            UIAccessibility.post(notification: .announcement, argument: next)
        }
    }

    // Stops if the camera goes quiet (a call, another app took it) or the disk fills up.
    private func watch() {
        watchdog = Task { @MainActor [weak self] in
            var checks = 0
            while !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(500))
                guard let self, self.phase == .recording else { return }
                checks += 1
                if Date().timeIntervalSince(self.lastFrame) > 2.5 {
                    await self.stop(reason: "Stopped early: the camera was interrupted.")
                } else if checks % 4 == 0 && self.environment.freeSpace() < DiskSpace.stopRecordingBelow {
                    await self.stop(reason: "Stopped early: the phone ran low on space.")
                }
            }
        }
    }

    private func failed(_ message: String) {
        if phase == .recording {
            Task { await stop(reason: nil, message: message) }
        } else if phase == .ready {
            phase = .failed(message)
        }
    }

    // Ends the recording and keeps everything captured so far.
    func stop(reason: String?, message: String? = nil) async {
        guard phase == .recording, var capture, let recorder, let source else { return }
        phase = .saving
        watchdog?.cancel()
        // Time to finish writing if the app is on its way to the background.
        let background = UIApplication.shared.beginBackgroundTask(withName: "save capture")
        defer { UIApplication.shared.endBackgroundTask(background) }

        let summary = await recorder.finish()
        if mode != .room { source.stop() }
        if mode == .room, let warning = await source.finishRoom(into: capture) {
            capture.manifest.addWarning(warning)
        }
        // A failed writer may have lost the last frames: make poses and depth agree with the video.
        if summary.error != nil {
            let frames = await CaptureStore.frameCount(capture.videoURL)
            if frames > 0 { store.trim(capture, to: frames) }
        }
        for w in summary.warnings { capture.manifest.addWarning(w) }
        if let message { capture.manifest.addWarning("Stopped early: \(message)") }
        if let reason { capture.manifest.addWarning(reason) }
        if !environment.support.lidar {
            capture.manifest.addWarning("No LiDAR on this phone: no depth recorded")
        } else if !sawDepth {
            capture.manifest.addWarning("No depth was recorded")
        }
        UIApplication.shared.isIdleTimerDisabled = false

        if summary.frames == 0 && !FileManager.default.fileExists(atPath: capture.roomJSONURL.path) {
            try? store.delete(capture)
            phase = .failed(message ?? reason ?? "Nothing was recorded. Try again.")
            return
        }
        capture.info.finished = true
        do {
            try store.save(capture)
            phase = .done(capture)
        } catch {
            phase = .failed("Could not save the capture. \(error.localizedDescription)")
        }
    }

    func close() {
        watchdog?.cancel()
        source?.stop()
        UIApplication.shared.isIdleTimerDisabled = false
    }
}

extension FrameSample {
    // Only what speed needs, so the camera buffer is not kept alive.
    struct Motion {
        var transform: simd_float4x4
        var time: TimeInterval
    }
}
