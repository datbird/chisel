import SwiftUI

@MainActor @Observable
final class SubjectModel {
    enum Phase: Equatable {
        case preparing, denied, noSpace, active
        case done(Capture)
        case failed(String)
    }

    static let fewestShots = 10
    static let noRawDataWarning = "Object Capture does not share video, camera poses or depth: this capture has photos and the model only"

    private(set) var phase: Phase = .preparing
    private(set) var stage: SubjectStage = .starting
    private(set) var shots = 0
    private(set) var loopDone = false
    private(set) var hint: String?
    private(set) var notFound = false
    private(set) var driver: (any SubjectDriver)?

    let environment: AppEnvironment
    let store: CaptureStore
    private var capture: Capture?

    init(environment: AppEnvironment, store: CaptureStore) {
        self.environment = environment
        self.store = store
    }

    var advice: String {
        if let hint { return hint }
        switch stage {
        case .starting: return "Getting ready."
        case .aiming: return notFound ? "No object found. Move closer and try again."
                                      : "Aim the dot at your object, then tap Next."
        case .framing: return "Check that the box fits the object."
        case .capturing:
            if loopDone { return "Loop done. Go again higher or lower, or finish." }
            return "Walk slowly all the way around it."
        case .finishing, .completed: return "Saving the photos."
        case .failed(let message): return message
        }
    }

    func prepare() async {
        guard driver == nil, phase == .preparing else { return }
        guard await environment.cameraAllowed() else { phase = .denied; return }
        guard environment.freeSpace() >= DiskSpace.neededToStart else { phase = .noSpace; return }
        do {
            var manifest = environment.manifest(mode: .subject)
            manifest.addWarning(Self.noRawDataWarning)
            let capture = try store.create(manifest: manifest, name: CaptureStore.defaultName(mode: .subject, date: Date()))
            try FileManager.default.createDirectory(at: capture.imagesFolder, withIntermediateDirectories: true)
            try FileManager.default.createDirectory(at: capture.checkpointFolder, withIntermediateDirectories: true)
            self.capture = capture
        } catch {
            phase = .failed("Could not start the capture. \(error.localizedDescription)")
            return
        }
        #if targetEnvironment(simulator)
        let driver = DemoSubjectDriver()
        #else
        let driver = ObjectCaptureDriver()
        #endif
        driver.onStage = { [weak self] in self?.changed($0) }
        driver.onShots = { [weak self] in self?.shots = $0 }
        driver.onLoopDone = { [weak self] in self?.loopDone = $0 }
        driver.onHint = { [weak self] in self?.hint = $0 }
        self.driver = driver
        phase = .active
        UIApplication.shared.isIdleTimerDisabled = true
        driver.start(images: capture!.imagesFolder, checkpoint: capture!.checkpointFolder)
    }

    func next() { notFound = !(driver?.detect() ?? false) }
    func startOver() { driver?.redetect() }
    func startCapture() { driver?.capture() }
    func newLoop() { loopDone = false; driver?.newLoop() }
    func finish() { driver?.finish() }
    func resume() { driver?.resume() }

    private func changed(_ new: SubjectStage) {
        stage = new
        switch new {
        case .completed: keep(warning: nil)
        case .failed(let message):
            if shots > 0 { keep(warning: "Stopped early: \(message)") }
            else { discard(); phase = .failed(message) }
        default: break
        }
        if phase == .active { UIAccessibility.post(notification: .announcement, argument: advice) }
    }

    // Saves whatever photos there are.
    func keep(warning: String?) {
        guard phase == .active, var capture else { return }
        if let warning { capture.manifest.addWarning(warning) }
        if capture.imageURLs.isEmpty {
            discard()
            phase = .failed("No photos were taken. Try again.")
            return
        }
        capture.info.finished = true
        if let first = capture.imageURLs.first, let data = try? Data(contentsOf: first) {
            try? data.write(to: capture.previewURL)
        }
        do {
            try store.save(capture)
            phase = .done(capture)
        } catch {
            phase = .failed("Could not save the capture. \(error.localizedDescription)")
        }
        stopDriver()
    }

    func discard() {
        stopDriver()
        if let capture { try? store.delete(capture) }
        capture = nil
    }

    private func stopDriver() {
        driver?.cancel()
        driver = nil
        UIApplication.shared.isIdleTimerDisabled = false
    }
}
