import SwiftUI

@main
struct ChiselCaptureApp: App {
    @State private var model: AppModel

    init() {
        #if targetEnvironment(simulator)
        if ProcessInfo.processInfo.arguments.contains("-resetData") {
            try? FileManager.default.removeItem(at: CaptureStore.defaultRoot)
        }
        #endif
        _model = State(initialValue: AppModel())
    }

    var body: some Scene {
        WindowGroup {
            HomeView(model: model)
        }
    }
}

@MainActor @Observable
final class AppModel {
    let store = CaptureStore()
    let environment = AppEnvironment.current()
    private(set) var captures: [Capture] = []
    private(set) var ready = false
    private var launched = false
    // Object captures that still want their model built once their review opens.
    var needsModel: Set<String> = []

    // Model builds in progress (0 to 1) and the ones that failed, by capture.
    private(set) var builds: [String: Double] = [:]
    private(set) var buildErrors: [String: String] = [:]

    func buildModel(_ capture: Capture) {
        guard builds[capture.id] == nil else { return }
        builds[capture.id] = 0
        buildErrors[capture.id] = nil
        UIApplication.shared.isIdleTimerDisabled = true
        Task {
            do {
                try await ModelBuilder.build(capture) { self.builds[capture.id] = $0 }
            } catch {
                buildErrors[capture.id] = "The model was not built. Your photos are safe. \(error.localizedDescription)"
            }
            builds[capture.id] = nil
            UIApplication.shared.isIdleTimerDisabled = !builds.isEmpty
        }
    }

    // Once per launch: rescue anything the last run did not finish.
    func launch() async {
        guard !launched else { return }
        launched = true
        await store.recoverUnfinished()
        refresh()
        ready = true
    }

    func refresh() {
        captures = store.list()
    }

    func delete(_ capture: Capture) throws {
        try store.delete(capture)
        refresh()
    }
}
