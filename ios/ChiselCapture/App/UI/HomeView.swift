import SwiftUI

struct HomeView: View {
    @Bindable var model: AppModel
    @State private var path: [String] = []
    @State private var active: CaptureMode?
    @State private var finished: Capture?
    @State private var doomed: Capture?
    @State private var deleteError: String?

    var body: some View {
        NavigationStack(path: $path) {
            List {
                Section {
                    ForEach(CaptureMode.allCases) { mode in
                        ModeRow(mode: mode, status: model.environment.support.status(mode)) { active = mode }
                            .disabled(!model.ready)
                    }
                } header: {
                    Text("New capture")
                } footer: {
                    if !model.environment.support.lidar {
                        Text("A LiDAR iPhone gives true-scale walls. On this one, record a video and add something of known size.")
                    }
                }

                Section("Your captures") {
                    if model.captures.isEmpty {
                        Text("Nothing yet. Your captures stay on this iPhone until you share them.")
                            .foregroundStyle(.secondary)
                            .accessibilityIdentifier("noCaptures")
                    }
                    ForEach(model.captures) { capture in
                        NavigationLink(value: capture.id) { CaptureRow(capture: capture) }
                            .swipeActions(allowsFullSwipe: false) {
                                Button("Delete", systemImage: "trash") { doomed = capture }.tint(.red)
                            }
                    }
                }
            }
            .navigationTitle("Chisel Capture")
            .navigationDestination(for: String.self) { id in
                if let capture = model.captures.first(where: { $0.id == id }) {
                    ReviewView(model: model, capture: capture)
                }
            }
        }
        .task { await model.launch() }
        .fullScreenCover(item: $active, onDismiss: showFinished) { mode in
            if mode == .subject {
                SubjectScreen(model: SubjectModel(environment: model.environment, store: model.store)) { close($0) }
            } else {
                CaptureScreen(model: CaptureModel(mode: mode, environment: model.environment, store: model.store)) { close($0) }
            }
        }
        .alert("Delete this capture?", isPresented: Binding(get: { doomed != nil }, set: { if !$0 { doomed = nil } }), presenting: doomed) { capture in
            Button("Delete", role: .destructive) {
                do { try model.delete(capture) } catch { deleteError = error.localizedDescription }
            }
            Button("Cancel", role: .cancel) {}
        } message: { capture in
            Text("\"\(capture.info.name)\" will be removed from this iPhone. Copies you shared are not affected.")
        }
        .alert("Could not delete", isPresented: Binding(get: { deleteError != nil }, set: { if !$0 { deleteError = nil } })) {
            Button("OK", role: .cancel) {}
        } message: {
            Text(deleteError ?? "")
        }
    }

    private func close(_ capture: Capture?) {
        finished = capture
        active = nil
    }

    // After the camera screen goes away, open the new capture's review.
    private func showFinished() {
        model.refresh()
        guard let capture = finished else { return }
        finished = nil
        if capture.manifest.mode == .subject { model.needsModel.insert(capture.id) }
        path = [capture.id]
    }
}

struct ModeRow: View {
    let mode: CaptureMode
    let status: ModeStatus
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            HStack(alignment: .firstTextBaseline, spacing: 12) {
                Image(systemName: mode.symbol)
                    .foregroundStyle(status.isAvailable ? Color.accentColor : Color.secondary)
                    .frame(minWidth: 32)
                    .accessibilityHidden(true)
                VStack(alignment: .leading, spacing: 2) {
                    Text(mode.title).font(.headline)
                        .foregroundStyle(status.isAvailable ? Color.primary : Color.secondary)
                    Text(mode.summary).font(.subheadline).foregroundStyle(Color.secondary)
                    if case .unavailable(let reason) = status {
                        Text(reason).font(.subheadline.weight(.medium)).foregroundStyle(Color.primary)
                    }
                }
            }
            .padding(.vertical, 4)
        }
        .disabled(!status.isAvailable)
        .accessibilityIdentifier("mode-\(mode.rawValue)")
    }
}

struct CaptureRow: View {
    let capture: Capture

    var body: some View {
        HStack(spacing: 12) {
            Group {
                if let image = UIImage(contentsOfFile: capture.previewURL.path) {
                    Image(uiImage: image).resizable().scaledToFill()
                } else {
                    Image(systemName: capture.manifest.mode.symbol)
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                        .background(Color(.tertiarySystemFill))
                }
            }
            .frame(width: 48, height: 48)
            .clipShape(RoundedRectangle(cornerRadius: 8))
            .accessibilityHidden(true)

            VStack(alignment: .leading, spacing: 2) {
                Text(capture.info.name).lineLimit(2)
                Text("\(capture.manifest.mode.title), \(capture.manifest.date?.formatted(date: .abbreviated, time: .shortened) ?? "")")
                    .font(.subheadline).foregroundStyle(.secondary)
            }
        }
    }
}
