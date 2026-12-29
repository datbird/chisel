import SwiftUI
import AVKit
import QuickLook

struct ReviewView: View {
    let model: AppModel
    @State var capture: Capture

    @State private var addingSize = false
    @State private var size: Int64 = 0
    @State private var looking: URL?
    @State private var player: AVPlayer?
    @State private var exporting = false
    @State private var shared: ExportedFile?
    @State private var saved: ExportedFile?
    @State private var problem: String?
    @FocusState private var typing: Bool

    private var building: Double? { model.builds[capture.id] }

    private var needsModel: Bool {
        capture.manifest.mode == .subject && !capture.hasModel && !capture.imageURLs.isEmpty
    }

    var body: some View {
        Form {
            preview

            if needsModel || building != nil {
                Section("3D model") {
                    if let building {
                        ProgressView(value: building) { Text("Building the model. Keep the app open.") }
                    } else {
                        if let error = model.buildErrors[capture.id] { Text(error).foregroundStyle(.secondary) }
                        Button("Build 3D model", systemImage: "cube") { model.buildModel(capture) }
                    }
                }
            }

            Section("Name") {
                TextField("Name", text: $capture.info.name)
                    .focused($typing)
                    .submitLabel(.done)
                    .accessibilityIdentifier("name")
            }

            Section("Notes") {
                TextField("Anything Chisel should know", text: $capture.manifest.notes, axis: .vertical)
                    .lineLimit(2...6)
                    .focused($typing)
                    .accessibilityIdentifier("notes")
            }

            Section {
                ForEach(Array(capture.manifest.knownSizes.enumerated()), id: \.offset) { _, known in
                    LabeledContent(known.label, value: "\(known.meters.formatted()) m")
                }
                .onDelete { capture.manifest.knownSizes.remove(atOffsets: $0) }
                Button("Add known size", systemImage: "ruler") { addingSize = true }
            } header: {
                Text("Known sizes")
            } footer: {
                Text(capture.manifest.lidar
                     ? "Something you measured, like the width of a door. It helps Chisel check the scale."
                     : "Add something of known size, like a sheet of paper (0.297 m long). Without it, Chisel cannot tell how big things are.")
            }

            Section("Details") {
                LabeledContent("Type", value: capture.manifest.mode.title)
                LabeledContent("Recorded", value: capture.manifest.date?.formatted(date: .abbreviated, time: .shortened) ?? capture.manifest.created)
                LabeledContent("Size on this iPhone", value: DiskSpace.text(size))
            }

            if !capture.manifest.warnings.isEmpty {
                Section("Good to know") {
                    ForEach(capture.manifest.warnings, id: \.self) { warning in
                        Label(warning, systemImage: "info.circle")
                    }
                }
            }
        }
        .navigationTitle("Review")
        .navigationBarTitleDisplayMode(.inline)
        .scrollDismissesKeyboard(.interactively)
        .toolbar {
            // The notes field takes new lines, so the keyboard needs its own way out.
            if typing {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") { typing = false }
                }
            }
        }
        .safeAreaInset(edge: .bottom) {
            if !typing { exportBar }
        }
        .quickLookPreview($looking)
        .sheet(isPresented: $addingSize) {
            KnownSizeSheet { capture.manifest.knownSizes.append($0) }
        }
        .sheet(item: $shared) { ShareSheet(url: $0.url) }
        .sheet(item: $saved) { FilesExporter(url: $0.url) }
        .alert("Could not make the file", isPresented: Binding(get: { problem != nil }, set: { if !$0 { problem = nil } })) {
            Button("OK", role: .cancel) {}
        } message: {
            Text(problem ?? "")
        }
        .onChange(of: capture.info) { save() }
        .onChange(of: capture.manifest) { save() }
        .onAppear {
            size = DiskSpace.size(of: capture.folder)
            if player == nil, FileManager.default.fileExists(atPath: capture.videoURL.path) {
                player = AVPlayer(url: capture.videoURL)
            }
            if model.needsModel.remove(capture.id) != nil && needsModel { model.buildModel(capture) }
        }
        .onChange(of: building) { size = DiskSpace.size(of: capture.folder) }
        .onDisappear { player?.pause() }
    }

    @ViewBuilder private var preview: some View {
        Section {
            if let player {
                VideoPlayer(player: player)
                    .frame(height: 280)
                    .listRowInsets(EdgeInsets())
                    .accessibilityLabel("Recorded video")
            } else if let first = capture.imageURLs.first, let image = UIImage(contentsOfFile: first.path) {
                Image(uiImage: image).resizable().scaledToFill()
                    .frame(height: 220).frame(maxWidth: .infinity).clipped()
                    .listRowInsets(EdgeInsets())
                    .accessibilityLabel("\(capture.imageURLs.count) photos")
            }
            if FileManager.default.fileExists(atPath: capture.roomUSDZURL.path) {
                Button("View 3D room", systemImage: "rotate.3d") { looking = capture.roomUSDZURL }
            }
            if capture.hasModel && building == nil {
                Button("View 3D model", systemImage: "rotate.3d") { looking = capture.modelURL }
            }
        }
    }

    private var exportBar: some View {
        VStack(spacing: 8) {
            if exporting {
                ProgressView("Making the file")
            } else {
                ViewThatFits(in: .horizontal) {
                    HStack { exportButtons }
                    VStack { exportButtons }
                }
            }
        }
        .padding()
        .frame(maxWidth: .infinity)
        .background(.bar)
        .disabled(building != nil)
    }

    @ViewBuilder private var exportButtons: some View {
        Button { export { saved = $0 } } label: {
            Label("Save to Files", systemImage: "folder").lineLimit(1)
        }
        .buttonStyle(.bordered)
        .controlSize(.large)
        Button { export { shared = $0 } } label: {
            Label("Share or AirDrop", systemImage: "square.and.arrow.up").lineLimit(1).frame(maxWidth: .infinity)
        }
        .buttonStyle(.borderedProminent)
        .controlSize(.large)
    }

    private func save() {
        // The capture may have just been deleted.
        guard FileManager.default.fileExists(atPath: capture.folder.path) else { return }
        do { try model.store.save(capture) } catch { problem = error.localizedDescription }
        model.refresh()
    }

    private func export(_ then: @escaping (ExportedFile) -> Void) {
        exporting = true
        let store = model.store, capture = capture
        Task {
            do {
                let url = try await Task.detached { try store.export(capture) }.value
                then(ExportedFile(url: url))
            } catch {
                problem = error.localizedDescription
            }
            exporting = false
        }
    }
}

struct KnownSizeSheet: View {
    let add: (KnownSize) -> Void
    @Environment(\.dismiss) private var dismiss
    @State private var label = ""
    @State private var meters = ""

    private var value: Double? { KnownSize.parseMeters(meters) }

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    TextField("What it is, like floor tile", text: $label)
                        .accessibilityIdentifier("sizeLabel")
                    HStack {
                        TextField("Length, like 0.6", text: $meters)
                            .keyboardType(.decimalPad)
                            .accessibilityLabel("Length in meters")
                            .accessibilityIdentifier("sizeMeters")
                        Text("m").foregroundStyle(.secondary).accessibilityHidden(true)
                    }
                } footer: {
                    Text("Measure one edge and say which. Lengths are in meters.")
                }
            }
            .navigationTitle("Known size")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Cancel") { dismiss() } }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Add") {
                        guard let value else { return }
                        add(KnownSize(label: label.trimmingCharacters(in: .whitespaces), meters: value))
                        dismiss()
                    }
                    .disabled(value == nil || label.trimmingCharacters(in: .whitespaces).isEmpty)
                }
            }
        }
        .presentationDetents([.medium, .large])
    }
}
