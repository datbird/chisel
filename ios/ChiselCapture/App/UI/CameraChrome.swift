import SwiftUI

// Pieces shared by the camera screens. Camera screens are always dark, like the system camera.
struct CameraLayout<Preview: View, Top: View, Bottom: View>: View {
    let advice: String
    @ViewBuilder var preview: Preview
    @ViewBuilder var top: Top
    @ViewBuilder var bottom: Bottom

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()
            preview.ignoresSafeArea()
            VStack(spacing: 12) {
                HStack { top }
                Text(advice)
                    .font(.headline)
                    .multilineTextAlignment(.center)
                    .padding(.horizontal, 16).padding(.vertical, 10)
                    .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 16))
                    .accessibilityIdentifier("advice")
                Spacer()
                bottom
            }
            .padding()
        }
        .environment(\.colorScheme, .dark)
        .preferredColorScheme(.dark)
    }
}

struct CloseButton: View {
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            Image(systemName: "xmark")
                .font(.headline)
                .frame(width: 44, height: 44)
                .background(.regularMaterial, in: Circle())
        }
        .tint(.primary)
        .accessibilityLabel("Close")
    }
}

struct BigButton: View {
    let title: String
    var symbol: String? = nil
    var tint: Color = .accentColor
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            Group {
                if let symbol { Label(title, systemImage: symbol) } else { Text(title) }
            }
            .font(.headline)
            .frame(maxWidth: .infinity)
            .padding(.vertical, 8)
        }
        .buttonStyle(.borderedProminent)
        .tint(tint)
    }
}

struct PreparingView: View {
    var body: some View {
        ProgressView("Getting the camera ready")
            .frame(maxWidth: .infinity, maxHeight: .infinity)
    }
}

// Full screen notes: no camera access, no space, or something went wrong.
struct ProblemView: View {
    let title: String
    let symbol: String
    let message: String
    var actionTitle: String? = nil
    var action: () -> Void = {}
    let close: () -> Void

    var body: some View {
        ContentUnavailableView {
            Label(title, systemImage: symbol)
        } description: {
            Text(message)
        } actions: {
            if let actionTitle {
                Button(actionTitle, action: action).buttonStyle(.borderedProminent)
            }
            Button("Close", action: close)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Color(.systemBackground))
    }
}

struct CameraDeniedView: View {
    let close: () -> Void
    @Environment(\.openURL) private var openURL

    var body: some View {
        ProblemView(title: "Camera access is off", symbol: "video.slash",
                    message: "Chisel Capture needs the camera to record. Turn Camera on for this app, then come back.",
                    actionTitle: "Open Settings",
                    action: { if let url = URL(string: UIApplication.openSettingsURLString) { openURL(url) } },
                    close: close)
    }
}

struct NoSpaceView: View {
    let close: () -> Void

    var body: some View {
        ProblemView(title: "Not enough space", symbol: "externaldrive.badge.xmark",
                    message: "Free up about 1 GB on this iPhone, then try again.", close: close)
    }
}
