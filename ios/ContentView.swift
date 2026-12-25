import AVKit
import PhotosUI
import SwiftUI
import UniformTypeIdentifiers

@main
struct GolfShotTracerApp: App {
    @StateObject private var modelManager = ModelManager()

    var body: some Scene {
        WindowGroup {
            ContentView()
                .environmentObject(modelManager)
                .preferredColorScheme(.dark)
        }
    }
}

struct ContentView: View {
    @EnvironmentObject private var modelManager: ModelManager

    @State private var selectedItem: PhotosPickerItem?
    @State private var inputVideoURL: URL?
    @State private var tracedVideoURL: URL?
    @State private var analysis: ShotAnalysis?
    @State private var isAnalyzing = false
    @State private var progress: Double = 0
    @State private var statusText = "Ready"
    @State private var errorMessage: String?

    @State private var showModelSheet = false
    @State private var showFileImporter = false
    @State private var newModelVersion = "1.1.0"
    @State private var teeAnchorNorm: CGPoint?

    var body: some View {
        NavigationStack {
            VStack(spacing: 16) {
                // Video Preview
                ZStack {
                    RoundedRectangle(cornerRadius: 16)
                        .fill(Color.black.opacity(0.6))

                    if let url = tracedVideoURL ?? inputVideoURL {
                        VideoPlayer(player: AVPlayer(url: url))
                            .clipShape(RoundedRectangle(cornerRadius: 16))
                    } else {
                        VStack(spacing: 10) {
                            Image(systemName: "figure.golf")
                                .font(.system(size: 48))
                                .foregroundStyle(.orange)
                            Text("Select a swing video to trace")
                                .font(.headline)
                                .foregroundStyle(.secondary)
                        }
                    }

                    if isAnalyzing {
                        VStack(spacing: 8) {
                            ProgressView(value: progress)
                                .progressViewStyle(.linear)
                                .tint(.orange)
                                .padding(.horizontal, 32)
                            Text(statusText)
                                .font(.caption.monospacedDigit())
                                .foregroundStyle(.white)
                        }
                        .padding()
                        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 12))
                    }
                }
                .frame(maxHeight: .infinity)

                // Stats & Carry Badge
                if let a = analysis {
                    HStack(spacing: 12) {
                        statPill(title: "Carry", value: a.estCarryMeters.map { "~\($0)m" } ?? "—")
                        statPill(title: "Flight", value: String(format: "%.2fs", a.flightTimeSec))
                        statPill(title: "Frames", value: "\(a.detections.count) pts")
                        statPill(title: "Model", value: "v\(a.modelVersion)")
                    }
                }

                if let err = errorMessage ?? modelManager.lastError {
                    Text(err)
                        .font(.caption)
                        .foregroundStyle(.red)
                        .multilineTextAlignment(.center)
                }

                // Bottom Controls
                HStack(spacing: 12) {
                    PhotosPicker(selection: $selectedItem, matching: .videos) {
                        Label("Pick Video", systemImage: "video.badge.plus")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(.orange)

                    if let url = tracedVideoURL {
                        ShareLink(item: url) {
                            Label("Save / Share", systemImage: "square.and.arrow.up")
                                .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.bordered)
                    }
                }
            }
            .padding()
            .navigationTitle("Golf Shot Tracer")
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button {
                        showModelSheet = true
                    } label: {
                        Label("v\(modelManager.activeVersion)", systemImage: "cpu")
                    }
                }
            }
            .onChange(of: selectedItem) { _, item in
                guard let item else { return }
                Task { await handlePickedVideo(item) }
            }
            .sheet(isPresented: $showModelSheet) {
                modelManagerSheet
            }
            .fileImporter(
                isPresented: $showFileImporter,
                allowedContentTypes: [.data, .folder],
                allowsMultipleSelection: false
            ) { result in
                if case .success(let urls) = result, let url = urls.first {
                    do {
                        try modelManager.installCustomModel(from: url, versionLabel: newModelVersion)
                    } catch {
                        errorMessage = error.localizedDescription
                    }
                }
            }
        }
    }

    private var modelManagerSheet: some View {
        NavigationStack {
            Form {
                Section("Active Model") {
                    LabeledContent("Version", value: "v\(modelManager.activeVersion)")
                    LabeledContent("Name", value: modelManager.activeModelName)
                    LabeledContent("Status", value: modelManager.isLoaded ? "Loaded (Neural Engine)" : "Not Bundled")
                }
                Section("Swap / Update Model") {
                    TextField("New version label (e.g. 1.1.0)", text: $newModelVersion)
                    Button("Import .mlpackage / .mlmodelc") {
                        showFileImporter = true
                    }
                    Button("Reset to Bundled v1.0.0", role: .destructive) {
                        modelManager.resetToBundledModel()
                    }
                }
            }
            .navigationTitle("Model Manager")
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Done") { showModelSheet = false }
                }
            }
        }
        .presentationDetents([.medium])
    }

    private func statPill(title: String, value: String) -> some View {
        VStack(spacing: 2) {
            Text(title).font(.caption2).foregroundStyle(.secondary)
            Text(value).font(.subheadline.bold().monospacedDigit())
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 8)
        .background(Color.white.opacity(0.08), in: RoundedRectangle(cornerRadius: 10))
    }

    private func handlePickedVideo(_ item: PhotosPickerItem) async {
        errorMessage = nil
        analysis = nil
        tracedVideoURL = nil

        do {
            guard let movie = try await item.loadTransferable(type: PickedMovie.self) else { return }
            inputVideoURL = movie.url
            isAnalyzing = true
            progress = 0.05
            statusText = "Starting..."

            let analyzer = ShotAnalyzer(mlModel: modelManager.mlModel, modelVersion: modelManager.activeVersion)
            let result = try await analyzer.analyze(
                videoURL: movie.url,
                teeAnchorNorm: teeAnchorNorm
            ) { p, label in
                Task { @MainActor in
                    self.progress = p
                    self.statusText = label
                }
            }
            analysis = result
            statusText = "Exporting traced MP4..."
            tracedVideoURL = try await ShotTracerExporter.export(inputURL: movie.url, analysis: result)
            isAnalyzing = false
        } catch {
            isAnalyzing = false
            errorMessage = error.localizedDescription
        }
    }
}

struct PickedMovie: Transferable {
    let url: URL
    static var transferRepresentation: some TransferRepresentation {
        FileRepresentation(contentType: .movie) { movie in
            SentTransferredFile(movie.url)
        } importing: { received in
            let copy = FileManager.default.temporaryDirectory
                .appendingPathComponent("input-\(UUID().uuidString.prefix(8)).mov")
            try FileManager.default.copyItem(at: received.file, to: copy)
            return Self(url: copy)
        }
    }
}
