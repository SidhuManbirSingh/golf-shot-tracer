import AVKit
import PhotosUI
import SwiftUI
import UniformTypeIdentifiers

private enum Theme {
    static let paper = Color(red: 0.87, green: 0.87, blue: 0.87)
    static let ink = Color(red: 0.05, green: 0.05, blue: 0.05)
    static let safetyOrange = Color(red: 1.00, green: 0.48, blue: 0.00)
}

@main
struct GolfShotTracerApp: App {
    @StateObject private var modelManager = ModelManager()

    var body: some Scene {
        WindowGroup {
            ContentView()
                .environmentObject(modelManager)
                .preferredColorScheme(.light)
        }
    }
}

struct ContentView: View {
    @EnvironmentObject private var modelManager: ModelManager

    @State private var selectedItem: PhotosPickerItem?
    @State private var inputVideoURL: URL?
    @State private var tracedVideoURL: URL?
    @State private var player: AVPlayer?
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
        ZStack {
            Theme.paper.ignoresSafeArea()

            VStack(spacing: 14) {
                // Editorial Bold Header: GOLF SHOT / TRACER + outlined v1.0.0 pill
                VStack(alignment: .leading, spacing: -6) {
                    Text("GOLF SHOT")
                        .font(.system(size: 40, weight: .black))
                        .foregroundStyle(Theme.ink)
                        .tracking(-1.0)
                    HStack(alignment: .center, spacing: 10) {
                        Text("TRACER")
                            .font(.system(size: 40, weight: .black))
                            .foregroundStyle(Theme.ink)
                            .tracking(-1.0)

                        Button {
                            showModelSheet = true
                        } label: {
                            Text("v\(modelManager.activeVersion)")
                                .font(.system(size: 13, weight: .bold))
                                .foregroundStyle(Theme.ink)
                                .padding(.horizontal, 12)
                                .padding(.vertical, 4)
                                .overlay(
                                    Capsule()
                                        .stroke(Theme.ink, lineWidth: 1.8)
                                )
                        }
                        Spacer()
                    }
                }
                .padding(.top, 4)

                // Outlined Video Preview Frame
                ZStack {
                    RoundedRectangle(cornerRadius: 20)
                        .fill(Color.black)

                    if let player {
                        VideoPlayer(player: player)
                            .clipShape(RoundedRectangle(cornerRadius: 20))
                    } else {
                        VStack(spacing: 10) {
                            Image(systemName: "figure.golf")
                                .font(.system(size: 48, weight: .bold))
                                .foregroundStyle(Theme.safetyOrange)
                            Text("Select a swing video to trace")
                                .font(.subheadline.bold())
                                .foregroundStyle(.white.opacity(0.85))
                        }
                    }

                    if isAnalyzing {
                        VStack(spacing: 8) {
                            ProgressView(value: progress)
                                .progressViewStyle(.linear)
                                .tint(Theme.safetyOrange)
                                .padding(.horizontal, 28)
                            Text(statusText)
                                .font(.caption.bold().monospacedDigit())
                                .foregroundStyle(.white)
                        }
                        .padding()
                        .background(Theme.ink.opacity(0.85), in: RoundedRectangle(cornerRadius: 12))
                    }
                }
                .frame(maxHeight: .infinity)
                .overlay(
                    RoundedRectangle(cornerRadius: 20)
                        .stroke(Theme.ink, lineWidth: 2.5)
                )

                // Outlined Stats Row
                HStack(spacing: 8) {
                    statPill(
                        title: "Carry",
                        value: analysis?.estCarryMeters.map { "~\($0)m" } ?? "—"
                    )
                    statPill(
                        title: "Flight",
                        value: analysis.map { String(format: "%.2fs", $0.flightTimeSec) } ?? "—"
                    )
                    statPill(
                        title: "Frames",
                        value: analysis.map { "\($0.detections.count) pts" } ?? "—"
                    )
                    statPill(
                        title: "Model",
                        value: "v\(modelManager.activeVersion)"
                    )
                }

                if let err = errorMessage ?? modelManager.lastError {
                    Text(err)
                        .font(.caption.bold())
                        .foregroundStyle(.red)
                        .multilineTextAlignment(.center)
                }

                // Bottom Action Buttons (Solid Orange Primary + Outlined Secondary)
                HStack(spacing: 10) {
                    PhotosPicker(selection: $selectedItem, matching: .videos) {
                        Text("Pick Video")
                            .font(.system(size: 16, weight: .heavy))
                            .foregroundStyle(Theme.ink)
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 14)
                            .background(Theme.safetyOrange, in: RoundedRectangle(cornerRadius: 14))
                    }

                    if let url = tracedVideoURL {
                        ShareLink(item: url) {
                            Text("Save / Share")
                                .font(.system(size: 16, weight: .heavy))
                                .foregroundStyle(Theme.ink)
                                .frame(maxWidth: .infinity)
                                .padding(.vertical, 14)
                                .background(Theme.paper, in: RoundedRectangle(cornerRadius: 14))
                                .overlay(
                                    RoundedRectangle(cornerRadius: 14)
                                        .stroke(Theme.ink, lineWidth: 2)
                                )
                        }
                    } else {
                        Button {
                            showModelSheet = true
                        } label: {
                            Text("Save / Share")
                                .font(.system(size: 16, weight: .heavy))
                                .foregroundStyle(Theme.ink.opacity(0.4))
                                .frame(maxWidth: .infinity)
                                .padding(.vertical, 14)
                                .background(Theme.paper, in: RoundedRectangle(cornerRadius: 14))
                                .overlay(
                                    RoundedRectangle(cornerRadius: 14)
                                        .stroke(Theme.ink.opacity(0.4), lineWidth: 2)
                                )
                        }
                        .disabled(true)
                    }
                }
            }
            .padding(18)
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
            Text(title)
                .font(.caption2.bold())
                .foregroundStyle(Theme.ink.opacity(0.65))
            Text(value)
                .font(.subheadline.weight(.black).monospacedDigit())
                .foregroundStyle(Theme.ink)
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 10)
        .background(Theme.paper, in: RoundedRectangle(cornerRadius: 12))
        .overlay(
            RoundedRectangle(cornerRadius: 12)
                .stroke(Theme.ink, lineWidth: 1.8)
        )
    }

    private func handlePickedVideo(_ item: PhotosPickerItem) async {
        errorMessage = nil
        analysis = nil
        tracedVideoURL = nil
        player?.pause()
        player = nil

        do {
            guard let movie = try await item.loadTransferable(type: PickedMovie.self) else {
                selectedItem = nil
                return
            }
            inputVideoURL = movie.url
            player = AVPlayer(url: movie.url)
            isAnalyzing = true
            progress = 0.05
            statusText = "Starting..."

            let mlModel = modelManager.mlModel
            let modelVersion = modelManager.activeVersion
            let teeAnchor = teeAnchorNorm

            let (result, exportedURL) = try await Task.detached(priority: .userInitiated) {
                let analyzer = ShotAnalyzer(mlModel: mlModel, modelVersion: modelVersion)
                let result = try await analyzer.analyze(
                    videoURL: movie.url,
                    teeAnchorNorm: teeAnchor
                ) { p, label in
                    Task { @MainActor in
                        self.progress = p * 0.85
                        self.statusText = label
                    }
                }
                await MainActor.run {
                    self.progress = 0.90
                    self.statusText = "Exporting traced MP4..."
                }
                let exportedURL = try await ShotTracerExporter.export(inputURL: movie.url, analysis: result)
                return (result, exportedURL)
            }.value

            analysis = result
            tracedVideoURL = exportedURL
            player?.pause()
            player = AVPlayer(url: exportedURL)
            player?.play()
            isAnalyzing = false
            selectedItem = nil
        } catch {
            isAnalyzing = false
            selectedItem = nil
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
            let ext = received.file.pathExtension.isEmpty ? "mov" : received.file.pathExtension
            let copy = FileManager.default.temporaryDirectory
                .appendingPathComponent("input-\(UUID().uuidString.prefix(8)).\(ext)")
            try? FileManager.default.removeItem(at: copy)
            try FileManager.default.copyItem(at: received.file, to: copy)
            return Self(url: copy)
        }
    }
}
