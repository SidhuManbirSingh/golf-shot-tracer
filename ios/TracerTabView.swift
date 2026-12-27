import AVFoundation
import AVKit
import PhotosUI
import SwiftUI

struct TracerTabView: View {
    @EnvironmentObject private var store: AppStore
    @EnvironmentObject private var modelManager: ModelManager

    @State private var selectedItem: PhotosPickerItem?
    @State private var player: AVPlayer?
    @State private var isUsingLiveCam = false
    @State private var liveCamera: ShotTracerCamera?

    @State private var isAnalyzing = false
    @State private var progress: Double = 0
    @State private var statusText = "Ready"
    @State private var errorMessage: String?

    @State private var animStartDate = Date()

    var body: some View {
        ZStack {
            // Full-bleed viewport: Live Camera, Traced/Uploaded Video, or Twilight Range Simulator
            if isUsingLiveCam, let session = liveCamera?.captureSession {
                CameraPreviewView(session: session)
                    .ignoresSafeArea()
            } else if let player {
                VideoPlayer(player: player)
                    .ignoresSafeArea()
            } else {
                RangeTracerCanvas(
                    shot: store.currentShot,
                    accent: store.accent.color,
                    unit: store.unit,
                    showCvKalman: store.showCvKalman,
                    glowThickness: store.glowThickness,
                    yoloConf: store.yoloConf,
                    animStartDate: animStartDate
                )
                .ignoresSafeArea()
                .onTapGesture {
                    store.recordSimulatedShot()
                }
            }

            // Bottom dark vignette for glass readability
            VStack {
                Spacer()
                LinearGradient(
                    colors: [.clear, ObsidianTheme.background.opacity(0.88)],
                    startPoint: .top,
                    endPoint: .bottom
                )
                .frame(height: 280)
                .allowsHitTesting(false)
            }
            .ignoresSafeArea()

            // Main HUD Overlay
            VStack(spacing: 10) {
                // Top Floating Glass HUD Pills
                HStack(spacing: 8) {
                    Button {
                        toggleLiveCamera()
                    } label: {
                        Label(isUsingLiveCam ? "Stop Cam" : "Live Camera", systemImage: "camera.fill")
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundStyle(isUsingLiveCam ? store.accent.color : ObsidianTheme.textPrimary)
                            .padding(.horizontal, 11)
                            .padding(.vertical, 8)
                            .glassPill(stroke: isUsingLiveCam ? store.accent.color.opacity(0.55) : Color.white.opacity(0.12))
                    }
                    .buttonStyle(.plain)

                    PhotosPicker(selection: $selectedItem, matching: .videos) {
                        Label("Upload Video", systemImage: "arrow.up.doc.fill")
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundStyle(ObsidianTheme.textPrimary)
                            .padding(.horizontal, 11)
                            .padding(.vertical, 8)
                            .glassPill()
                    }

                    Spacer()

                    Button {
                        store.showCvKalman.toggle()
                    } label: {
                        HStack(spacing: 5) {
                            Circle()
                                .fill(store.showCvKalman ? store.accent.color : ObsidianTheme.textMuted)
                                .frame(width: 6, height: 6)
                            Text("CV + Kalman")
                                .font(.system(size: 11, weight: .semibold))
                                .foregroundStyle(store.showCvKalman ? store.accent.color : ObsidianTheme.textMuted)
                        }
                        .padding(.horizontal, 11)
                        .padding(.vertical, 8)
                        .glassPill(stroke: store.showCvKalman ? store.accent.color.opacity(0.45) : Color.white.opacity(0.12))
                    }
                    .buttonStyle(.plain)
                }
                .padding(.horizontal, 14)
                .padding(.top, 6)

                Spacer()

                if isAnalyzing {
                    VStack(spacing: 8) {
                        ProgressView(value: progress)
                            .progressViewStyle(.linear)
                            .tint(store.accent.color)
                        Text(statusText)
                            .font(.caption.bold().monospacedDigit())
                            .foregroundStyle(.white)
                    }
                    .padding(14)
                    .glassCard(cornerRadius: 16)
                    .padding(.horizontal, 24)
                }

                if let errorMessage {
                    Text(errorMessage)
                        .font(.caption.bold())
                        .foregroundStyle(.red)
                        .padding(.horizontal, 14)
                        .padding(.vertical, 8)
                        .glassCard(cornerRadius: 12)
                        .padding(.horizontal, 16)
                }

                // Bottom Controls Stack (above FloatingTabBar)
                VStack(spacing: 8) {
                    // 5-Metric Glass Telemetry Bar
                    telemetryBar

                    // Driver Shot Shape Strip
                    HStack(spacing: 6) {
                        ForEach(ShotShape.allCases) { shape in
                            let active = store.selectedShape == shape
                            Button {
                                store.selectedShape = shape
                            } label: {
                                Text(shape.rawValue)
                                    .font(.system(size: 11, weight: .semibold))
                                    .foregroundStyle(active ? .white : ObsidianTheme.textMuted)
                                    .frame(maxWidth: .infinity)
                                    .padding(.vertical, 7)
                                    .background(
                                        RoundedRectangle(cornerRadius: 11, style: .continuous)
                                            .fill(active ? store.accent.color.opacity(0.25) : Color.white.opacity(0.05))
                                    )
                                    .overlay(
                                        RoundedRectangle(cornerRadius: 11, style: .continuous)
                                            .stroke(active ? store.accent.color.opacity(0.65) : Color.clear, lineWidth: 1)
                                    )
                            }
                            .buttonStyle(.plain)
                        }
                    }
                    .padding(6)
                    .glassCard(cornerRadius: 16)

                    // Primary Action Row: Track Shot + Replay + Optional Share MP4
                    HStack(spacing: 8) {
                        Button {
                            if player != nil {
                                player?.pause()
                                player = nil
                            }
                            store.recordSimulatedShot()
                        } label: {
                            Label("Track Shot", systemImage: "play.circle.fill")
                                .font(.subheadline.bold())
                                .foregroundStyle(.white)
                                .frame(maxWidth: .infinity)
                                .padding(.vertical, 13)
                                .background(
                                    LinearGradient(
                                        colors: [store.accent.color, store.accent.color.opacity(0.76)],
                                        startPoint: .topLeading,
                                        endPoint: .bottomTrailing
                                    ),
                                    in: RoundedRectangle(cornerRadius: 16, style: .continuous)
                                )
                                .shadow(color: store.accent.color.opacity(0.35), radius: 12, y: 6)
                        }
                        .buttonStyle(.plain)

                        Button {
                            if let url = store.currentShot?.videoURL {
                                player?.pause()
                                player = AVPlayer(url: url)
                                player?.play()
                            } else {
                                animStartDate = Date()
                            }
                        } label: {
                            Label("Replay", systemImage: "arrow.counterclockwise")
                                .font(.subheadline.bold())
                                .foregroundStyle(ObsidianTheme.textPrimary)
                                .padding(.horizontal, 16)
                                .padding(.vertical, 13)
                                .glassCard(cornerRadius: 16)
                        }
                        .buttonStyle(.plain)

                        if let url = store.currentShot?.videoURL {
                            ShareLink(item: url) {
                                Image(systemName: "square.and.arrow.up")
                                    .font(.subheadline.bold())
                                    .foregroundStyle(ObsidianTheme.textPrimary)
                                    .padding(13)
                                    .glassCard(cornerRadius: 16)
                            }
                        }
                    }
                }
                .padding(.horizontal, 14)
                .padding(.bottom, 84)
            }
        }
        .onChange(of: store.replayTrigger) { _, _ in
            if let url = store.currentShot?.videoURL {
                stopLiveCamera()
                player?.pause()
                player = AVPlayer(url: url)
                player?.play()
            } else {
                player?.pause()
                player = nil
                animStartDate = Date()
            }
        }
        .onChange(of: selectedItem) { _, item in
            guard let item else { return }
            Task { await handlePickedVideo(item) }
        }
        .onDisappear {
            stopLiveCamera()
        }
    }

    private var telemetryBar: some View {
        let s = store.currentShot
        let carryVal = s.map { "\(store.unit.formatDist(Double($0.carryM)))" } ?? "---"
        let totalVal = s.map { "\(store.unit.formatDist(Double($0.totalM)))" } ?? "---"
        let apexVal = s.map { "\(store.unit.formatApex(Double($0.apexM)))" } ?? "---"
        let launchVal = s.map { String(format: "%.1f", $0.launchDeg) } ?? "--.-"
        let hangVal = s.map { String(format: "%.1f", $0.hangSec) } ?? "-.-"

        return HStack(spacing: 0) {
            metricCell(label: "CARRY", value: carryVal, unit: store.unit.distUnit)
            Divider().frame(height: 28).overlay(Color.white.opacity(0.1))
            metricCell(label: "TOTAL", value: totalVal, unit: store.unit.distUnit)
            Divider().frame(height: 28).overlay(Color.white.opacity(0.1))
            metricCell(label: "APEX", value: apexVal, unit: store.unit.apexUnit)
            Divider().frame(height: 28).overlay(Color.white.opacity(0.1))
            metricCell(label: "LAUNCH", value: launchVal, unit: "°")
            Divider().frame(height: 28).overlay(Color.white.opacity(0.1))
            metricCell(label: "HANG", value: hangVal, unit: "s")
        }
        .padding(.vertical, 8)
        .glassCard(cornerRadius: 16)
    }

    private func metricCell(label: String, value: String, unit: String) -> some View {
        VStack(spacing: 2) {
            Text(label)
                .font(.system(size: 8.5, weight: .semibold))
                .foregroundStyle(ObsidianTheme.textMuted)
            HStack(alignment: .firstTextBaseline, spacing: 1) {
                Text(value)
                    .font(.system(size: 15, weight: .bold).monospacedDigit())
                    .foregroundStyle(ObsidianTheme.textPrimary)
                Text(unit)
                    .font(.system(size: 8.5, weight: .semibold))
                    .foregroundStyle(store.accent.color)
            }
        }
        .frame(maxWidth: .infinity)
    }

    private func toggleLiveCamera() {
        if isUsingLiveCam {
            stopLiveCamera()
            store.showToast("Returned to simulator")
            return
        }
        player?.pause()
        player = nil
        let cam = ShotTracerCamera { _, _ in }
        do {
            try cam.configure(targetFps: Double(store.captureFps))
            cam.start()
            liveCamera = cam
            isUsingLiveCam = true
            store.showToast("Live camera @ \(store.captureFps) fps")
        } catch {
            store.showToast("Camera unavailable — using simulator")
        }
    }

    private func stopLiveCamera() {
        liveCamera?.stop()
        liveCamera = nil
        isUsingLiveCam = false
    }

    private func handlePickedVideo(_ item: PhotosPickerItem) async {
        errorMessage = nil
        stopLiveCamera()
        player?.pause()
        player = nil

        do {
            guard let movie = try await item.loadTransferable(type: PickedMovie.self) else {
                selectedItem = nil
                return
            }
            player = AVPlayer(url: movie.url)
            isAnalyzing = true
            progress = 0.05
            statusText = "Starting..."

            let mlModel = modelManager.mlModel
            let modelVersion = modelManager.activeVersion
            let confThresh = Float(1.0 - store.yoloConf) * 0.4 + 0.04
            let kalmanSmooth = store.kalmanSmooth / 100.0
            let tracerUIColor = store.accent.uiColor
            let glowThick = CGFloat(store.glowThickness)
            let showBoxes = store.showCvKalman

            let (result, exportedURL) = try await Task.detached(priority: .userInitiated) {
                let analyzer = ShotAnalyzer(mlModel: mlModel, modelVersion: modelVersion)
                let result = try await analyzer.analyze(
                    videoURL: movie.url,
                    confidenceThreshold: confThresh,
                    kalmanSmoothing: kalmanSmooth
                ) { p, label in
                    Task { @MainActor in
                        self.progress = p * 0.85
                        self.statusText = label
                    }
                }
                await MainActor.run {
                    self.progress = 0.90
                    self.statusText = "Exporting upright traced MP4..."
                }
                let exportedURL = try await ShotTracerExporter.export(
                    inputURL: movie.url,
                    analysis: result,
                    tracerColor: tracerUIColor,
                    glowThickness: glowThick,
                    showBoxes: showBoxes
                )
                return (result, exportedURL)
            }.value

            store.recordAnalyzedShot(from: result, videoURL: exportedURL)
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

struct CameraPreviewView: UIViewRepresentable {
    let session: AVCaptureSession

    func makeUIView(context: Context) -> PreviewUIView {
        let view = PreviewUIView()
        view.previewLayer.session = session
        view.previewLayer.videoGravity = .resizeAspectFill
        return view
    }

    func updateUIView(_ uiView: PreviewUIView, context: Context) {
        uiView.previewLayer.session = session
    }

    final class PreviewUIView: UIView {
        override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
        var previewLayer: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
    }
}

struct RangeTracerCanvas: View {
    let shot: RecordedShot?
    let accent: Color
    let unit: MeasurementUnit
    let showCvKalman: Bool
    let glowThickness: Double
    let yoloConf: Double
    let animStartDate: Date

    var body: some View {
        TimelineView(.animation) { timeline in
            let elapsed = timeline.date.timeIntervalSince(animStartDate)
            let p = min(1.0, max(0.0, elapsed / 2.1))

            Canvas { ctx, size in
                let w = size.width
                let h = size.height
                let horizonY = h * 0.34
                let teeX = w * 0.5
                let teeY = h * 0.64

                // Sky & Fairway Background
                let sky = Gradient(colors: [
                    Color(red: 0.02, green: 0.03, blue: 0.07),
                    Color(red: 0.05, green: 0.09, blue: 0.16),
                    Color(red: 0.09, green: 0.15, blue: 0.24)
                ])
                ctx.fill(
                    Path(CGRect(x: 0, y: 0, width: w, height: horizonY)),
                    with: .linearGradient(sky, startPoint: .zero, endPoint: CGPoint(x: 0, y: horizonY))
                )

                let turf = Gradient(colors: [
                    Color(red: 0.04, green: 0.09, blue: 0.11),
                    Color(red: 0.04, green: 0.12, blue: 0.13),
                    ObsidianTheme.background
                ])
                ctx.fill(
                    Path(CGRect(x: 0, y: horizonY, width: w, height: h - horizonY)),
                    with: .linearGradient(turf, startPoint: CGPoint(x: 0, y: horizonY), endPoint: CGPoint(x: 0, y: h))
                )

                // Fairway Perspective Lines & Target Rings
                for ang in [-1.3, -0.65, 0.0, 0.65, 1.3] {
                    var line = Path()
                    line.move(to: CGPoint(x: teeX + ang * 14, y: horizonY))
                    line.addLine(to: CGPoint(x: teeX + ang * (w * 0.55), y: h))
                    ctx.stroke(line, with: .color(.white.opacity(0.06)), lineWidth: 1)
                }

                for dist in [100.0, 150.0, 200.0, 250.0] {
                    let distM = unit == .yards ? dist / 1.09361 : dist
                    let depth = min(0.95, distM / 280.0)
                    let persp = pow(depth, 0.72)
                    let y = teeY - (teeY - horizonY) * persp
                    let rx = (1 - persp * 0.65) * 44
                    let ry = rx * 0.24
                    let ring = Path(ellipseIn: CGRect(x: teeX - rx, y: y - ry, width: rx * 2, height: ry * 2))
                    ctx.stroke(ring, with: .color(accent.opacity(0.35)), lineWidth: 1.5)
                }

                // Tee Dot
                ctx.fill(Path(ellipseIn: CGRect(x: teeX - 3, y: teeY - 3, width: 6, height: 6)), with: .color(accent))

                guard let shot else { return }
                let steps = 70
                let curSteps = max(1, Int(Double(steps) * p))

                if showCvKalman {
                    var pred = Path()
                    for i in 0...steps {
                        let pt = project(shot: shot, t: Double(i) / Double(steps), w: w, h: h)
                        if i == 0 { pred.move(to: pt) } else { pred.addLine(to: pt) }
                    }
                    ctx.stroke(pred, with: .color(.white.opacity(0.28)), style: StrokeStyle(lineWidth: 1.4, dash: [4, 5]))
                }

                var arc = Path()
                for i in 0...curSteps {
                    let pt = project(shot: shot, t: Double(i) / Double(steps), w: w, h: h)
                    if i == 0 { arc.move(to: pt) } else { arc.addLine(to: pt) }
                }
                ctx.stroke(arc, with: .color(accent.opacity(0.35)), style: StrokeStyle(lineWidth: glowThickness * 2.4, lineCap: .round))
                ctx.stroke(arc, with: .color(accent), style: StrokeStyle(lineWidth: glowThickness, lineCap: .round))
                ctx.stroke(arc, with: .color(.white.opacity(0.8)), style: StrokeStyle(lineWidth: max(1.2, glowThickness * 0.32), lineCap: .round))

                let curPt = project(shot: shot, t: p, w: w, h: h)
                if showCvKalman && p < 1.0 {
                    let box = CGRect(x: curPt.x - 11, y: curPt.y - 11, width: 22, height: 22)
                    ctx.stroke(Path(roundedRect: box, cornerRadius: 5), with: .color(accent), lineWidth: 1.8)
                }
                ctx.fill(Path(ellipseIn: CGRect(x: curPt.x - 4, y: curPt.y - 4, width: 8, height: 8)), with: .color(.white))
            }
        }
    }

    private func project(shot: RecordedShot, t: Double, w: CGFloat, h: CGFloat) -> CGPoint {
        let horizonY = h * 0.34
        let teeX = w * 0.5
        let teeY = h * 0.64
        let z = Double(shot.carryM) * t
        let depth = min(1.0, z / 280.0)
        let persp = pow(depth, 0.72)
        let groundY = teeY - (teeY - horizonY) * persp
        let startLine = shot.curveX < -5 ? 7.0 : (shot.curveX > 5 ? -7.0 : 0.0)
        let lateralM = startLine * t + shot.curveX * (t * t)
        let scaleAtDepth = 1.0 - persp * 0.62
        let x = teeX + lateralM * (w / 72.0) * scaleAtDepth
        let arc = sin(pow(t, 0.84) * .pi)
        let heightPx = (Double(shot.apexM) / 40.0) * (h * 0.28) * arc * (0.78 + 0.22 * (1.0 - persp))
        return CGPoint(x: x, y: groundY - heightPx)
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
