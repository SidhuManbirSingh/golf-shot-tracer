import AVFoundation
import SwiftUI

struct SessionsTabView: View {
    @EnvironmentObject private var store: AppStore
    @State private var showClearConfirm = false

    private var avgCarry: Int {
        guard !store.shots.isEmpty else { return 0 }
        let sum = store.shots.reduce(0) { $0 + $1.carryM }
        return store.unit.formatDist(Double(sum) / Double(store.shots.count))
    }

    private var maxCarry: Int {
        let best = store.shots.map(\.carryM).max() ?? 0
        return store.unit.formatDist(Double(best))
    }

    private var avgTotal: Int {
        guard !store.shots.isEmpty else { return 0 }
        let sum = store.shots.reduce(0) { $0 + $1.totalM }
        return store.unit.formatDist(Double(sum) / Double(store.shots.count))
    }

    var body: some View {
        VStack(spacing: 12) {
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Sessions")
                        .font(.title2.bold())
                        .foregroundStyle(ObsidianTheme.textPrimary)
                    Text("Tap any shot to replay in Tracer")
                        .font(.caption)
                        .foregroundStyle(ObsidianTheme.textMuted)
                }
                Spacer()

                if !store.shots.isEmpty {
                    Button {
                        showClearConfirm = true
                    } label: {
                        Label("Clear", systemImage: "trash")
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundStyle(.red.opacity(0.95))
                            .padding(.horizontal, 10)
                            .padding(.vertical, 5)
                            .glassSoft(cornerRadius: 999)
                    }
                    .buttonStyle(.plain)
                }

                Text(store.unit.badgeText)
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(ObsidianTheme.textPrimary.opacity(0.85))
                    .padding(.horizontal, 10)
                    .padding(.vertical, 5)
                    .glassSoft(cornerRadius: 999)
            }

            // 4-Card Summary Bento Grid
            LazyVGrid(columns: [GridItem(.flexible(), spacing: 8), GridItem(.flexible(), spacing: 8)], spacing: 8) {
                bentoCard(title: "Avg Carry", value: "\(avgCarry)\(store.unit.distUnit)", accentHighlight: false)
                bentoCard(title: "Max Carry", value: "\(maxCarry)\(store.unit.distUnit)", accentHighlight: true)
                bentoCard(title: "Avg Total", value: "\(avgTotal)\(store.unit.distUnit)", accentHighlight: false)
                bentoCard(title: "Total Shots", value: "\(store.shots.count)", accentHighlight: false)
            }

            // Scrollable Shot History List
            if store.shots.isEmpty {
                VStack(spacing: 10) {
                    Spacer()
                    Image(systemName: "figure.golf")
                        .font(.system(size: 36, weight: .semibold))
                        .foregroundStyle(ObsidianTheme.textMuted.opacity(0.6))
                    Text("No sessions yet")
                        .font(.subheadline.bold())
                        .foregroundStyle(ObsidianTheme.textPrimary.opacity(0.85))
                    Text("Upload a swing video or tap Track Shot in Tracer.")
                        .font(.caption)
                        .foregroundStyle(ObsidianTheme.textMuted)
                        .multilineTextAlignment(.center)
                    Spacer()
                }
                .padding(.bottom, 80)
            } else {
                ScrollView(showsIndicators: false) {
                    LazyVStack(spacing: 8) {
                        ForEach(store.shots) { shot in
                            Button {
                                store.replayInTracer(shot)
                            } label: {
                                shotRow(shot)
                            }
                            .buttonStyle(.plain)
                            .contextMenu {
                                Button(role: .destructive) {
                                    store.deleteShot(shot)
                                } label: {
                                    Label("Delete Shot", systemImage: "trash")
                                }
                            }
                        }
                    }
                    .padding(.bottom, 90)
                }
            }
        }
        .padding(.horizontal, 16)
        .padding(.top, 8)
        .confirmationDialog(
            "Clear all sessions?",
            isPresented: $showClearConfirm,
            titleVisibility: .visible
        ) {
            Button("Clear All (\(store.shots.count))", role: .destructive) {
                store.clearAllSessions()
            }
            Button("Cancel", role: .cancel) {}
        }
    }

    private func bentoCard(title: String, value: String, accentHighlight: Bool) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title)
                .font(.system(size: 11, weight: .medium))
                .foregroundStyle(ObsidianTheme.textMuted)
            Text(value)
                .font(.system(size: 20, weight: .bold).monospacedDigit())
                .foregroundStyle(accentHighlight ? store.accent.color : ObsidianTheme.textPrimary)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(12)
        .glassCard(cornerRadius: 16)
    }

    private func shotRow(_ shot: RecordedShot) -> some View {
        VStack(spacing: 8) {
            HStack(alignment: .top, spacing: 10) {
                // Only show video thumbnail when this shot came from an uploaded video
                if let url = shot.videoURL {
                    VideoThumbnailView(url: url)
                        .frame(width: 64, height: 84)
                        .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                        .overlay(
                            RoundedRectangle(cornerRadius: 10, style: .continuous)
                                .stroke(Color.white.opacity(0.18), lineWidth: 1)
                        )
                        .overlay(
                            Image(systemName: "play.fill")
                                .font(.system(size: 14, weight: .bold))
                                .foregroundStyle(.white)
                                .padding(6)
                                .background(Color.black.opacity(0.55), in: Circle())
                        )
                }

                VStack(spacing: 8) {
                    HStack {
                        HStack(spacing: 8) {
                            Text("Shot #\(shot.shotNumber)")
                                .font(.subheadline.bold())
                                .foregroundStyle(ObsidianTheme.textPrimary)
                            Text("\(shot.shape.rawValue) · \(store.unit.formatOffline(shot.curveX))")
                                .font(.system(size: 10, weight: .semibold))
                                .foregroundStyle(ObsidianTheme.textPrimary.opacity(0.9))
                                .padding(.horizontal, 8)
                                .padding(.vertical, 3)
                                .background(Color.white.opacity(0.10), in: Capsule())
                        }
                        Spacer()
                        Text(shot.timeLabel)
                            .font(.system(size: 11).monospacedDigit())
                            .foregroundStyle(ObsidianTheme.textMuted)
                    }

                    Divider().overlay(Color.white.opacity(0.10))

                    HStack {
                        metricCol(title: "Carry", value: shot.carryM > 0 ? "\(store.unit.formatDist(Double(shot.carryM)))" : "—", unit: shot.carryM > 0 ? store.unit.distUnit : "", color: store.accent.color)
                        Spacer()
                        metricCol(title: "Total", value: shot.totalM > 0 ? "\(store.unit.formatDist(Double(shot.totalM)))" : "—", unit: shot.totalM > 0 ? store.unit.distUnit : "", color: ObsidianTheme.textPrimary)
                        Spacer()
                        metricCol(title: "Apex", value: shot.apexM > 0 ? "\(store.unit.formatApex(Double(shot.apexM)))" : "—", unit: shot.apexM > 0 ? store.unit.apexUnit : "", color: ObsidianTheme.textPrimary)
                    }
                }
            }

            HStack {
                Text("Launch \(shot.launchDeg > 0 ? String(format: "%.1f°", shot.launchDeg) : "—")")
                Spacer()
                Text("Ball Spd \(shot.speedKmh > 0 ? "\(store.unit.formatSpeed(Double(shot.speedKmh))) \(store.unit.speedUnit)" : "—")")
                Spacer()
                Text("Hang \(String(format: "%.1f", shot.hangSec))s")
                if shot.videoURL != nil {
                    Spacer()
                    Text("\(shot.trackedPoints) pts")
                        .foregroundStyle(store.accent.color)
                }
            }
            .font(.system(size: 11, weight: .medium).monospacedDigit())
            .foregroundStyle(ObsidianTheme.textMuted)
        }
        .padding(12)
        .glassCard(cornerRadius: 16)
    }

    private func metricCol(title: String, value: String, unit: String, color: Color) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title)
                .font(.system(size: 10))
                .foregroundStyle(ObsidianTheme.textMuted)
            HStack(alignment: .firstTextBaseline, spacing: 2) {
                Text(value)
                    .font(.headline.bold().monospacedDigit())
                    .foregroundStyle(color)
                if !unit.isEmpty {
                    Text(unit)
                        .font(.system(size: 10, weight: .semibold))
                        .foregroundStyle(ObsidianTheme.textMuted)
                }
            }
        }
    }
}

/// Async thumbnail preview rendered from an uploaded/traced video URL.
struct VideoThumbnailView: View {
    let url: URL
    @State private var image: UIImage?

    var body: some View {
        ZStack {
            Color.black.opacity(0.6)
            if let image {
                Image(uiImage: image)
                    .resizable()
                    .scaledToFill()
            } else {
                Image(systemName: "film")
                    .font(.caption)
                    .foregroundStyle(.white.opacity(0.5))
            }
        }
        .task(id: url) {
            let generated = await Task.detached(priority: .utility) { () -> UIImage? in
                let asset = AVAsset(url: url)
                let gen = AVAssetImageGenerator(asset: asset)
                gen.appliesPreferredTrackTransform = true
                gen.maximumSize = CGSize(width: 180, height: 240)
                let time = CMTime(seconds: 0.4, preferredTimescale: 600)
                guard let cg = try? gen.copyCGImage(at: time, actualTime: nil) else { return nil }
                return UIImage(cgImage: cg)
            }.value
            self.image = generated
        }
    }
}
