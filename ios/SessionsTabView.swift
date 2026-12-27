import SwiftUI

struct SessionsTabView: View {
    @EnvironmentObject private var store: AppStore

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
            ScrollView(showsIndicators: false) {
                LazyVStack(spacing: 8) {
                    ForEach(store.shots) { shot in
                        Button {
                            store.replayInTracer(shot)
                        } label: {
                            shotRow(shot)
                        }
                        .buttonStyle(.plain)
                    }
                }
                .padding(.bottom, 90)
            }
        }
        .padding(.horizontal, 16)
        .padding(.top, 8)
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
                metricCol(title: "Carry", value: "\(store.unit.formatDist(Double(shot.carryM)))", unit: store.unit.distUnit, color: store.accent.color)
                Spacer()
                metricCol(title: "Total", value: "\(store.unit.formatDist(Double(shot.totalM)))", unit: store.unit.distUnit, color: ObsidianTheme.textPrimary)
                Spacer()
                metricCol(title: "Apex", value: "\(store.unit.formatApex(Double(shot.apexM)))", unit: store.unit.apexUnit, color: ObsidianTheme.textPrimary)
            }

            HStack {
                Text("Launch \(String(format: "%.1f", shot.launchDeg))°")
                Spacer()
                Text("Ball Spd \(store.unit.formatSpeed(Double(shot.speedKmh))) \(store.unit.speedUnit)")
                Spacer()
                Text("Hang \(String(format: "%.1f", shot.hangSec))s")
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
                Text(unit)
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(ObsidianTheme.textMuted)
            }
        }
    }
}
