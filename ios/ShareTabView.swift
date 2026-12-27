import SwiftUI

struct ShareTabView: View {
    @EnvironmentObject private var store: AppStore
    @State private var exportedImageURL: URL?

    private var selectedShot: RecordedShot? {
        store.shots.first(where: { $0.id == store.selectedShareShotID }) ?? store.shots.first
    }

    var body: some View {
        VStack(spacing: 12) {
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Share Card")
                        .font(.title2.bold())
                        .foregroundStyle(ObsidianTheme.textPrimary)
                    Text("9:16 Story-ready telemetry export")
                        .font(.caption)
                        .foregroundStyle(ObsidianTheme.textMuted)
                }
                Spacer()
                if !store.shots.isEmpty {
                    Picker("Shot", selection: Binding(
                        get: { store.selectedShareShotID ?? store.shots.first?.id ?? UUID() },
                        set: { store.selectedShareShotID = $0 }
                    )) {
                        ForEach(store.shots) { shot in
                            Text("Shot #\(shot.shotNumber) · \(store.unit.formatDist(Double(shot.carryM)))\(store.unit.distUnit)")
                                .tag(shot.id)
                        }
                    }
                    .pickerStyle(.menu)
                    .tint(.white)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 4)
                    .glassSoft(cornerRadius: 12)
                }
            }

            // Theme Selector Pills
            HStack(spacing: 6) {
                ForEach(ShareCardTheme.allCases) { theme in
                    let active = store.cardTheme == theme
                    Button {
                        store.cardTheme = theme
                        exportedImageURL = nil
                    } label: {
                        Text(theme.rawValue)
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundStyle(active ? Color.black : ObsidianTheme.textPrimary.opacity(0.85))
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 8)
                            .background(
                                RoundedRectangle(cornerRadius: 12, style: .continuous)
                                    .fill(active ? Color.white : Color.white.opacity(0.06))
                            )
                    }
                    .buttonStyle(.plain)
                }
            }

            // 9:16 Card Preview
            if let shot = selectedShot {
                ShotShareCardView(
                    shot: shot,
                    theme: store.cardTheme,
                    accent: store.accent,
                    unit: store.unit
                )
                .aspectRatio(9.0 / 16.0, contentMode: .fit)
                .clipShape(RoundedRectangle(cornerRadius: 20, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 20, style: .continuous)
                        .stroke(Color.white.opacity(0.16), lineWidth: 1)
                )
                .shadow(color: .black.opacity(0.5), radius: 20, y: 8)
                .frame(maxHeight: .infinity)
            }

            // Export / Share PNG
            if let shot = selectedShot {
                HStack(spacing: 10) {
                    Button {
                        renderAndPreparePNG(shot: shot)
                    } label: {
                        Label("Render PNG", systemImage: "square.and.arrow.down")
                            .font(.subheadline.bold())
                            .foregroundStyle(.white)
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 13)
                            .background(
                                LinearGradient(
                                    colors: [store.accent.color, store.accent.color.opacity(0.75)],
                                    startPoint: .topLeading,
                                    endPoint: .bottomTrailing
                                ),
                                in: RoundedRectangle(cornerRadius: 16, style: .continuous)
                            )
                    }
                    .buttonStyle(.plain)

                    if let url = exportedImageURL {
                        ShareLink(item: url) {
                            Image(systemName: "square.and.arrow.up")
                                .font(.subheadline.bold())
                                .foregroundStyle(.white)
                                .padding(13)
                                .glassCard(cornerRadius: 16)
                        }
                    }
                }
                .padding(.bottom, 82)
            }
        }
        .padding(.horizontal, 16)
        .padding(.top, 8)
    }

    @MainActor
    private func renderAndPreparePNG(shot: RecordedShot) {
        let card = ShotShareCardView(
            shot: shot,
            theme: store.cardTheme,
            accent: store.accent,
            unit: store.unit
        )
        .frame(width: 360, height: 640)

        let renderer = ImageRenderer(content: card)
        renderer.scale = 3.0 // 1080x1920 crisp Story export
        if let uiImage = renderer.uiImage, let data = uiImage.pngData() {
            let outURL = FileManager.default.temporaryDirectory
                .appendingPathComponent("GolfShotTracer_Shot\(shot.shotNumber).png")
            try? data.write(to: outURL)
            exportedImageURL = outURL
            store.showToast("1080x1920 PNG ready to share")
        }
    }
}

struct ShotShareCardView: View {
    let shot: RecordedShot
    let theme: ShareCardTheme
    let accent: TracerAccent
    let unit: MeasurementUnit

    private var palette: (bg1: Color, bg2: Color, accent: Color) {
        switch theme {
        case .midnight:
            return (Color(red: 0.027, green: 0.043, blue: 0.078), Color(red: 0.067, green: 0.110, blue: 0.200), accent.color)
        case .emerald:
            return (Color(red: 0.016, green: 0.071, blue: 0.055), Color(red: 0.043, green: 0.161, blue: 0.125), Color(red: 0.06, green: 0.73, blue: 0.51))
        case .sunset:
            return (Color(red: 0.094, green: 0.035, blue: 0.051), Color(red: 0.173, green: 0.075, blue: 0.094), Color(red: 0.96, green: 0.62, blue: 0.04))
        }
    }

    var body: some View {
        ZStack {
            LinearGradient(colors: [palette.bg1, palette.bg2], startPoint: .topLeading, endPoint: .bottomTrailing)

            Circle()
                .fill(palette.accent.opacity(0.24))
                .blur(radius: 65)
                .frame(width: 240, height: 240)
                .offset(y: -40)

            VStack(alignment: .leading, spacing: 14) {
                Text("GOLF SHOT TRACER · iOS")
                    .font(.system(size: 10, weight: .bold))
                    .tracking(1.2)
                    .foregroundStyle(.white.opacity(0.65))

                Text("Driver · \(shot.shape.rawValue)")
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(.white)
                    .padding(.horizontal, 12)
                    .padding(.vertical, 6)
                    .background(Color.white.opacity(0.10), in: Capsule())

                VStack(alignment: .leading, spacing: 2) {
                    Text("\(unit.formatDist(Double(shot.carryM)))")
                        .font(.system(size: 66, weight: .heavy).monospacedDigit())
                        .foregroundStyle(.white)
                    Text("\(unit.distUnit.uppercased()) CARRY · \(unit.formatDist(Double(shot.totalM))) \(unit.distUnit.uppercased()) TOTAL")
                        .font(.system(size: 13, weight: .bold))
                        .foregroundStyle(palette.accent)
                }

                // Glowing Vector Trajectory Box
                GeometryReader { geo in
                    ZStack {
                        RoundedRectangle(cornerRadius: 16, style: .continuous)
                            .fill(Color.white.opacity(0.04))
                            .overlay(
                                RoundedRectangle(cornerRadius: 16, style: .continuous)
                                    .stroke(Color.white.opacity(0.12), lineWidth: 1)
                            )

                        Canvas { ctx, size in
                            let gY = size.height - 26
                            let sx: CGFloat = 24
                            let ex: CGFloat = size.width - 24

                            var ground = Path()
                            ground.move(to: CGPoint(x: 16, y: gY))
                            ground.addLine(to: CGPoint(x: size.width - 16, y: gY))
                            ctx.stroke(ground, with: .color(.white.opacity(0.16)), lineWidth: 1)

                            let peakH = min(size.height - 54, (CGFloat(shot.apexM) / 38.0) * (size.height - 48))
                            var arc = Path()
                            for i in 0...60 {
                                let t = CGFloat(i) / 60.0
                                let px = sx + (ex - sx) * t
                                let py = gY - sin(pow(t, 0.85) * .pi) * peakH
                                if i == 0 { arc.move(to: CGPoint(x: px, y: py)) }
                                else { arc.addLine(to: CGPoint(x: px, y: py)) }
                            }
                            ctx.stroke(arc, with: .color(palette.accent.opacity(0.35)), lineWidth: 10)
                            ctx.stroke(arc, with: .color(palette.accent), lineWidth: 4)
                            ctx.stroke(arc, with: .color(.white.opacity(0.85)), lineWidth: 1.5)

                            let ax = sx + (ex - sx) * 0.56
                            let ay = gY - peakH
                            ctx.fill(Path(ellipseIn: CGRect(x: ax - 4, y: ay - 4, width: 8, height: 8)), with: .color(.white))
                        }

                        VStack {
                            Text("APEX \(unit.formatApex(Double(shot.apexM))) \(unit.apexUnit.uppercased())")
                                .font(.system(size: 10, weight: .bold))
                                .foregroundStyle(.white)
                                .padding(.top, 12)
                            Spacer()
                        }
                    }
                    .frame(width: geo.size.width, height: geo.size.height)
                }

                // Bottom 3 Telemetry Pills
                HStack(spacing: 8) {
                    cardPill(k: "APEX", v: "\(unit.formatApex(Double(shot.apexM))) \(unit.apexUnit)")
                    cardPill(k: "LAUNCH", v: "\(String(format: "%.1f", shot.launchDeg))°")
                    cardPill(k: "HANG", v: "\(String(format: "%.1f", shot.hangSec))s")
                }

                Text("BALL SPEED \(unit.formatSpeed(Double(shot.speedKmh))) \(unit.speedUnit.uppercased()) · APPLE NEURAL ENGINE")
                    .font(.system(size: 9, weight: .semibold))
                    .foregroundStyle(.white.opacity(0.45))
            }
            .padding(22)
        }
    }

    private func cardPill(k: String, v: String) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(k)
                .font(.system(size: 8.5, weight: .semibold))
                .foregroundStyle(.white.opacity(0.55))
            Text(v)
                .font(.system(size: 14, weight: .bold).monospacedDigit())
                .foregroundStyle(.white)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(10)
        .background(Color.white.opacity(0.07), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .stroke(Color.white.opacity(0.14), lineWidth: 1)
        )
    }
}
