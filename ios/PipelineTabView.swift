import SwiftUI
import UniformTypeIdentifiers

struct PipelineTabView: View {
    @EnvironmentObject private var store: AppStore
    @EnvironmentObject private var modelManager: ModelManager

    @State private var showFileImporter = false
    @State private var newModelVersion = "1.1.0"

    var body: some View {
        ScrollView(showsIndicators: false) {
            VStack(alignment: .leading, spacing: 14) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Pipeline")
                        .font(.title2.bold())
                        .foregroundStyle(ObsidianTheme.textPrimary)
                    Text("CoreML · Apple Neural Engine & Render Engine")
                        .font(.caption)
                        .foregroundStyle(ObsidianTheme.textMuted)
                }

                // Tracer Accent Color Picker
                sectionHeader("Tracer Accent")
                HStack(spacing: 14) {
                    ForEach(TracerAccent.allCases) { item in
                        let selected = store.accent == item
                        Button {
                            store.accent = item
                        } label: {
                            HStack(spacing: 6) {
                                Circle()
                                    .fill(item.color)
                                    .frame(width: 14, height: 14)
                                Text(item.name.components(separatedBy: " ").last ?? item.name)
                                    .font(.system(size: 11, weight: .semibold))
                                    .foregroundStyle(selected ? .white : ObsidianTheme.textMuted)
                            }
                            .padding(.horizontal, 10)
                            .padding(.vertical, 7)
                            .background(
                                Capsule()
                                    .fill(selected ? Color.white.opacity(0.15) : Color.white.opacity(0.05))
                            )
                            .overlay(
                                Capsule()
                                    .stroke(selected ? item.color : Color.white.opacity(0.1), lineWidth: 1.2)
                            )
                        }
                        .buttonStyle(.plain)
                    }
                }

                // Group 1: Vision & Tracking
                sectionHeader("Computer Vision & Tracking")
                VStack(spacing: 0) {
                    VStack(alignment: .leading, spacing: 6) {
                        HStack {
                            Text("YOLOv8n Confidence Threshold")
                                .font(.caption.weight(.medium))
                                .foregroundStyle(ObsidianTheme.textPrimary)
                            Spacer()
                            Text(String(format: "%.2f", store.yoloConf))
                                .font(.caption.bold().monospacedDigit())
                                .foregroundStyle(store.accent.color)
                        }
                        Slider(value: $store.yoloConf, in: 0.50...0.98, step: 0.01)
                            .tint(store.accent.color)
                    }
                    .padding(14)

                    Divider().overlay(Color.white.opacity(0.1))

                    VStack(alignment: .leading, spacing: 6) {
                        HStack {
                            Text("Kalman Filter Smoothing")
                                .font(.caption.weight(.medium))
                                .foregroundStyle(ObsidianTheme.textPrimary)
                            Spacer()
                            Text("\(Int(store.kalmanSmooth))%")
                                .font(.caption.bold().monospacedDigit())
                                .foregroundStyle(store.accent.color)
                        }
                        Slider(value: $store.kalmanSmooth, in: 20...100, step: 5)
                            .tint(store.accent.color)
                    }
                    .padding(14)
                }
                .glassCard(cornerRadius: 18)

                // Group 2: Capture & Tracer Rendering
                sectionHeader("Capture & Tracer Rendering")
                VStack(spacing: 0) {
                    HStack {
                        Text("Capture Frame Rate")
                            .font(.caption.weight(.medium))
                            .foregroundStyle(ObsidianTheme.textPrimary)
                        Spacer()
                        HStack(spacing: 4) {
                            ForEach([30, 60, 120], id: \.self) { fps in
                                let active = store.captureFps == fps
                                Button {
                                    store.captureFps = fps
                                } label: {
                                    Text("\(fps)")
                                        .font(.system(size: 11, weight: .semibold).monospacedDigit())
                                        .foregroundStyle(active ? Color.black : ObsidianTheme.textMuted)
                                        .padding(.horizontal, 10)
                                        .padding(.vertical, 5)
                                        .background(
                                            RoundedRectangle(cornerRadius: 8, style: .continuous)
                                                .fill(active ? Color.white : Color.clear)
                                        )
                                }
                                .buttonStyle(.plain)
                            }
                        }
                        .padding(3)
                        .glassSoft(cornerRadius: 10)
                    }
                    .padding(14)

                    Divider().overlay(Color.white.opacity(0.1))

                    VStack(alignment: .leading, spacing: 6) {
                        HStack {
                            Text("Tracer Glow Thickness")
                                .font(.caption.weight(.medium))
                                .foregroundStyle(ObsidianTheme.textPrimary)
                            Spacer()
                            Text(String(format: "%.1f px", store.glowThickness))
                                .font(.caption.bold().monospacedDigit())
                                .foregroundStyle(store.accent.color)
                        }
                        Slider(value: $store.glowThickness, in: 2.0...9.0, step: 0.5)
                            .tint(store.accent.color)
                    }
                    .padding(14)

                    Divider().overlay(Color.white.opacity(0.1))

                    HStack {
                        Text("Measurement Units")
                            .font(.caption.weight(.medium))
                            .foregroundStyle(ObsidianTheme.textPrimary)
                        Spacer()
                        HStack(spacing: 4) {
                            ForEach(MeasurementUnit.allCases, id: \.self) { unit in
                                let active = store.unit == unit
                                Button {
                                    store.unit = unit
                                } label: {
                                    Text(unit == .meters ? "Meters" : "Yards")
                                        .font(.system(size: 11, weight: .semibold))
                                        .foregroundStyle(active ? Color.black : ObsidianTheme.textMuted)
                                        .padding(.horizontal, 10)
                                        .padding(.vertical, 5)
                                        .background(
                                            RoundedRectangle(cornerRadius: 8, style: .continuous)
                                                .fill(active ? Color.white : Color.clear)
                                        )
                                }
                                .buttonStyle(.plain)
                            }
                        }
                        .padding(3)
                        .glassSoft(cornerRadius: 10)
                    }
                    .padding(14)
                }
                .glassCard(cornerRadius: 18)

                // Group 3: CoreML Model Bundle
                sectionHeader("CoreML Model")
                VStack(alignment: .leading, spacing: 10) {
                    HStack {
                        Text("Active Engine")
                            .font(.caption.weight(.medium))
                            .foregroundStyle(ObsidianTheme.textPrimary)
                        Spacer()
                        Text(modelManager.engineStatus)
                            .font(.caption.bold())
                            .foregroundStyle(modelManager.isLoaded ? .green : store.accent.color)
                    }

                    HStack {
                        Text("Version")
                            .font(.caption.weight(.medium))
                            .foregroundStyle(ObsidianTheme.textMuted)
                        Spacer()
                        Text("v\(modelManager.activeVersion) · \(modelManager.activeModelName)")
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(ObsidianTheme.textPrimary)
                    }

                    if let err = modelManager.lastError {
                        Text(err)
                            .font(.caption2)
                            .foregroundStyle(.red)
                    }

                    HStack(spacing: 8) {
                        Button {
                            showFileImporter = true
                        } label: {
                            Text("Import .mlpackage / .mlmodelc")
                                .font(.caption.bold())
                                .foregroundStyle(.white)
                                .frame(maxWidth: .infinity)
                                .padding(.vertical, 9)
                                .glassSoft(cornerRadius: 10)
                        }
                        .buttonStyle(.plain)

                        Button {
                            modelManager.resetToBundledModel()
                        } label: {
                            Text("Reset")
                                .font(.caption.bold())
                                .foregroundStyle(ObsidianTheme.textMuted)
                                .padding(.horizontal, 12)
                                .padding(.vertical, 9)
                                .glassSoft(cornerRadius: 10)
                        }
                        .buttonStyle(.plain)
                    }
                }
                .padding(14)
                .glassCard(cornerRadius: 18)

                // Engine Footer
                HStack {
                    Text("CoreML Runtime")
                    Spacer()
                    Text("Metal 3 · FP16 ANE")
                        .fontWeight(.medium)
                        .foregroundStyle(ObsidianTheme.textPrimary)
                }
                .font(.caption2)
                .foregroundStyle(ObsidianTheme.textMuted)
                .padding(12)
                .glassSoft(cornerRadius: 14)
                .padding(.bottom, 96)
            }
            .padding(.horizontal, 16)
            .padding(.top, 8)
        }
        .fileImporter(
            isPresented: $showFileImporter,
            allowedContentTypes: [.data, .folder],
            allowsMultipleSelection: false
        ) { result in
            if case .success(let urls) = result, let url = urls.first {
                do {
                    try modelManager.installCustomModel(from: url, versionLabel: newModelVersion)
                    store.showToast("Loaded CoreML model v\(newModelVersion)")
                } catch {
                    store.showToast("Model import failed")
                }
            }
        }
    }

    private func sectionHeader(_ text: String) -> some View {
        Text(text.uppercased())
            .font(.system(size: 11, weight: .semibold))
            .tracking(0.8)
            .foregroundStyle(ObsidianTheme.textMuted)
            .padding(.horizontal, 4)
    }
}
