import SwiftUI
import UIKit

enum AppTab: String, CaseIterable {
    case tracer, sessions, share, pipeline

    var title: String {
        switch self {
        case .tracer: return "Tracer"
        case .sessions: return "Sessions"
        case .share: return "Share"
        case .pipeline: return "Pipeline"
        }
    }

    var systemImage: String {
        switch self {
        case .tracer: return "point.topleft.down.curvedto.point.bottomright.up"
        case .sessions: return "chart.bar.fill"
        case .share: return "rectangle.portrait.and.arrow.right"
        case .pipeline: return "slider.horizontal.3"
        }
    }
}

enum TracerAccent: String, CaseIterable, Identifiable {
    case orange, cyan, emerald, gold

    var id: String { rawValue }

    var name: String {
        switch self {
        case .orange: return "Electric Orange"
        case .cyan: return "Cyber Cyan"
        case .emerald: return "Emerald Pro"
        case .gold: return "Solar Gold"
        }
    }

    var color: Color {
        switch self {
        case .orange: return Color(red: 1.00, green: 0.37, blue: 0.10) // #FF5E1A
        case .cyan: return Color(red: 0.00, green: 0.90, blue: 1.00)   // #00E5FF
        case .emerald: return Color(red: 0.06, green: 0.73, blue: 0.51) // #10B981
        case .gold: return Color(red: 0.96, green: 0.62, blue: 0.04)    // #F59E0B
        }
    }

    var uiColor: UIColor {
        switch self {
        case .orange: return UIColor(red: 1.00, green: 0.37, blue: 0.10, alpha: 1.0)
        case .cyan: return UIColor(red: 0.00, green: 0.90, blue: 1.00, alpha: 1.0)
        case .emerald: return UIColor(red: 0.06, green: 0.73, blue: 0.51, alpha: 1.0)
        case .gold: return UIColor(red: 0.96, green: 0.62, blue: 0.04, alpha: 1.0)
        }
    }
}

enum MeasurementUnit: String, CaseIterable {
    case meters = "M"
    case yards = "YDS"

    var badgeText: String { self == .meters ? "METERS" : "YARDS" }
    var distUnit: String { self == .meters ? "m" : "yds" }
    var apexUnit: String { self == .meters ? "m" : "ft" }
    var speedUnit: String { self == .meters ? "km/h" : "mph" }

    func formatDist(_ meters: Double) -> Int {
        self == .yards ? Int((meters * 1.09361).rounded()) : Int(meters.rounded())
    }

    func formatApex(_ meters: Double) -> Int {
        self == .yards ? Int((meters * 3.28084).rounded()) : Int(meters.rounded())
    }

    func formatSpeed(_ kmh: Double) -> Int {
        self == .yards ? Int((kmh * 0.621371).rounded()) : Int(kmh.rounded())
    }

    func formatOffline(_ curveX: Double) -> String {
        let val = formatDist(abs(curveX))
        if val == 0 { return "0\(distUnit)" }
        return "\(val)\(distUnit) \(curveX < 0 ? "L" : "R")"
    }
}

enum ShotShape: String, CaseIterable, Identifiable {
    case straight = "Straight"
    case draw = "Draw"
    case fade = "Fade"
    case stinger = "Stinger"

    var id: String { rawValue }
}

enum ShareCardTheme: String, CaseIterable, Identifiable {
    case midnight = "Midnight Glass"
    case emerald = "Emerald Tour"
    case sunset = "Sunset Pro"

    var id: String { rawValue }
}

struct RecordedShot: Identifiable, Equatable {
    let id: UUID
    let shotNumber: Int
    let shape: ShotShape
    let carryM: Int
    let totalM: Int
    let apexM: Int
    let launchDeg: Double
    let speedKmh: Int
    let hangSec: Double
    let curveX: Double
    let timeLabel: String
    let trackedPoints: Int
    let videoURL: URL?

    static func == (lhs: RecordedShot, rhs: RecordedShot) -> Bool {
        lhs.id == rhs.id
    }
}

@MainActor
final class AppStore: ObservableObject {
    @Published var activeTab: AppTab = .tracer
    @Published var accent: TracerAccent = .orange
    @Published var unit: MeasurementUnit = .meters
    @Published var selectedShape: ShotShape = .draw
    @Published var showCvKalman: Bool = true

    // Pipeline settings
    @Published var yoloConf: Double = 0.85
    @Published var kalmanSmooth: Double = 75
    @Published var captureFps: Int = 60
    @Published var glowThickness: Double = 5.0

    // Share settings
    @Published var cardTheme: ShareCardTheme = .midnight
    @Published var selectedShareShotID: UUID?

    // Active shot & toast
    @Published var currentShot: RecordedShot?
    @Published var replayTrigger: Int = 0
    @Published var toastMessage: String?

    @Published var shots: [RecordedShot] = [
        RecordedShot(id: UUID(), shotNumber: 4, shape: .draw, carryM: 228, totalM: 251, apexM: 31, launchDeg: 11.4, speedKmh: 262, hangSec: 6.1, curveX: -9, timeLabel: "9:32 AM", trackedPoints: 48, videoURL: nil),
        RecordedShot(id: UUID(), shotNumber: 3, shape: .straight, carryM: 218, totalM: 239, apexM: 29, launchDeg: 12.1, speedKmh: 254, hangSec: 5.9, curveX: 2, timeLabel: "9:35 AM", trackedPoints: 44, videoURL: nil),
        RecordedShot(id: UUID(), shotNumber: 2, shape: .fade, carryM: 204, totalM: 222, apexM: 32, launchDeg: 13.0, speedKmh: 246, hangSec: 6.0, curveX: 11, timeLabel: "9:38 AM", trackedPoints: 41, videoURL: nil),
        RecordedShot(id: UUID(), shotNumber: 1, shape: .stinger, carryM: 196, totalM: 229, apexM: 16, launchDeg: 8.4, speedKmh: 259, hangSec: 4.2, curveX: -3, timeLabel: "9:40 AM", trackedPoints: 36, videoURL: nil)
    ]

    init() {
        currentShot = shots.first
        selectedShareShotID = shots.first?.id
    }

    func recordSimulatedShot() {
        let carry: Int
        let total: Int
        let apex: Int
        let launch: Double
        let curve: Double
        let hang: Double
        let speed = Int.random(in: 245...268)

        switch selectedShape {
        case .draw:
            carry = Int.random(in: 218...236)
            total = carry + Int.random(in: 20...28)
            apex = Int.random(in: 28...33)
            launch = Double.random(in: 10.8...12.6)
            hang = Double.random(in: 5.7...6.3)
            curve = -Double.random(in: 7...14)
        case .fade:
            carry = Int.random(in: 202...220)
            total = carry + Int.random(in: 14...22)
            apex = Int.random(in: 29...35)
            launch = Double.random(in: 12.0...13.8)
            hang = Double.random(in: 5.8...6.4)
            curve = Double.random(in: 7...14)
        case .stinger:
            carry = Int.random(in: 190...208)
            total = carry + Int.random(in: 28...38)
            apex = Int.random(in: 14...18)
            launch = Double.random(in: 7.4...9.2)
            hang = Double.random(in: 3.9...4.5)
            curve = Double.random(in: -4...4)
        case .straight:
            carry = Int.random(in: 210...228)
            total = carry + Int.random(in: 18...26)
            apex = Int.random(in: 27...32)
            launch = Double.random(in: 11.0...12.8)
            hang = Double.random(in: 5.6...6.1)
            curve = Double.random(in: -3...3)
        }

        let shot = RecordedShot(
            id: UUID(),
            shotNumber: shots.count + 1,
            shape: selectedShape,
            carryM: carry,
            totalM: total,
            apexM: apex,
            launchDeg: (launch * 10).rounded() / 10,
            speedKmh: speed,
            hangSec: (hang * 10).rounded() / 10,
            curveX: (curve * 10).rounded() / 10,
            timeLabel: Self.shortNow(),
            trackedPoints: Int.random(in: 38...56),
            videoURL: nil
        )
        prependShot(shot)
    }

    func clearAllSessions() {
        shots.removeAll()
        currentShot = nil
        selectedShareShotID = nil
        replayTrigger += 1
        showToast("All sessions cleared")
    }

    func deleteShot(_ shot: RecordedShot) {
        shots.removeAll { $0.id == shot.id }
        if currentShot?.id == shot.id {
            currentShot = shots.first
        }
        if selectedShareShotID == shot.id {
            selectedShareShotID = shots.first?.id
        }
    }

    func recordAnalyzedShot(from analysis: ShotAnalysis, videoURL: URL) {
        let shape = ShotShape(rawValue: analysis.shotShape) ?? .straight
        let hasValidTrack = analysis.estCarryMeters != nil && analysis.detections.count >= 4
        let carry = analysis.estCarryMeters ?? 0
        let total = analysis.estTotalMeters ?? carry
        let apex = analysis.estApexMeters ?? 0
        let launch = analysis.launchAngleDeg ?? 0.0
        let speed = analysis.ballSpeedKmh ?? 0
        let hang = (analysis.flightTimeSec * 10).rounded() / 10

        let shot = RecordedShot(
            id: UUID(),
            shotNumber: shots.count + 1,
            shape: shape,
            carryM: carry,
            totalM: total,
            apexM: apex,
            launchDeg: launch,
            speedKmh: speed,
            hangSec: hang,
            curveX: analysis.curveMeters,
            timeLabel: Self.shortNow(),
            trackedPoints: analysis.detections.count,
            videoURL: videoURL
        )
        shots.insert(shot, at: 0)
        currentShot = shot
        selectedShareShotID = shot.id
        replayTrigger += 1
        if hasValidTrack {
            showToast("Shot #\(shot.shotNumber) · \(unit.formatDist(Double(carry)))\(unit.distUnit) carry (\(analysis.detections.count) pts · ANE: \(analysis.coremlHitCount))")
        } else {
            showToast("No ball arc detected (\(analysis.detections.count) pts · ANE: \(analysis.coremlHitCount))")
        }
    }

    func prependShot(_ shot: RecordedShot) {
        shots.insert(shot, at: 0)
        currentShot = shot
        selectedShareShotID = shot.id
        replayTrigger += 1
        showToast("Shot #\(shot.shotNumber) · \(unit.formatDist(Double(shot.carryM)))\(unit.distUnit) carry")
    }

    func replayInTracer(_ shot: RecordedShot) {
        currentShot = shot
        selectedShareShotID = shot.id
        activeTab = .tracer
        replayTrigger += 1
        showToast("Replaying Shot #\(shot.shotNumber) (\(unit.formatDist(Double(shot.carryM))) \(unit.distUnit) carry)")
    }

    func showToast(_ message: String) {
        toastMessage = message
        Task { @MainActor in
            try? await Task.sleep(nanoseconds: 2_400_000_000)
            if self.toastMessage == message {
                self.toastMessage = nil
            }
        }
    }

    private static func shortNow() -> String {
        let df = DateFormatter()
        df.timeStyle = .short
        return df.string(from: Date())
    }
}
