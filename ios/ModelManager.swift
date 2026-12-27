import CoreML
import Foundation

/// Metadata describing a versioned golf ball detection model.
struct ModelManifest: Codable {
    let version: String
    let name: String
    let activeOnnx: String?
    let activeCoreML: String?
    let inputSize: Int
    let description: String?
}

/// Manages versioned CoreML model loading and hot-swapping (v1.0.0 bundled -> Documents/Models/ updates).
@MainActor
final class ModelManager: ObservableObject {
    @Published private(set) var activeVersion: String = "1.0.0"
    @Published private(set) var activeModelName: String = "GolfBallDetector"
    @Published private(set) var isLoaded: Bool = false
    @Published private(set) var engineStatus: String = "Classical CV + Kalman"
    @Published private(set) var lastError: String?

    private(set) var mlModel: MLModel?

    private var customModelsDir: URL {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        return docs.appendingPathComponent("Models", isDirectory: true)
    }

    init() {
        loadActiveModel()
    }

    func loadActiveModel() {
        lastError = nil
        let manifest = loadManifest()
        activeVersion = manifest?.version ?? "1.0.0"
        activeModelName = manifest?.name ?? "yolo26n_golfball"

        let config = MLModelConfiguration()
        config.computeUnits = .all // Apple Neural Engine + GPU + CPU

        // 1) Prefer hot-swapped model in Documents/Models/ (for easy updates without rebuilding)
        if let customURL = findCustomModelURL() {
            do {
                let compiledURL: URL
                if customURL.pathExtension == "mlpackage" || customURL.pathExtension == "mlmodel" {
                    compiledURL = try MLModel.compileModel(at: customURL)
                } else {
                    compiledURL = customURL
                }
                mlModel = try MLModel(contentsOf: compiledURL, configuration: config)
                isLoaded = true
                engineStatus = "CoreML · Apple Neural Engine"
                return
            } catch {
                lastError = "Custom model load failed, falling back to Classical CV: \(error.localizedDescription)"
            }
        }

        // 2) Fall back to bundled v1.0.0 CoreML model (.mlmodelc or .mlpackage)
        let resourceName = (manifest?.activeCoreML ?? "GolfBallDetector.mlmodelc")
            .replacingOccurrences(of: ".mlmodelc", with: "")
            .replacingOccurrences(of: ".mlpackage", with: "")

        if let bundleURL = Bundle.main.url(forResource: resourceName, withExtension: "mlmodelc")
            ?? Bundle.main.url(forResource: resourceName, withExtension: "mlmodelc", subdirectory: "Models") {
            do {
                mlModel = try MLModel(contentsOf: bundleURL, configuration: config)
                isLoaded = true
                engineStatus = "CoreML · Apple Neural Engine"
            } catch {
                lastError = "Bundled model error: \(error.localizedDescription)"
                isLoaded = false
                engineStatus = "Classical CV + Kalman"
            }
        } else {
            // Classical CV + 3-frame top-hat + Kalman works out-of-the-box without a bundled .mlmodelc
            mlModel = nil
            isLoaded = false
            engineStatus = "Classical CV + Kalman"
        }
    }

    /// Import a new .mlpackage / .mlmodelc / .mlmodel file picked by the user to swap versions on-device.
    func installCustomModel(from sourceURL: URL, versionLabel: String) throws {
        let fm = FileManager.default
        try fm.createDirectory(at: customModelsDir, withIntermediateDirectories: true)

        let accessing = sourceURL.startAccessingSecurityScopedResource()
        defer { if accessing { sourceURL.stopAccessingSecurityScopedResource() } }

        let ext = sourceURL.pathExtension.isEmpty ? "mlpackage" : sourceURL.pathExtension
        let destURL = customModelsDir.appendingPathComponent("GolfBallDetector_custom.\(ext)")
        if fm.fileExists(atPath: destURL.path) {
            try fm.removeItem(at: destURL)
        }
        try fm.copyItem(at: sourceURL, to: destURL)

        let updatedManifest = ModelManifest(
            version: versionLabel,
            name: sourceURL.deletingPathExtension().lastPathComponent,
            activeOnnx: nil,
            activeCoreML: destURL.lastPathComponent,
            inputSize: 640,
            description: "User-swapped on-device CoreML model"
        )
        let manifestURL = customModelsDir.appendingPathComponent("model_manifest.json")
        let data = try JSONEncoder().encode(updatedManifest)
        try data.write(to: manifestURL)

        loadActiveModel()
    }

    /// Reset back to the bundled v1.0.0 model.
    func resetToBundledModel() {
        try? FileManager.default.removeItem(at: customModelsDir)
        loadActiveModel()
    }

    private func loadManifest() -> ModelManifest? {
        let customManifest = customModelsDir.appendingPathComponent("model_manifest.json")
        if let data = try? Data(contentsOf: customManifest),
           let decoded = try? JSONDecoder().decode(ModelManifest.self, from: data) {
            return decoded
        }
        if let bundledURL = Bundle.main.url(forResource: "model_manifest", withExtension: "json"),
           let data = try? Data(contentsOf: bundledURL),
           let decoded = try? JSONDecoder().decode(ModelManifest.self, from: data) {
            return decoded
        }
        return nil
    }

    private func findCustomModelURL() -> URL? {
        let fm = FileManager.default
        guard let items = try? fm.contentsOfDirectory(at: customModelsDir, includingPropertiesForKeys: nil) else {
            return nil
        }
        return items.first {
            ["mlmodelc", "mlpackage", "mlmodel"].contains($0.pathExtension.lowercased())
        }
    }
}
