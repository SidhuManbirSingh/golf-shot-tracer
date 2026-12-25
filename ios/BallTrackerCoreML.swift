import CoreGraphics
import CoreML
import Foundation
import Vision

/// CoreML + Kalman filter golf ball tracker for Apple Neural Engine execution.
final class BallTrackerCoreML {
    struct Detection {
        let centerNorm: CGPoint
        let confidence: Float
    }

    struct KinematicState {
        var x: Double
        var y: Double
        var vx: Double
        var vy: Double
        var gravityAy: Double = 0.00055
    }

    private let vnModel: VNCoreMLModel
    private(set) var trajectory: [CGPoint] = []
    private var state: KinematicState?

    init(mlModel: MLModel) throws {
        self.vnModel = try VNCoreMLModel(for: mlModel)
    }

    func reset(teeAnchorNorm: CGPoint? = nil) {
        trajectory.removeAll()
        if let tee = teeAnchorNorm {
            state = KinematicState(x: tee.x, y: tee.y, vx: 0.0, vy: -0.012)
            trajectory.append(tee)
        } else {
            state = nil
        }
    }

    /// Run CoreML inference inside a normalized ROI centered around the predicted ball position.
    func processFrame(pixelBuffer: CVPixelBuffer, roiNorm: CGRect = CGRect(x: 0, y: 0, width: 1, height: 1)) throws -> Detection? {
        let request = VNCoreMLRequest(model: vnModel)
        request.regionOfInterest = roiNorm
        request.imageCropAndScaleOption = .scaleFit

        let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: .up, options: [:])
        try handler.perform([request])

        guard let observations = request.results as? [VNRecognizedObjectObservation],
              let best = observations.max(by: { $0.confidence < $1.confidence }),
              best.confidence >= 0.15 else {
            predictStepOnly()
            return nil
        }

        // Convert Vision bottom-left origin to top-left normalized coordinates
        let box = best.boundingBox
        let pt = CGPoint(x: box.midX, y: 1.0 - box.midY)
        updateState(with: pt)
        return Detection(centerNorm: pt, confidence: best.confidence)
    }

    private func predictStepOnly() {
        guard var s = state else { return }
        s.x += s.vx
        s.y += s.vy + 0.5 * s.gravityAy
        s.vy += s.gravityAy
        state = s
    }

    private func updateState(with pt: CGPoint) {
        guard var s = state else {
            state = KinematicState(x: pt.x, y: pt.y, vx: 0.0, vy: -0.012)
            trajectory.append(pt)
            return
        }
        let alpha = 0.65
        s.vx = (1.0 - alpha) * s.vx + alpha * (pt.x - s.x)
        s.vy = (1.0 - alpha) * (s.vy + s.gravityAy) + alpha * (pt.y - s.y)
        s.x = pt.x
        s.y = pt.y
        state = s
        trajectory.append(pt)
    }
}
