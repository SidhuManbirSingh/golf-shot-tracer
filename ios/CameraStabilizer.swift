import CoreGraphics
import Foundation
import Vision

/// Cumulative translational camera stabilization using Apple Vision on GPU/ANE.
final class CameraStabilizer {
    /// Cumulative pan offset from frame 0 in normalized coordinates (dxNorm, dyNorm).
    static func computeOffsets(frames: [CGImage]) -> [CGPoint] {
        guard !frames.isEmpty else { return [] }
        var offsets: [CGPoint] = [.zero]
        var cumX: CGFloat = 0
        var cumY: CGFloat = 0

        for t in 1..<frames.count {
            let prev = frames[t - 1]
            let curr = frames[t]
            let request = VNTranslationalImageRegistrationRequest(targetedCGImage: prev, options: [:])
            let handler = VNImageRequestHandler(cgImage: curr, orientation: .up, options: [:])
            do {
                try handler.perform([request])
                if let obs = request.results?.first as? VNImageTranslationAlignmentObservation {
                    let dx = obs.alignmentTransform.tx / CGFloat(max(1, curr.width))
                    // Flip Y to match top-left normalized coordinate system
                    let dy = -obs.alignmentTransform.ty / CGFloat(max(1, curr.height))
                    if abs(dx) < 0.12 && abs(dy) < 0.12 {
                        cumX += dx
                        cumY += dy
                    }
                }
            } catch {
                // Keep previous offset if registration fails on a blurred frame
            }
            offsets.append(CGPoint(x: cumX, y: cumY))
        }
        return offsets
    }

    static func toWorld(frameNorm pt: CGPoint, offset: CGPoint) -> CGPoint {
        CGPoint(x: pt.x + offset.x, y: pt.y + offset.y)
    }

    static func toFrame(worldNorm pt: CGPoint, offset: CGPoint) -> CGPoint {
        CGPoint(x: pt.x - offset.x, y: pt.y - offset.y)
    }
}
