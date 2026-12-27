import CoreGraphics
import CoreImage
import CoreVideo
import Foundation
import ImageIO

/// Normalizes CVPixelBuffer orientation from AVAssetTrack.preferredTransform into an upright CIImage.
enum VideoOrientation {
    static func cgOrientation(from t: CGAffineTransform) -> CGImagePropertyOrientation {
        if abs(t.a) < 0.5 && t.b > 0.5 && t.c < -0.5 {
            return .right
        }
        if abs(t.a) < 0.5 && t.b < -0.5 && t.c > 0.5 {
            return .left
        }
        if t.a < -0.5 && t.d < -0.5 {
            return .down
        }
        return .up
    }

    static func uprightImage(from pixelBuffer: CVPixelBuffer, preferredTransform: CGAffineTransform) -> CIImage {
        let oriented = CIImage(cvPixelBuffer: pixelBuffer)
            .oriented(cgOrientation(from: preferredTransform))
        return oriented.transformed(
            by: CGAffineTransform(translationX: -oriented.extent.origin.x, y: -oriented.extent.origin.y)
        )
    }

    static func uprightSize(naturalSize: CGSize, preferredTransform: CGAffineTransform) -> CGSize {
        let applied = naturalSize.applying(preferredTransform)
        return CGSize(width: max(2, abs(applied.width)), height: max(2, abs(applied.height)))
    }
}
