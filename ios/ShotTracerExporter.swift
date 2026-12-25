import AVFoundation
import CoreGraphics
import CoreImage
import Foundation
import UIKit

/// Burns the glowing shot-tracer arc, 1st-bounce marker, and carry badge onto an H.264 MP4.
final class ShotTracerExporter {
    static func export(
        inputURL: URL,
        analysis: ShotAnalysis,
        tracerColor: UIColor = .orange,
        showBoxes: Bool = true
    ) async throws -> URL {
        let asset = AVAsset(url: inputURL)
        guard let track = asset.tracks(withMediaType: .video).first else {
            throw NSError(domain: "ShotTracerExporter", code: 1, userInfo: [NSLocalizedDescriptionKey: "No video track"])
        }

        let naturalSize = track.naturalSize.applying(track.preferredTransform)
        let w = max(2, Int(abs(naturalSize.width)))
        let h = max(2, Int(abs(naturalSize.height)))
        let fps = max(1.0, Double(track.nominalFrameRate))

        let outURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("golf-shot-traced-\(UUID().uuidString.prefix(8)).mp4")
        try? FileManager.default.removeItem(at: outURL)

        let writer = try AVAssetWriter(outputURL: outURL, fileType: .mp4)
        let videoSettings: [String: Any] = [
            AVVideoCodecKey: AVVideoCodecType.h264,
            AVVideoWidthKey: w,
            AVVideoHeightKey: h,
            AVVideoCompressionPropertiesKey: [
                AVVideoAverageBitRateKey: w * h * 6,
                AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel,
            ],
        ]
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: videoSettings)
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(
            assetWriterInput: input,
            sourcePixelBufferAttributes: [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
                kCVPixelBufferWidthKey as String: w,
                kCVPixelBufferHeightKey as String: h,
            ]
        )
        writer.add(input)

        let reader = try AVAssetReader(asset: asset)
        let readerOutput = AVAssetReaderTrackOutput(
            track: track,
            outputSettings: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        )
        reader.add(readerOutput)
        reader.startReading()
        writer.startWriting()
        writer.startSession(atSourceTime: .zero)

        let ciContext = CIContext()
        var frameIdx = 0

        while let sample = readerOutput.copyNextSampleBuffer(),
              let srcPB = CMSampleBufferGetImageBuffer(sample) {
            while !input.isReadyForMoreMediaData {
                try await Task.sleep(nanoseconds: 5_000_000)
            }

            let pts = CMTime(value: Int64(frameIdx), timescale: CMTimeScale(fps))
            var dstPB: CVPixelBuffer?
            if let pool = adaptor.pixelBufferPool {
                CVPixelBufferPoolCreatePixelBuffer(nil, pool, &dstPB)
            }
            if let pb = dstPB {
                let ciImg = CIImage(cvPixelBuffer: srcPB).transformed(by: track.preferredTransform)
                let norm = ciImg.transformed(by: CGAffineTransform(translationX: -ciImg.extent.origin.x, y: -ciImg.extent.origin.y))
                ciContext.render(norm, to: pb)
                drawOverlay(on: pb, frameIdx: frameIdx, width: w, height: h, analysis: analysis, color: tracerColor, showBoxes: showBoxes)
                adaptor.append(pb, withPresentationTime: pts)
            }
            frameIdx += 1
        }

        input.markAsFinished()
        await writer.finishWriting()
        return outURL
    }

    private static func drawOverlay(
        on pb: CVPixelBuffer,
        frameIdx: Int,
        width: Int,
        height: Int,
        analysis: ShotAnalysis,
        color: UIColor,
        showBoxes: Bool
    ) {
        guard frameIdx >= analysis.impactFrame else { return }
        CVPixelBufferLockBaseAddress(pb, [])
        defer { CVPixelBufferUnlockBaseAddress(pb, []) }
        guard let base = CVPixelBufferGetBaseAddress(pb),
              let ctx = CGContext(
                data: base,
                width: width,
                height: height,
                bitsPerComponent: 8,
                bytesPerRow: CVPixelBufferGetBytesPerRow(pb),
                space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue
              ) else { return }

        // Flip to top-left origin for easy normalized drawing
        ctx.translateBy(x: 0, y: CGFloat(height))
        ctx.scaleBy(x: 1, y: -1)

        let offset = frameIdx < analysis.offsets.count ? analysis.offsets[frameIdx] : .zero
        let upto = min(analysis.curveWorldPoints.count, frameIdx - analysis.impactFrame + 1)

        if upto >= 2 {
            let path = CGMutablePath()
            for i in 0..<upto {
                let fPt = CameraStabilizer.toFrame(worldNorm: analysis.curveWorldPoints[i], offset: offset)
                let p = CGPoint(x: fPt.x * CGFloat(width), y: fPt.y * CGFloat(height))
                if i == 0 { path.move(to: p) } else { path.addLine(to: p) }
            }
            // Glow
            ctx.addPath(path)
            ctx.setStrokeColor(color.withAlphaComponent(0.35).cgColor)
            ctx.setLineWidth(max(8, CGFloat(width) * 0.013))
            ctx.setLineCap(.round)
            ctx.setLineJoin(.round)
            ctx.strokePath()
            // Core
            ctx.addPath(path)
            ctx.setStrokeColor(color.cgColor)
            ctx.setLineWidth(max(3, CGFloat(width) * 0.005))
            ctx.strokePath()
            // Center highlight
            ctx.addPath(path)
            ctx.setStrokeColor(UIColor.white.cgColor)
            ctx.setLineWidth(max(1.5, CGFloat(width) * 0.002))
            ctx.strokePath()
        }

        if showBoxes {
            for det in analysis.detections where det.frameIndex <= frameIdx {
                let fPt = CameraStabilizer.toFrame(worldNorm: CGPoint(x: det.worldX, y: det.worldY), offset: offset)
                let rect = CGRect(x: fPt.x * CGFloat(width) - 7, y: fPt.y * CGFloat(height) - 7, width: 14, height: 14)
                let boxColor: UIColor = det.source == .tee ? .systemCyan : (det.source == .coreml ? .systemGreen : .systemYellow)
                ctx.setStrokeColor(boxColor.cgColor)
                ctx.setLineWidth(1.5)
                ctx.stroke(rect)
            }
        }

        if let carry = analysis.estCarryMeters, frameIdx >= analysis.carryEndFrame {
            let bPt = CameraStabilizer.toFrame(worldNorm: analysis.bounceWorldPoint, offset: offset)
            let center = CGPoint(x: bPt.x * CGFloat(width), y: bPt.y * CGFloat(height))
            ctx.setStrokeColor(UIColor.systemYellow.cgColor)
            ctx.setLineWidth(2.5)
            ctx.strokeEllipse(in: CGRect(x: center.x - 10, y: center.y - 10, width: 20, height: 20))

            UIGraphicsPushContext(ctx)
            let badgeText = "Carry: ~\(carry)m (\(String(format: "%.2f", analysis.flightTimeSec))s)"
            let badgeRect = CGRect(x: 18, y: 18, width: 260, height: 38)
            ctx.setFillColor(UIColor.black.withAlphaComponent(0.75).cgColor)
            ctx.fill(badgeRect)
            badgeText.draw(
                at: CGPoint(x: 28, y: 27),
                withAttributes: [.font: UIFont.boldSystemFont(ofSize: 18), .foregroundColor: UIColor.white]
            )
            UIGraphicsPopContext()
        }
    }
}
