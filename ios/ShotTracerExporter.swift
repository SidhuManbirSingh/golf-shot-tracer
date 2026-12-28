import AVFoundation
import CoreGraphics
import CoreImage
import CoreText
import Foundation
import UIKit

/// Burns the glowing shot-tracer arc, 1st-bounce marker, and carry badge onto an H.264 MP4.
final class ShotTracerExporter {
    static func export(
        inputURL: URL,
        analysis: ShotAnalysis,
        tracerColor: UIColor = .orange,
        glowThickness: CGFloat = 5.0,
        showBoxes: Bool = true
    ) async throws -> URL {
        let asset = AVAsset(url: inputURL)
        guard let track = asset.tracks(withMediaType: .video).first else {
            throw NSError(domain: "ShotTracerExporter", code: 1, userInfo: [NSLocalizedDescriptionKey: "No video track"])
        }

        let upright = VideoOrientation.uprightSize(naturalSize: track.naturalSize, preferredTransform: track.preferredTransform)
        let rawW = upright.width
        let rawH = upright.height
        let scale = min(1.0, 1280.0 / max(rawW, rawH))
        let w = max(2, (Int((rawW * scale).rounded()) / 2) * 2)
        let h = max(2, (Int((rawH * scale).rounded()) / 2) * 2)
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
                AVVideoAverageBitRateKey: min(12_000_000, w * h * 4),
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
        var firstPTS: CMTime?
        var lastPTS: CMTime = .invalid
        let frameStep = CMTime(value: 1, timescale: CMTimeScale(max(1, Int(fps.rounded()))))

        while let sample = readerOutput.copyNextSampleBuffer() {
            while !input.isReadyForMoreMediaData {
                try await Task.sleep(nanoseconds: 5_000_000)
            }

            autoreleasepool {
                guard let srcPB = CMSampleBufferGetImageBuffer(sample) else { return }
                let rawPTS = CMSampleBufferGetPresentationTimeStamp(sample)
                if firstPTS == nil && rawPTS.isValid {
                    firstPTS = rawPTS
                }
                var pts = (firstPTS != nil && rawPTS.isValid)
                    ? CMTimeSubtract(rawPTS, firstPTS!)
                    : CMTime(value: Int64(frameIdx) * 1000, timescale: CMTimeScale((fps * 1000).rounded()))
                if lastPTS.isValid && pts <= lastPTS {
                    pts = CMTimeAdd(lastPTS, frameStep)
                }
                lastPTS = pts

                var dstPB: CVPixelBuffer?
                if let pool = adaptor.pixelBufferPool {
                    CVPixelBufferPoolCreatePixelBuffer(nil, pool, &dstPB)
                }
                if let pb = dstPB {
                    let norm = VideoOrientation.uprightImage(from: srcPB, preferredTransform: track.preferredTransform)
                    let scaled = norm.transformed(by: CGAffineTransform(
                        scaleX: CGFloat(w) / max(1, norm.extent.width),
                        y: CGFloat(h) / max(1, norm.extent.height)
                    ))
                    ciContext.render(scaled, to: pb)
                    drawOverlay(on: pb, frameIdx: frameIdx, width: w, height: h, analysis: analysis, color: tracerColor, glowThickness: glowThickness, showBoxes: showBoxes)
                    adaptor.append(pb, withPresentationTime: pts)
                }
                frameIdx += 1
            }
        }

        input.markAsFinished()
        await writer.finishWriting()
        if writer.status != .completed {
            throw writer.error ?? NSError(
                domain: "ShotTracerExporter",
                code: 2,
                userInfo: [NSLocalizedDescriptionKey: "Video export failed."]
            )
        }
        return outURL
    }

    private static func drawOverlay(
        on pb: CVPixelBuffer,
        frameIdx: Int,
        width: Int,
        height: Int,
        analysis: ShotAnalysis,
        color: UIColor,
        glowThickness: CGFloat,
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
            let baseWidth = max(2.5, glowThickness * (CGFloat(width) / 400.0))
            ctx.addPath(path)
            ctx.setStrokeColor(color.withAlphaComponent(0.35).cgColor)
            ctx.setLineWidth(baseWidth * 2.2)
            ctx.setLineCap(.round)
            ctx.setLineJoin(.round)
            ctx.strokePath()
            // Core
            ctx.addPath(path)
            ctx.setStrokeColor(color.cgColor)
            ctx.setLineWidth(baseWidth)
            ctx.strokePath()
            // Center highlight
            ctx.addPath(path)
            ctx.setStrokeColor(UIColor.white.cgColor)
            ctx.setLineWidth(max(1.5, baseWidth * 0.35))
            ctx.strokePath()

            // Live crisp tracking circle around the active tracked ball center
            let headPt = CameraStabilizer.toFrame(worldNorm: analysis.curveWorldPoints[upto - 1], offset: offset)
            let hc = CGPoint(x: headPt.x * CGFloat(width), y: headPt.y * CGFloat(height))
            let ballR = max(9.0, CGFloat(width) * 0.018)
            ctx.setStrokeColor(UIColor.white.cgColor)
            ctx.setLineWidth(2.0)
            ctx.strokeEllipse(in: CGRect(x: hc.x - (ballR + 2), y: hc.y - (ballR + 2), width: (ballR + 2) * 2, height: (ballR + 2) * 2))
            ctx.setStrokeColor(color.cgColor)
            ctx.setLineWidth(2.0)
            ctx.strokeEllipse(in: CGRect(x: hc.x - ballR, y: hc.y - ballR, width: ballR * 2, height: ballR * 2))
            ctx.setFillColor(UIColor.white.cgColor)
            ctx.fillEllipse(in: CGRect(x: hc.x - 3, y: hc.y - 3, width: 6, height: 6))

            if showBoxes && frameIdx > analysis.impactFrame {
                let roiR = max(24.0, CGFloat(max(0.11, 4.0 * analysis.teeDiameterNorm)) * CGFloat(width) * 0.5)
                ctx.setStrokeColor(UIColor.white.withAlphaComponent(0.55).cgColor)
                ctx.setLineWidth(1.2)
                ctx.strokeEllipse(in: CGRect(x: hc.x - roiR, y: hc.y - roiR, width: roiR * 2, height: roiR * 2))
            }
        }

        if showBoxes {
            for det in analysis.detections where det.frameIndex <= frameIdx {
                let fPt = CameraStabilizer.toFrame(worldNorm: CGPoint(x: det.worldX, y: det.worldY), offset: offset)
                let boxColor: UIColor = det.source == .tee ? .systemCyan : (det.source == .coreml ? .systemGreen : .systemYellow)
                ctx.setStrokeColor(boxColor.cgColor)
                ctx.setLineWidth(1.5)
                ctx.strokeEllipse(in: CGRect(x: fPt.x * CGFloat(width) - 5, y: fPt.y * CGFloat(height) - 5, width: 10, height: 10))
            }
        }

        if let carry = analysis.estCarryMeters, frameIdx >= analysis.carryEndFrame {
            let bPt = CameraStabilizer.toFrame(worldNorm: analysis.bounceWorldPoint, offset: offset)
            let center = CGPoint(x: bPt.x * CGFloat(width), y: bPt.y * CGFloat(height))
            ctx.setStrokeColor(UIColor.systemYellow.cgColor)
            ctx.setLineWidth(2.5)
            ctx.strokeEllipse(in: CGRect(x: center.x - 10, y: center.y - 10, width: 20, height: 20))

            let badgeText = "Carry: ~\(carry)m (\(String(format: "%.2f", analysis.flightTimeSec))s)"
            let badgeRect = CGRect(x: 18, y: 18, width: 260, height: 38)
            ctx.setFillColor(UIColor.black.withAlphaComponent(0.75).cgColor)
            ctx.fill(badgeRect)

            let attr = NSAttributedString(
                string: badgeText,
                attributes: [
                    .font: UIFont.boldSystemFont(ofSize: 18),
                    .foregroundColor: UIColor.white,
                ]
            )
            let line = CTLineCreateWithAttributedString(attr)
            ctx.saveGState()
            ctx.translateBy(x: 28, y: 44)
            ctx.scaleBy(x: 1, y: -1)
            ctx.textMatrix = .identity
            ctx.textPosition = .zero
            CTLineDraw(line, ctx)
            ctx.restoreGState()
        }
    }
}
