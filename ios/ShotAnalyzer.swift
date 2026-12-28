import AVFoundation
import CoreGraphics
import CoreImage
import CoreML
import Foundation
import UIKit
import Vision

enum TrackSource: String, Codable {
    case tee
    case coreml
    case tophat
}

struct TrackedPoint: Codable, Identifiable {
    var id: Int { frameIndex }
    let frameIndex: Int
    let timeSec: Double
    let worldX: Double
    let worldY: Double
    let source: TrackSource
}

struct ShotAnalysis: Codable {
    let impactFrame: Int
    let carryEndFrame: Int
    let endFrame: Int
    let totalFrames: Int
    let fps: Double
    let flightTimeSec: Double
    let estCarryMeters: Int?
    let estTotalMeters: Int?
    let estApexMeters: Int?
    let launchAngleDeg: Double?
    let ballSpeedKmh: Int?
    let curveMeters: Double
    let shotShape: String
    let modelVersion: String
    let coremlHitCount: Int
    let tophatHitCount: Int
    let teeDiameterNorm: Double
    let offsets: [CGPoint]
    let detections: [TrackedPoint]
    let curveWorldPoints: [CGPoint]
    let curveTimes: [Double]
    let bounceWorldPoint: CGPoint
}

/// Complete on-device iPhone shot analyzer matching the offline GPU Python pipeline.
/// Scans ALL the way through the last frame of the video while computing 1st-bounce carry separately.
final class ShotAnalyzer {
    private let vnModel: VNCoreMLModel?
    private let modelVersion: String

    init(mlModel: MLModel?, modelVersion: String) {
        self.modelVersion = modelVersion
        if let m = mlModel {
            self.vnModel = try? VNCoreMLModel(for: m)
        } else {
            self.vnModel = nil
        }
    }

    func analyze(
        videoURL: URL,
        teeAnchorNorm: CGPoint? = nil,
        landingAnchorNorm: CGPoint? = nil,
        confidenceThreshold: Float = 0.15,
        kalmanSmoothing: Double = 0.75,
        progress: @escaping (Double, String) -> Void
    ) async throws -> ShotAnalysis {
        progress(0.05, "Analyzing video stream...")
        let stream = try extractStream(
            from: videoURL,
            progress: progress
        )
        let grayFrames = stream.grays
        let offsets = stream.offsets
        let fps = stream.fps
        let w = stream.width
        let h = stream.height
        let n = grayFrames.count
        guard n >= 10 else {
            throw NSError(domain: "ShotAnalyzer", code: 1, userInfo: [NSLocalizedDescriptionKey: "Video is too short (fewer than 10 frames)."])
        }
        let gw = grayFrames[0].width
        let gh = grayFrames[0].height

        let isBrightSky = meanSkyLuma(grayFrames[0]) >= 160.0
        let minDiff: Float = isBrightSky ? 7.0 : 11.0
        let minLum: Float = isBrightSky ? 90.0 : 120.0

        progress(0.38, "Locating ball on tee...")
        let (teeWorld, t0, teeDiam) = findTeeAndImpact(
            teeProbes: stream.teeProbes,
            grays: grayFrames,
            offsets: offsets,
            isBrightSky: isBrightSky,
            teeAnchorNorm: teeAnchorNorm
        )

        progress(0.45, "Tracking every frame to end...")
        var detections: [TrackedPoint] = [
            TrackedPoint(
                frameIndex: t0,
                timeSec: Double(t0) / fps,
                worldX: Double(teeWorld.x),
                worldY: Double(teeWorld.y),
                source: .tee
            )
        ]

        // Pass 2: stream upright CGImages on-demand starting from t0+1 (zero JPEG RAM cache!)
        let flightReader: FlightFrameReader? = vnModel != nil
            ? (try? FlightFrameReader(url: videoURL, startFrame: t0 + 1, fps: fps))
            : nil

        var curW = teeWorld
        var vx: CGFloat = 0
        var vy: CGFloat = 0
        let gravity: CGFloat = 0.0012
        var prevR: CGFloat = 0
        let launchFrames = min(15, max(10, Int((fps * 0.45).rounded())))

        // Stage 1: Launch window (wider educated-guess ROI for the fast first 10-15 frames)
        let launchStart = t0 + 1
        let launchEnd = min(n, t0 + launchFrames + 1)
        if launchStart < launchEnd {
            for t in launchStart..<launchEnd {
                let dtFrames = t - t0
                let txCur = CameraStabilizer.toFrame(worldNorm: curW, offset: offsets[t])
                let roi: CGRect
                if detections.count == 1 {
                    roi = makeRoi(
                        cx: max(0.05, min(0.95, txCur.x + 0.12)),
                        cy: max(0.05, min(0.95, txCur.y - 0.16)),
                        rw: 0.42,
                        rh: 0.28
                    )
                } else {
                    let dfStep = CGFloat(max(1, t - detections.last!.frameIndex))
                    let predF = CameraStabilizer.toFrame(
                        worldNorm: CGPoint(x: curW.x + vx * dfStep, y: curW.y + vy * dfStep + 0.5 * gravity * dfStep * dfStep),
                        offset: offsets[t]
                    )
                    let roiW = max(0.16, min(0.28, 6.0 * teeDiam))
                    roi = makeRoi(cx: predF.x, cy: predF.y, rw: roiW, rh: roiW * CGFloat(w) / CGFloat(max(1, h)))
                }

                let frameCG = flightReader?.nextFrame(targetFrame: t)
                let cands = getCandidates(
                    cgImage: frameCG,
                    grays: grayFrames,
                    t: t,
                    offsets: offsets,
                    roiNorm: roi,
                    isBrightSky: isBrightSky,
                    minDiff: minDiff,
                    minLum: minLum,
                    allowStreak: dtFrames <= 10
                )

            let valid = cands.compactMap { c -> (CGPoint, Float, TrackSource, CGFloat)? in
                let cw = c.0
                if cw.x < teeWorld.x - 0.06 || cw.y >= curW.y - 0.002 { return nil }
                let rTee = hypot(cw.x - teeWorld.x, cw.y - teeWorld.y)
                if rTee <= prevR + 0.005 { return nil }
                if detections.count == 1 {
                    if rTee < 0.02 || rTee > 0.30 { return nil }
                    // Require strong moving contrast or CoreML on the first airborne launch frame (blocks dim arm/sleeve noise)
                    if c.2 == .tophat && c.1 < 0.35 { return nil }
                    let srcBonus: CGFloat = (c.2 == .tophat && c.1 >= 0.55) ? 0.35 : (c.2 == .coreml ? 0.30 : 0.0)
                    return (cw, c.1, c.2, CGFloat(c.1) + srcBonus - 0.6 * rTee)
                } else {
                    let dfStep = CGFloat(max(1, t - detections.last!.frameIndex))
                    let predX = curW.x + vx * dfStep
                    let predY = curW.y + vy * dfStep + 0.5 * gravity * dfStep * dfStep
                    let dist = hypot(cw.x - predX, cw.y - predY)
                    let gateL: CGFloat = detections.count == 2 ? 0.14 : 0.095
                    if dist > gateL { return nil }
                    let srcBonus: CGFloat = (c.2 == .tophat && c.1 >= 0.45) ? 0.35 : (c.2 == .coreml ? 0.30 : 0.0)
                    return (cw, c.1, c.2, CGFloat(c.1) + srcBonus + 1.0 * (1.0 - dist / gateL))
                }
            }

            if let best = valid.max(by: { $0.3 < $1.3 }) {
                let df = CGFloat(max(1, t - detections.last!.frameIndex))
                let newVx = (best.0.x - curW.x) / df
                let newVy = (best.0.y - curW.y) / df
                if detections.count == 1 {
                    // Damp initial tee->first-blob jump for perspective foreshortening
                    vx = newVx * 0.60
                    vy = newVy * 0.60
                } else if detections.count == 2 {
                    vx = newVx * 0.85
                    vy = newVy * 0.85
                } else {
                    vx = 0.35 * vx + 0.65 * newVx
                    vy = 0.35 * vy + 0.65 * newVy
                }
                curW = best.0
                prevR = hypot(curW.x - teeWorld.x, curW.y - teeWorld.y)
                detections.append(
                    TrackedPoint(
                        frameIndex: t,
                        timeSec: Double(t) / fps,
                        worldX: Double(curW.x),
                        worldY: Double(curW.y),
                        source: best.2
                    )
                )
            }
        }
        }

        // Stage 2: Tight velocity-pushed ROI (~4x D) following ALL the way through the last frame
        let baseRoiDiam = max(0.11, min(0.22, 4.0 * teeDiam))
        var missed = 0
        if detections.count >= 2 {
            let startFollow = detections.last!.frameIndex + 1
            if startFollow < n {
                for t in startFollow..<n {
                    vx *= 0.96
                    vy = vy * 0.96 + gravity
                    let predW = CGPoint(x: curW.x + vx, y: curW.y + vy)
                    let predF = CameraStabilizer.toFrame(worldNorm: predW, offset: offsets[t])

                    let searchX = max(0.05, min(0.95, predF.x))
                    let searchY = max(0.05, min(0.95, predF.y))
                    let scaleMult: CGFloat = missed < 2 ? 1.0 : (missed < 6 ? 1.5 : 2.0)
                    let boxW = min(0.40, baseRoiDiam * scaleMult)
                    let roi = makeRoi(cx: searchX, cy: searchY, rw: boxW, rh: boxW * CGFloat(w) / CGFloat(max(1, h)))

                    let frameCG = flightReader?.nextFrame(targetFrame: t)
                    let cands = getCandidates(
                        cgImage: frameCG,
                        grays: grayFrames,
                        t: t,
                        offsets: offsets,
                        roiNorm: roi,
                        isBrightSky: isBrightSky,
                        minDiff: minDiff,
                        minLum: minLum,
                        allowStreak: false
                    )

                    let gate: CGFloat = (missed < 2 ? 0.065 : 0.095) + CGFloat(min(missed, 12)) * 0.014
                    let near = cands.compactMap { c -> (CGPoint, Float, TrackSource, CGFloat)? in
                        let dist = hypot(c.0.x - predW.x, c.0.y - predW.y)
                        if c.0.y >= teeWorld.y - 0.02 || dist > gate { return nil }
                        let weight: CGFloat = (c.2 == .tophat && c.1 >= 0.45) ? 1.0 : (c.2 == .coreml ? 0.95 : 0.55)
                        return (c.0, c.1, c.2, weight * CGFloat(c.1) - 7.5 * dist)
                    }

                    if let best = near.max(by: { $0.3 < $1.3 }) {
                        let alpha: CGFloat = 0.58
                        vx = (1 - alpha) * vx + alpha * (best.0.x - curW.x)
                        vy = (1 - alpha) * vy + alpha * (best.0.y - curW.y)
                        curW = best.0
                        detections.append(
                            TrackedPoint(
                                frameIndex: t,
                                timeSec: Double(t) / fps,
                                worldX: Double(curW.x),
                                worldY: Double(curW.y),
                                source: best.2
                            )
                        )
                        missed = 0
                    } else {
                        missed += 1
                        if missed <= 12 {
                            curW = predW
                        }
                    }

                    if t % 8 == 0 {
                        let pct = 0.45 + 0.45 * Double(t - startFollow) / Double(max(1, n - startFollow))
                        progress(pct, "Tracking frame \(t)/\(n)...")
                    }
                }
            }
        }

        // Optional manual landing anchor override
        if let landing = landingAnchorNorm {
            let lIdx = detections.last?.frameIndex ?? min(n - 1, t0 + Int(fps * 1.1))
            let lW = CameraStabilizer.toWorld(frameNorm: landing, offset: offsets[min(n - 1, lIdx)])
            detections.append(
                TrackedPoint(frameIndex: lIdx, timeSec: Double(lIdx) / fps, worldX: Double(lW.x), worldY: Double(lW.y), source: .tee)
            )
        }

        // Separate 1st-bounce detection so carry distance stays accurate while keeping ALL late frames
        var bounceIdx = max(0, detections.count - 1)
        if detections.count >= 5 {
            var apexI = 0
            for k in 1..<detections.count where detections[k].worldY < detections[apexI].worldY {
                apexI = k
            }
            for k in max(apexI + 2, 3)..<(detections.count - 1) {
                let dyPrev = detections[k].worldY - detections[k - 1].worldY
                let dyNext = detections[k + 1].worldY - detections[k].worldY
                if dyPrev > 0.001 && dyNext <= 0.0003 {
                    bounceIdx = k
                    break
                }
            }
        }

        let carryEndFrame = detections[bounceIdx].frameIndex
        let endFrame = detections.last?.frameIndex ?? carryEndFrame
        let flightTimeSec = max(0.0, Double(carryEndFrame - t0) / fps)
        let estCarryMeters: Int? = detections.count >= 4
            ? min(320, max(10, Int((41.5 * pow(flightTimeSec, 1.25)).rounded())))
            : nil

        // Build smooth per-frame curve from t0..endFrame
        let (curvePts, curveTimes) = buildSmoothedCurve(detections: detections, t0: t0, endFrame: endFrame, fps: fps)
        let bouncePt = CGPoint(x: detections[bounceIdx].worldX, y: detections[bounceIdx].worldY)

        let estTotalMeters: Int? = estCarryMeters.map { Int((Double($0) * 1.09 + 4.0).rounded()) }
        let estApexMeters: Int? = estCarryMeters != nil
            ? max(6, min(55, Int((1.225 * flightTimeSec * flightTimeSec * 2.2).rounded())))
            : nil

        var launchAngleDeg: Double? = nil
        var curveMeters = 0.0
        var shotShape = "Straight"
        if detections.count >= 4 {
            let dx0 = detections[2].worldX - detections[0].worldX
            let dy0 = detections[0].worldY - detections[2].worldY
            if dy0 > 0.001 {
                let rawDeg = atan2(dy0, max(0.01, abs(dx0))) * 180.0 / .pi
                launchAngleDeg = (max(6.0, min(24.0, rawDeg)) * 10.0).rounded() / 10.0
            }
            curveMeters = (((detections.last?.worldX ?? detections[0].worldX) - detections[0].worldX) * 45.0 * 10.0).rounded() / 10.0
            if curveMeters < -4.0 {
                shotShape = "Draw"
            } else if curveMeters > 4.0 {
                shotShape = "Fade"
            } else if let apex = estApexMeters, apex < 18 {
                shotShape = "Stinger"
            }
        }
        let ballSpeedKmh: Int? = estCarryMeters.map { Int((115.0 + Double($0) * 0.62).rounded()) }
        let coremlHitCount = detections.filter { $0.source == .coreml }.count
        let tophatHitCount = detections.filter { $0.source == .tophat }.count

        progress(1.0, "Done")
        _ = (gw, gh, confidenceThreshold, kalmanSmoothing)
        return ShotAnalysis(
            impactFrame: t0,
            carryEndFrame: carryEndFrame,
            endFrame: endFrame,
            totalFrames: n,
            fps: fps,
            flightTimeSec: flightTimeSec,
            estCarryMeters: estCarryMeters,
            estTotalMeters: estTotalMeters,
            estApexMeters: estApexMeters,
            launchAngleDeg: launchAngleDeg,
            ballSpeedKmh: ballSpeedKmh,
            curveMeters: curveMeters,
            shotShape: shotShape,
            modelVersion: modelVersion,
            coremlHitCount: coremlHitCount,
            tophatHitCount: tophatHitCount,
            teeDiameterNorm: Double(teeDiam),
            offsets: offsets,
            detections: detections,
            curveWorldPoints: curvePts,
            curveTimes: curveTimes,
            bounceWorldPoint: bouncePt
        )
    }

    // MARK: - Helpers

    private struct TeeProbeHit {
        let frameIndex: Int
        let point: CGPoint
        let confidence: Float
    }

    private struct StreamExtraction {
        let grays: [LumaBuffer]
        let offsets: [CGPoint]
        let teeProbes: [TeeProbeHit]
        let fps: Double
        let width: Int
        let height: Int
    }

    private func extractStream(
        from url: URL,
        progress: @escaping (Double, String) -> Void
    ) throws -> StreamExtraction {
        let asset = AVAsset(url: url)
        guard let track = asset.tracks(withMediaType: .video).first else {
            throw NSError(domain: "ShotAnalyzer", code: 3, userInfo: [NSLocalizedDescriptionKey: "No video track found."])
        }

        let durationSec = CMTimeGetSeconds(asset.duration)
        if durationSec.isFinite && durationSec > 16.5 {
            throw NSError(domain: "ShotAnalyzer", code: 2, userInfo: [NSLocalizedDescriptionKey: "Please trim video to 15 seconds or less."])
        }

        // Process EVERY frame sequentially without skipping (accuracy over speed)
        let rawFps = Double(max(1.0, track.nominalFrameRate))
        let effectiveFps = rawFps
        let upright = VideoOrientation.uprightSize(naturalSize: track.naturalSize, preferredTransform: track.preferredTransform)
        let origW = Int(upright.width)
        let origH = Int(upright.height)

        let reader = try AVAssetReader(asset: asset)
        let settings: [String: Any] = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: settings)
        reader.add(output)
        reader.startReading()

        let ciContext = CIContext(options: [.useSoftwareRenderer: false])
        var grays: [LumaBuffer] = []
        var offsets: [CGPoint] = []
        var teeProbes: [TeeProbeHit] = []
        var prevSmall: CGImage?
        var cumX: CGFloat = 0
        var cumY: CGFloat = 0
        let maxAnalyzedFrames = 1200
        let expectedFrames = max(1, min(maxAnalyzedFrames, Int(((durationSec.isFinite ? durationSec : 8.0) * effectiveFps).rounded())))
        let probeSet: Set<Int> = [0, 4, 8, 12, 20, 30]

        while let sample = output.copyNextSampleBuffer() {
            if grays.count >= maxAnalyzedFrames { break }
            let frameIdx = grays.count

            autoreleasepool {
                guard let pixelBuffer = CMSampleBufferGetImageBuffer(sample) else { return }
                let norm = VideoOrientation.uprightImage(from: pixelBuffer, preferredTransform: track.preferredTransform)
                let ext = norm.extent
                guard ext.width > 1, ext.height > 1 else { return }

                // Downscale immediately to <=480px wide for stabilization + luma (zero full-res RAM growth)
                let stabScale = min(1.0, 480.0 / ext.width)
                let stabImg = norm.transformed(by: CGAffineTransform(scaleX: stabScale, y: stabScale))
                guard let smallCG = ciContext.createCGImage(stabImg, from: stabImg.extent) else { return }

                grays.append(makeLumaBuffer(from: smallCG, maxWidth: 280))

                if let prev = prevSmall {
                    let delta = CameraStabilizer.stepOffset(prev: prev, curr: smallCG)
                    cumX += delta.x
                    cumY += delta.y
                    offsets.append(CGPoint(x: cumX, y: cumY))
                } else {
                    offsets.append(.zero)
                }
                prevSmall = smallCG

                // Run CoreML tee probe directly on live frame without caching JPEGs in RAM
                if vnModel != nil && (probeSet.contains(frameIdx) || frameIdx % 30 == 0) {
                    let mlScale = min(1.0, 640.0 / ext.width)
                    let mlImg = norm.transformed(by: CGAffineTransform(scaleX: mlScale, y: mlScale))
                    if let cg640 = ciContext.createCGImage(mlImg, from: mlImg.extent) {
                        let dets = runCoreML(
                            onCGImage: cg640,
                            roiNorm: CGRect(x: 0.15, y: 0.50, width: 0.70, height: 0.45),
                            minConf: 0.16
                        )
                        for (pt, conf, _) in dets {
                            teeProbes.append(TeeProbeHit(frameIndex: frameIdx, point: pt, confidence: conf))
                        }
                    }
                }
            }

            if grays.count % 30 == 0 {
                ciContext.clearCaches()
            }
            if grays.count % 10 == 0 {
                let pct = 0.05 + 0.30 * min(1.0, Double(grays.count) / Double(expectedFrames))
                progress(pct, "Decoding & stabilizing (\(grays.count) frames)...")
            }
        }

        return StreamExtraction(
            grays: grays,
            offsets: offsets,
            teeProbes: teeProbes,
            fps: effectiveFps,
            width: origW,
            height: origH
        )
    }

    /// Streams upright 640px CGImages sequentially during Stage 1/2 without storing frames in RAM.
    private final class FlightFrameReader {
        private let reader: AVAssetReader
        private let output: AVAssetReaderTrackOutput
        private let preferredTransform: CGAffineTransform
        private let ciContext = CIContext(options: [.useSoftwareRenderer: false])
        private var currentFrameIndex: Int

        init(url: URL, startFrame: Int, fps: Double) throws {
            let asset = AVAsset(url: url)
            guard let track = asset.tracks(withMediaType: .video).first else {
                throw NSError(domain: "FlightFrameReader", code: 1, userInfo: nil)
            }
            let r = try AVAssetReader(asset: asset)
            let out = AVAssetReaderTrackOutput(
                track: track,
                outputSettings: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
            )
            r.add(out)
            let startSec = Double(max(0, startFrame)) / max(1.0, fps)
            r.timeRange = CMTimeRange(
                start: CMTime(seconds: startSec, preferredTimescale: 600),
                duration: .positiveInfinity
            )
            r.startReading()
            self.reader = r
            self.output = out
            self.preferredTransform = track.preferredTransform
            self.currentFrameIndex = max(0, startFrame)
        }

        func nextFrame(targetFrame: Int) -> CGImage? {
            var result: CGImage?
            while currentFrameIndex <= targetFrame {
                guard let sample = output.copyNextSampleBuffer() else { break }
                let isTarget = currentFrameIndex == targetFrame
                currentFrameIndex += 1
                if isTarget {
                    autoreleasepool {
                        guard let pb = CMSampleBufferGetImageBuffer(sample) else { return }
                        let norm = VideoOrientation.uprightImage(from: pb, preferredTransform: preferredTransform)
                        let ext = norm.extent
                        guard ext.width > 1, ext.height > 1 else { return }
                        let scale = min(1.0, 640.0 / ext.width)
                        let scaled = norm.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
                        result = ciContext.createCGImage(scaled, from: scaled.extent)
                    }
                    if targetFrame % 30 == 0 {
                        ciContext.clearCaches()
                    }
                }
            }
            return result
        }
    }

    private struct LumaBuffer {
        let width: Int
        let height: Int
        let data: [UInt8]
    }

    private func makeLumaBuffer(from image: CGImage, maxWidth: Int) -> LumaBuffer {
        let scale = min(1.0, Double(maxWidth) / Double(max(1, image.width)))
        let w = max(32, Int(Double(image.width) * scale))
        let h = max(32, Int(Double(image.height) * scale))
        var pixels = [UInt8](repeating: 0, count: w * h)
        let colorSpace = CGColorSpaceCreateDeviceGray()
        if let ctx = CGContext(data: &pixels, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w, space: colorSpace, bitmapInfo: 0) {
            ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
        }
        return LumaBuffer(width: w, height: h, data: pixels)
    }

    private func meanSkyLuma(_ gray: LumaBuffer) -> Double {
        let y1 = Int(Double(gray.height) * 0.05)
        let y2 = Int(Double(gray.height) * 0.35)
        var sum = 0
        var count = 0
        for y in y1..<y2 {
            let row = y * gray.width
            for x in stride(from: 0, to: gray.width, by: 4) {
                sum += Int(gray.data[row + x])
                count += 1
            }
        }
        return count > 0 ? Double(sum) / Double(count) : 100.0
    }

    private func patchMax(_ gray: LumaBuffer, normPt: CGPoint, radius: Int = 4) -> Float {
        let cx = Int((normPt.x * CGFloat(gray.width)).rounded())
        let cy = Int((normPt.y * CGFloat(gray.height)).rounded())
        let y1 = max(0, cy - radius)
        let y2 = min(gray.height - 1, cy + radius)
        let x1 = max(0, cx - radius)
        let x2 = min(gray.width - 1, cx + radius)
        guard y1 <= y2 && x1 <= x2 else { return 0 }
        var mx: UInt8 = 0
        for y in y1...y2 {
            let row = y * gray.width
            for x in x1...x2 {
                if gray.data[row + x] > mx { mx = gray.data[row + x] }
            }
        }
        return Float(mx)
    }

    private func findImpactFrame(grays: [LumaBuffer], offsets: [CGPoint], worldPt: CGPoint) -> (Int, Float) {
        let n = grays.count
        var early: [Float] = []
        for t in stride(from: 1, to: min(14, n), by: 2) {
            early.append(patchMax(grays[t], normPt: CameraStabilizer.toFrame(worldNorm: worldPt, offset: offsets[t])))
        }
        var late: [Float] = []
        for t in stride(from: max(Int(Double(n) * 0.80), n - 20), to: max(0, n - 1), by: 2) {
            late.append(patchMax(grays[t], normPt: CameraStabilizer.toFrame(worldNorm: worldPt, offset: offsets[t])))
        }
        guard !early.isEmpty else { return (min(4, max(0, n - 2)), 0) }
        let earlyMed = early.sorted()[early.count / 2]
        let lateMed = late.isEmpty ? earlyMed : late.sorted()[late.count / 2]
        let drop = earlyMed - lateMed
        let thresh = earlyMed - max(12.0, drop * 0.45)

        guard n > 12 else { return (max(0, min(4, n - 2)), drop) }
        var t0 = 4
        var goneStreak = 0
        for t in 4..<(n - 8) {
            let val = patchMax(grays[t], normPt: CameraStabilizer.toFrame(worldNorm: worldPt, offset: offsets[t]))
            if val >= thresh {
                t0 = t
                goneStreak = 0
            } else {
                goneStreak += 1
                if goneStreak >= 8 && t0 >= 8 { break }
            }
        }
        return (t0, drop)
    }

    private func findTeeAndImpact(
        teeProbes: [TeeProbeHit],
        grays: [LumaBuffer],
        offsets: [CGPoint],
        isBrightSky: Bool,
        teeAnchorNorm: CGPoint?
    ) -> (CGPoint, Int, CGFloat) {
        let n = grays.count
        if let anchor = teeAnchorNorm {
            let wPt = CameraStabilizer.toWorld(frameNorm: anchor, offset: offsets[0])
            let (t0, _) = findImpactFrame(grays: grays, offsets: offsets, worldPt: wPt)
            return (wPt, max(0, min(max(0, n - 2), t0)), 0.022)
        }

        var bestScore: Float = -1
        var bestWorld = CGPoint(x: 0.5, y: 0.78)
        var bestT0 = max(2, min(max(2, n - 10), Int(Double(n) * 0.35)))
        var bestDrop: Float = 0
        let bestDiam: CGFloat = 0.022

        for hit in teeProbes where hit.frameIndex < offsets.count {
            let wPt = CameraStabilizer.toWorld(frameNorm: hit.point, offset: offsets[hit.frameIndex])
            let (t0, drop) = findImpactFrame(grays: grays, offsets: offsets, worldPt: wPt)
            let centerBonus = Float(1.0 - min(1.0, abs(wPt.x - 0.52) / 0.38))
            let score = drop + hit.confidence * 40.0 + centerBonus * 14.0
            if (drop >= 14.0 || hit.confidence >= 0.25) && score > bestScore {
                bestScore = score
                bestWorld = wPt
                bestT0 = t0
                bestDrop = drop
            }
        }

        // Classical fallback when CoreML is not bundled or found no tee candidate
        if bestScore < 0 && !grays.isEmpty {
            let g0 = grays[0]
            var gridCands: [(CGPoint, Float)] = []
            for gy in 0..<14 {
                let ny = 0.52 + (0.40 * CGFloat(gy) / 13.0)
                for gx in 0..<18 {
                    let nx = 0.15 + (0.70 * CGFloat(gx) / 17.0)
                    let pt = CGPoint(x: nx, y: ny)
                    let val = patchMax(g0, normPt: pt, radius: 5)
                    if val >= 135.0 {
                        gridCands.append((pt, val))
                    }
                }
            }
            for (pt, _) in gridCands.sorted(by: { $0.1 > $1.1 }).prefix(12) {
                let wPt = CameraStabilizer.toWorld(frameNorm: pt, offset: offsets[0])
                let (t0, drop) = findImpactFrame(grays: grays, offsets: offsets, worldPt: wPt)
                if drop >= 12.0 && drop > bestScore {
                    bestScore = drop
                    bestWorld = wPt
                    bestT0 = t0
                    bestDrop = drop
                }
            }
        }

        // Motion-triggered impact refinement (works on bright white rubber tees where brightness drop is small!)
        if !isBrightSky && n >= 10 {
            let scanStart = bestDrop >= 35.0 ? max(4, bestT0 - 12) : 4
            let scanEnd = bestDrop >= 35.0 ? min(n - 4, bestT0 + 12) : max(10, n - 4)
            var bestLaunch: Float = 0
            var motionT0: Int?
            if scanStart < scanEnd {
                for t in scanStart..<scanEnd {
                    guard t > 0 && t + 1 < n else { continue }
                    let (pk1, w1) = corridorPeak(grays: grays, offsets: offsets, t: t, teeWorld: bestWorld)
                    if pk1 < 42.0 { continue }
                    let (pk2, w2) = corridorPeak(grays: grays, offsets: offsets, t: t + 1, teeWorld: bestWorld)
                    if pk2 < 42.0 { continue }
                    let dy = w2.y - w1.y
                    let dx = w2.x - w1.x
                    let r1 = hypot(w1.x - bestWorld.x, w1.y - bestWorld.y)
                    let r2 = hypot(w2.x - bestWorld.x, w2.y - bestWorld.y)
                    if dy < -0.012 && r2 > r1 + 0.01 && dx >= -0.02 {
                        let (pk3, w3) = t + 2 < n ? corridorPeak(grays: grays, offsets: offsets, t: t + 2, teeWorld: bestWorld) : (0, .zero)
                        let contBonus: Float = (pk3 >= 38.0 && w3.y < w2.y - 0.005) ? 60.0 : 0.0
                        let score = pk1 + pk2 + contBonus
                        if score > bestLaunch {
                            bestLaunch = score
                            motionT0 = max(0, t - 2)
                        }
                    }
                }
            }
            if let mt0 = motionT0, bestLaunch >= 150.0 {
                bestT0 = mt0
            }
        }

        bestT0 = max(0, min(max(0, n - 2), bestT0))
        return (bestWorld, bestT0, bestDiam)
    }

    private func corridorPeak(grays: [LumaBuffer], offsets: [CGPoint], t: Int, teeWorld: CGPoint) -> (Float, CGPoint) {
        guard t > 0 && t < grays.count - 1 else { return (0, .zero) }
        let gPrev = grays[t - 1]
        let gCurr = grays[t]
        let gNext = grays[t + 1]
        let tf = CameraStabilizer.toFrame(worldNorm: teeWorld, offset: offsets[t])
        let x1 = max(0, min(gCurr.width - 1, Int((tf.x - 0.04) * CGFloat(gCurr.width))))
        let x2 = max(0, min(gCurr.width - 1, Int((tf.x + 0.30) * CGFloat(gCurr.width))))
        let y1 = max(0, min(gCurr.height - 1, Int((tf.y - 0.28) * CGFloat(gCurr.height))))
        let y2 = max(0, min(gCurr.height - 1, Int((tf.y - 0.04) * CGFloat(gCurr.height))))
        guard x1 < x2 && y1 < y2 else { return (0, .zero) }

        let dxPrev = Int(((offsets[t].x - offsets[t - 1].x) * CGFloat(gCurr.width)).rounded())
        let dyPrev = Int(((offsets[t].y - offsets[t - 1].y) * CGFloat(gCurr.height)).rounded())
        let dxNext = Int(((offsets[t].x - offsets[t + 1].x) * CGFloat(gCurr.width)).rounded())
        let dyNext = Int(((offsets[t].y - offsets[t + 1].y) * CGFloat(gCurr.height)).rounded())

        var bestDiff: Float = 0
        var bestX = x1
        var bestY = y1
        for y in y1...y2 {
            let py = max(0, min(gCurr.height - 1, y - dyPrev))
            let ny = max(0, min(gCurr.height - 1, y - dyNext))
            for x in x1...x2 {
                let px = max(0, min(gCurr.width - 1, x - dxPrev))
                let nx = max(0, min(gCurr.width - 1, x - dxNext))
                let cVal = Float(gCurr.data[y * gCurr.width + x])
                if cVal < 150.0 { continue }
                let pVal = Float(gPrev.data[py * gPrev.width + px])
                let nVal = Float(gNext.data[ny * gNext.width + nx])
                let diff = cVal - max(pVal, nVal)
                if diff >= 32.0 && diff > bestDiff {
                    bestDiff = diff
                    bestX = x
                    bestY = y
                }
            }
        }
        guard bestDiff > 0 else { return (0, .zero) }
        let fPt = CGPoint(x: CGFloat(bestX) / CGFloat(gCurr.width), y: CGFloat(bestY) / CGFloat(gCurr.height))
        return (bestDiff, CameraStabilizer.toWorld(frameNorm: fPt, offset: offsets[t]))
    }

    private func runCoreML(onCGImage cgImage: CGImage?, roiNorm: CGRect, minConf: Float) -> [(CGPoint, Float, TrackSource)] {
        guard let vnModel, let cgImage else { return [] }
        guard !roiNorm.isNull, !roiNorm.isEmpty, roiNorm.width > 0.001, roiNorm.height > 0.001 else { return [] }

        let visionROI = CGRect(
            x: roiNorm.origin.x,
            y: 1.0 - roiNorm.origin.y - roiNorm.height,
            width: roiNorm.width,
            height: roiNorm.height
        ).intersection(CGRect(x: 0, y: 0, width: 1, height: 1))
        guard !visionROI.isNull, !visionROI.isEmpty, visionROI.width > 0.001, visionROI.height > 0.001 else { return [] }

        return autoreleasepool {
            let req = VNCoreMLRequest(model: vnModel)
            // Use .scaleFill so ROI coordinates map 1:1 with zero letterbox shift
            req.imageCropAndScaleOption = .scaleFill
            req.regionOfInterest = visionROI
            let handler = VNImageRequestHandler(cgImage: cgImage, orientation: .up, options: [:])
            do {
                try handler.perform([req])
                if let results = req.results as? [VNRecognizedObjectObservation], !results.isEmpty {
                    return results.compactMap { obs in
                        guard obs.confidence >= minConf else { return nil }
                        let box = obs.boundingBox
                        if max(box.width, box.height) > 0.14 { return nil }
                        return (CGPoint(x: box.midX, y: 1.0 - box.midY), obs.confidence, .coreml)
                    }
                }
                if let featObs = req.results?.first as? VNCoreMLFeatureValueObservation,
                   let arr = featObs.featureValue.multiArrayValue {
                    return decodeRawYolo(arr, roiNorm: roiNorm, minConf: minConf)
                }
                return []
            } catch {
                return []
            }
        }
    }

    private func decodeRawYolo(_ arr: MLMultiArray, roiNorm: CGRect, minConf: Float) -> [(CGPoint, Float, TrackSource)] {
        let shape = arr.shape.map { $0.intValue }
        guard shape.count >= 2 else { return [] }

        // Stride-safe, bounds-checked byte reader (fixes ANE Float16 padded-stride NSRangeException!)
        let dataType = arr.dataType
        return arr.withUnsafeBytes { rawBuf in
            func readElement(at flatOffset: Int) -> Float {
                switch dataType {
                case .float32:
                    let byteOff = flatOffset * 4
                    guard byteOff >= 0 && byteOff + 4 <= rawBuf.count else { return 0 }
                    return rawBuf.loadUnaligned(fromByteOffset: byteOff, as: Float.self)
                case .float16:
                    let byteOff = flatOffset * 2
                    guard byteOff >= 0 && byteOff + 2 <= rawBuf.count else { return 0 }
                    return Float(rawBuf.loadUnaligned(fromByteOffset: byteOff, as: Float16.self))
                case .double:
                    let byteOff = flatOffset * 8
                    guard byteOff >= 0 && byteOff + 8 <= rawBuf.count else { return 0 }
                    return Float(rawBuf.loadUnaligned(fromByteOffset: byteOff, as: Double.self))
                default:
                    return 0
                }
            }

            // Case A: End-to-end YOLO26n output [1, N, 6] or [N, 6] where each row is [x1, y1, x2, y2, conf, class_id]
            let lastDim = shape.last ?? 0
            let secondLast = shape.count >= 2 ? shape[shape.count - 2] : 0
            if lastDim == 6 && secondLast > 0 {
                let sR = shape.count == 3 ? arr.strides[1].intValue : arr.strides[0].intValue
                let sC = shape.count == 3 ? arr.strides[2].intValue : arr.strides[1].intValue

                var maxCoord: Float = 0
                for r in 0..<min(secondLast, 50) {
                    let conf = readElement(at: r * sR + 4 * sC)
                    if conf >= minConf {
                        maxCoord = max(maxCoord, readElement(at: r * sR + 2 * sC), readElement(at: r * sR + 3 * sC))
                    }
                }
                let normDiv: CGFloat = maxCoord > 2.0 ? 640.0 : 1.0

                var dets: [(CGPoint, Float, TrackSource)] = []
                for r in 0..<secondLast {
                    let conf = readElement(at: r * sR + 4 * sC)
                    if conf < minConf { continue }
                    let x1 = CGFloat(readElement(at: r * sR + 0 * sC)) / normDiv
                    let y1 = CGFloat(readElement(at: r * sR + 1 * sC)) / normDiv
                    let x2 = CGFloat(readElement(at: r * sR + 2 * sC)) / normDiv
                    let y2 = CGFloat(readElement(at: r * sR + 3 * sC)) / normDiv
                    let bw = x2 - x1
                    let bh = y2 - y1
                    if bw <= 0 || bh <= 0 || max(bw, bh) > 0.16 { continue }
                    let midX = (x1 + x2) * 0.5
                    let midY = (y1 + y2) * 0.5
                    let fx = roiNorm.origin.x + midX * roiNorm.width
                    let fy = roiNorm.origin.y + midY * roiNorm.height
                    dets.append((CGPoint(x: fx, y: fy), conf, .coreml))
                }
                return dets.sorted { $0.1 > $1.1 }
            }

            // Case B: Classic YOLO [1, 5, N] or [5, N] where channels are [cx, cy, w, h, conf] in 640x640 pixel space
            let channels = shape.count == 3 ? shape[1] : shape[0]
            let anchors = shape.count == 3 ? shape[2] : shape[1]
            guard channels >= 5, anchors > 0 else { return [] }

            let sC = shape.count == 3 ? arr.strides[1].intValue : arr.strides[0].intValue
            let sA = shape.count == 3 ? arr.strides[2].intValue : arr.strides[1].intValue

            var cands: [(CGRect, Float)] = []
            for a in 0..<anchors {
                let conf = readElement(at: 4 * sC + a * sA)
                if conf < minConf { continue }
                let cx = CGFloat(readElement(at: 0 * sC + a * sA)) / 640.0
                let cy = CGFloat(readElement(at: 1 * sC + a * sA)) / 640.0
                let bw = CGFloat(readElement(at: 2 * sC + a * sA)) / 640.0
                let bh = CGFloat(readElement(at: 3 * sC + a * sA)) / 640.0
                if max(bw, bh) > 0.16 || bw <= 0 || bh <= 0 { continue }
                let rect = CGRect(x: cx - bw * 0.5, y: cy - bh * 0.5, width: bw, height: bh)
                cands.append((rect, conf))
            }
            guard !cands.isEmpty else { return [] }

            // Greedy NMS (IoU threshold 0.45)
            cands.sort { $0.1 > $1.1 }
            var kept: [(CGRect, Float)] = []
            for c in cands.prefix(64) {
                let overlaps = kept.contains { k in
                    let inter = k.0.intersection(c.0)
                    if inter.isNull || inter.isEmpty { return false }
                    let ia = inter.width * inter.height
                    let ua = k.0.width * k.0.height + c.0.width * c.0.height - ia
                    return ua > 0 && (ia / ua) > 0.45
                }
                if !overlaps { kept.append(c) }
            }

            // Map ROI-relative coordinates back to full-frame normalized top-left coords
            return kept.map { rect, conf in
                let fx = roiNorm.origin.x + rect.midX * roiNorm.width
                let fy = roiNorm.origin.y + rect.midY * roiNorm.height
                return (CGPoint(x: fx, y: fy), conf, .coreml)
            }
        }
    }

    private func getCandidates(
        cgImage: CGImage?,
        grays: [LumaBuffer],
        t: Int,
        offsets: [CGPoint],
        roiNorm: CGRect,
        isBrightSky: Bool,
        minDiff: Float,
        minLum: Float,
        allowStreak: Bool
    ) -> [(CGPoint, Float, TrackSource)] {
        guard !roiNorm.isNull, !roiNorm.isEmpty, roiNorm.width > 0, roiNorm.height > 0 else { return [] }
        var out: [(CGPoint, Float, TrackSource)] = []

        // 1) CoreML ROI detections
        for (pt, conf, src) in runCoreML(onCGImage: cgImage, roiNorm: roiNorm, minConf: 0.04) {
            let wPt = CameraStabilizer.toWorld(frameNorm: pt, offset: offsets[t])
            out.append((wPt, conf, src))
        }

        // 2) Stabilized 3-frame temporal top-hat peak in ROI
        if t > 0 && t < grays.count - 1 {
            let gPrev = grays[t - 1]
            let gCurr = grays[t]
            let gNext = grays[t + 1]
            let x1 = max(0, min(gCurr.width - 1, Int(roiNorm.minX * CGFloat(gCurr.width))))
            let y1 = max(0, min(gCurr.height - 1, Int(roiNorm.minY * CGFloat(gCurr.height))))
            let x2 = max(0, min(gCurr.width - 1, Int(roiNorm.maxX * CGFloat(gCurr.width))))
            let y2 = max(0, min(gCurr.height - 1, Int(roiNorm.maxY * CGFloat(gCurr.height))))

            var bestDiff: Float = 0
            var bestX = x1
            var bestY = y1
            let dxPrev = Int(((offsets[t].x - offsets[t - 1].x) * CGFloat(gCurr.width)).rounded())
            let dyPrev = Int(((offsets[t].y - offsets[t - 1].y) * CGFloat(gCurr.height)).rounded())
            let dxNext = Int(((offsets[t].x - offsets[t + 1].x) * CGFloat(gCurr.width)).rounded())
            let dyNext = Int(((offsets[t].y - offsets[t + 1].y) * CGFloat(gCurr.height)).rounded())

            if x1 <= x2 && y1 <= y2 {
                for y in y1...y2 {
                    let py = max(0, min(gCurr.height - 1, y - dyPrev))
                    let ny = max(0, min(gCurr.height - 1, y - dyNext))
                    for x in x1...x2 {
                        let px = max(0, min(gCurr.width - 1, x - dxPrev))
                        let nx = max(0, min(gCurr.width - 1, x - dxNext))
                        let cVal = Float(gCurr.data[y * gCurr.width + x])
                        let pVal = Float(gPrev.data[py * gPrev.width + px])
                        let nVal = Float(gNext.data[ny * gNext.width + nx])
                        let diff = isBrightSky ? (min(pVal, nVal) - cVal) : (cVal - max(pVal, nVal))
                        if diff >= minDiff && (isBrightSky || cVal >= minLum) && diff > bestDiff {
                            bestDiff = diff
                            bestX = x
                            bestY = y
                        }
                    }
                }
            }
            if bestDiff >= minDiff {
                let fPt = CGPoint(x: CGFloat(bestX) / CGFloat(gCurr.width), y: CGFloat(bestY) / CGFloat(gCurr.height))
                let wPt = CameraStabilizer.toWorld(frameNorm: fPt, offset: offsets[t])
                out.append((wPt, min(0.95, bestDiff / 80.0), .tophat))
            }
        }
        _ = allowStreak
        return out
    }

    private func makeRoi(cx: CGFloat, cy: CGFloat, rw: CGFloat, rh: CGFloat) -> CGRect {
        let wC = min(1.0, rw)
        let hC = min(1.0, rh)
        let x = max(0.0, min(1.0 - wC, cx - wC * 0.5))
        let y = max(0.0, min(1.0 - hC, cy - hC * 0.5))
        return CGRect(x: x, y: y, width: wC, height: hC)
    }

    private func buildSmoothedCurve(detections: [TrackedPoint], t0: Int, endFrame: Int, fps: Double) -> ([CGPoint], [Double]) {
        guard detections.count >= 2, endFrame > t0 else {
            return (detections.map { CGPoint(x: $0.worldX, y: $0.worldY) }, detections.map { $0.timeSec })
        }
        let len = endFrame - t0 + 1
        var wx = [Double](repeating: detections[0].worldX, count: len)
        var wy = [Double](repeating: detections[0].worldY, count: len)

        for k in 0..<(detections.count - 1) {
            let a = detections[k]
            let b = detections[k + 1]
            let span = max(1, b.frameIndex - a.frameIndex)
            for f in a.frameIndex...min(endFrame, b.frameIndex) {
                let u = Double(f - a.frameIndex) / Double(span)
                let idx = f - t0
                if idx >= 0 && idx < len {
                    wx[idx] = a.worldX + (b.worldX - a.worldX) * u
                    wy[idx] = a.worldY + (b.worldY - a.worldY) * u
                }
            }
        }
        for _ in 0..<4 {
            var nx = wx
            var ny = wy
            for j in 1..<(len - 1) {
                nx[j] = 0.25 * wx[j - 1] + 0.5 * wx[j] + 0.25 * wx[j + 1]
                ny[j] = 0.25 * wy[j - 1] + 0.5 * wy[j] + 0.25 * wy[j + 1]
            }
            wx = nx
            wy = ny
        }
        let pts = (0..<len).map { CGPoint(x: wx[$0], y: wy[$0]) }
        let ts = (0..<len).map { Double(t0 + $0) / fps }
        return (pts, ts)
    }
}
