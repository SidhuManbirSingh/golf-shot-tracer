import AVFoundation
import CoreMedia
import Foundation

/// High-frame-rate AVFoundation rear-camera capture for down-the-line golf swings.
final class ShotTracerCamera: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    private let session = AVCaptureSession()
    private let outputQueue = DispatchQueue(label: "com.golfshottracer.camera", qos: .userInteractive)
    private let onFrame: (CVPixelBuffer, CMTime) -> Void

    init(onFrame: @escaping (CVPixelBuffer, CMTime) -> Void) {
        self.onFrame = onFrame
        super.init()
    }

    func configure(targetFps: Double = 120.0) throws {
        session.beginConfiguration()
        defer { session.commitConfiguration() }

        guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back) else {
            throw NSError(domain: "ShotTracerCamera", code: 1, userInfo: [NSLocalizedDescriptionKey: "Rear camera unavailable"])
        }

        let input = try AVCaptureDeviceInput(device: device)
        if session.canAddInput(input) {
            session.addInput(input)
        }

        // Select highest-FPS 1080p/720p format supporting targetFps (120 or 240 fps)
        if let bestFormat = device.formats.first(where: { fmt in
            let dims = CMVideoFormatDescriptionGetDimensions(fmt.formatDescription)
            let supportsFps = fmt.videoSupportedFrameRateRanges.contains { $0.maxFrameRate >= targetFps }
            return supportsFps && dims.width >= 1280
        }) {
            try device.lockForConfiguration()
            device.activeFormat = bestFormat
            device.activeVideoMinFrameDuration = CMTime(value: 1, timescale: CMTimeScale(targetFps))
            device.activeVideoMaxFrameDuration = CMTime(value: 1, timescale: CMTimeScale(targetFps))
            device.unlockForConfiguration()
        }

        let output = AVCaptureVideoDataOutput()
        output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        output.alwaysDiscardsLateVideoFrames = false
        output.setSampleBufferDelegate(self, queue: outputQueue)
        if session.canAddOutput(output) {
            session.addOutput(output)
        }
    }

    func start() {
        outputQueue.async { [weak self] in
            self?.session.startRunning()
        }
    }

    func stop() {
        outputQueue.async { [weak self] in
            self?.session.stopRunning()
        }
    }

    func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        guard let buffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let pts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
        onFrame(buffer, pts)
    }
}
