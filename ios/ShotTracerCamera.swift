import AVFoundation
import CoreMedia
import Foundation

/// High-frame-rate AVFoundation rear-camera capture for down-the-line golf swings.
final class ShotTracerCamera: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    private let session = AVCaptureSession()
    private let outputQueue = DispatchQueue(label: "com.golfshottracer.camera", qos: .userInteractive)
    private let onFrame: (CVPixelBuffer, CMTime) -> Void
    private var isConfigured = false

    var captureSession: AVCaptureSession { session }

    init(onFrame: @escaping (CVPixelBuffer, CMTime) -> Void) {
        self.onFrame = onFrame
        super.init()
    }

    func configure(targetFps: Double = 60.0) throws {
        session.beginConfiguration()
        defer { session.commitConfiguration() }

        if !isConfigured {
            guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back) else {
                throw NSError(domain: "ShotTracerCamera", code: 1, userInfo: [NSLocalizedDescriptionKey: "Rear camera unavailable"])
            }

            let input = try AVCaptureDeviceInput(device: device)
            if session.canAddInput(input) {
                session.addInput(input)
            }

            let output = AVCaptureVideoDataOutput()
            output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
            output.alwaysDiscardsLateVideoFrames = true
            output.setSampleBufferDelegate(self, queue: outputQueue)
            if session.canAddOutput(output) {
                session.addOutput(output)
            }

            if let connection = output.connection(with: .video) {
                if connection.isVideoRotationAngleSupported(90) {
                    connection.videoRotationAngle = 90
                }
            }
            isConfigured = true
        }

        // Select best format supporting targetFps (30, 60, or 120 fps)
        if let device = (session.inputs.first as? AVCaptureDeviceInput)?.device,
           let bestFormat = device.formats.first(where: { fmt in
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
