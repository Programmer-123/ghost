import CoreMotion
import Foundation

/// Core Motion's device motion at the highest rate the watch gives (100 Hz on a Series 4),
/// written as it arrives to WristMotion.csv in Sensor Logger's watch layout, so
/// services/wrist/watch_export.py and sync.run read it unchanged.
///
/// Units as Core Motion gives them: acceleration (gravity removed) and gravity in g, rotation
/// rate in rad/s, attitude as a unit quaternion in the xArbitraryZVertical frame. `time` is
/// Unix nanoseconds on the watch's own clock and `seconds_elapsed` counts from the
/// recording's start; both come from CMLogItem.timestamp, which is on the watch's uptime.
final class MotionRecorder {
    static let requestedRateHz = 100.0
    static let fileName = "WristMotion.csv"
    /// services/wrist/tests/test_watch_app.py reads this line from this file: keep it on one line.
    static let csvHeader = "time,seconds_elapsed,rotationRateX,rotationRateY,rotationRateZ,accelerationX,accelerationY,accelerationZ,gravityX,gravityY,gravityZ,quaternionW,quaternionX,quaternionY,quaternionZ"
    /// One row: Unix ns, then 10 values with 6 decimals and the quaternion with 7. The test builds its rows with this format.
    static let rowFormat = "%lld,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.7f,%.7f,%.7f,%.7f\n"
    static let maxListedGaps = 500

    struct Summary {
        var sampleCount: Int
        var achievedRateHz: Double?
        var durationS: Double
        var gapCount: Int
        var longestGapS: Double
        var gaps: [MotionGap]
        var error: String?
    }

    struct RecorderError: LocalizedError {
        let errorDescription: String?
        init(_ text: String) { errorDescription = text }
    }

    private let manager = CMMotionManager()
    private let queue: OperationQueue = {
        let q = OperationQueue()
        q.maxConcurrentOperationCount = 1
        q.qualityOfService = .userInitiated
        q.name = "ghostwatch.motion"
        return q
    }()

    // Only touched on `queue`.
    private var handle: FileHandle?
    private var pending = ""
    private var pendingRows = 0
    private var count = 0
    private var firstT: Double?
    private var lastT: Double?
    private var intervals: [Float] = []
    private var gaps: [MotionGap] = []
    private var gapCount = 0
    private var longestGap = 0.0
    private var uptimeZero = 0.0
    private var uptimeToUnix = 0.0
    private var writeError: String?
    private var onSample: ((Double, BuzzVec) -> Void)?  // the buzz test; nil in every other recording

    // What the screen shows, read from the main thread.
    private let liveLock = NSLock()
    private var liveSamples = 0
    private var liveRate = 0.0

    var isAvailable: Bool { manager.isDeviceMotionAvailable }

    var live: (samples: Int, rateHz: Double) {
        liveLock.lock()
        defer { liveLock.unlock() }
        return (liveSamples, liveRate)
    }

    /// Starts writing to `file`. seconds_elapsed counts from `uptimeZero` (watch uptime), and
    /// `uptimeToUnix` turns uptime into the Unix time of the `time` column. `onSample`, when given, gets every
    /// written sample on the motion queue: seconds_elapsed and the total acceleration (user + gravity) in g.
    func start(file: URL, uptimeZero: Double, uptimeToUnix: Double, onSample: ((Double, BuzzVec) -> Void)? = nil) throws {
        guard manager.isDeviceMotionAvailable else {
            throw RecorderError("This watch gives no device motion.")
        }
        guard FileManager.default.createFile(atPath: file.path, contents: Data((Self.csvHeader + "\n").utf8)) else {
            throw RecorderError("Could not create \(file.lastPathComponent).")
        }
        let h = try FileHandle(forWritingTo: file)
        try h.seekToEnd()
        // Queued after any recording still finishing, so its file closes first.
        queue.addOperation { [self] in
            handle = h
            pending = ""
            pendingRows = 0
            count = 0
            firstT = nil
            lastT = nil
            intervals = []
            intervals.reserveCapacity(40_000)
            gaps = []
            gapCount = 0
            longestGap = 0
            self.uptimeZero = uptimeZero
            self.uptimeToUnix = uptimeToUnix
            writeError = nil
            self.onSample = onSample
            setLive(0, 0)
        }
        manager.deviceMotionUpdateInterval = 1.0 / Self.requestedRateHz
        manager.startDeviceMotionUpdates(using: .xArbitraryZVertical, to: queue) { [weak self] motion, error in
            guard let self else { return }
            if let motion {
                self.append(motion)
            } else if let error {
                self.writeError = error.localizedDescription
            }
        }
    }

    /// Stops, closes the file and hands back what was recorded (on the motion queue).
    func stop(completion: @escaping (Summary) -> Void) {
        manager.stopDeviceMotionUpdates()
        queue.addOperation { [self] in
            flush()
            if let h = handle {
                try? h.synchronize()
                try? h.close()
            }
            handle = nil
            onSample = nil
            let sorted = intervals.sorted()
            let median = sorted.isEmpty ? nil : Double(sorted[sorted.count / 2])
            var duration = 0.0
            if let f = firstT, let l = lastT { duration = l - f }
            completion(Summary(sampleCount: count, achievedRateHz: median.map { 1 / $0 }, durationS: duration,
                               gapCount: gapCount, longestGapS: longestGap, gaps: gaps, error: writeError))
        }
    }

    private func append(_ m: CMDeviceMotion) {
        guard handle != nil else { return }
        let t = m.timestamp
        if let last = lastT {
            let dt = t - last
            guard dt > 0 else { return }  // a repeated time stamp
            intervals.append(Float(dt))
            if dt > 1.5 / Self.requestedRateHz {
                gapCount += 1
                longestGap = max(longestGap, dt)
                if gaps.count < Self.maxListedGaps { gaps.append(MotionGap(tS: t - uptimeZero, gapS: dt)) }
            }
        } else {
            firstT = t
        }
        lastT = t
        count += 1
        let ns = Int64(((t + uptimeToUnix) * 1e9).rounded())
        let r = m.rotationRate, a = m.userAcceleration, g = m.gravity, q = m.attitude.quaternion
        pending += String(format: Self.rowFormat, ns, t - uptimeZero, r.x, r.y, r.z, a.x, a.y, a.z,
                          g.x, g.y, g.z, q.w, q.x, q.y, q.z)
        pendingRows += 1
        onSample?(t - uptimeZero, BuzzVec(x: a.x + g.x, y: a.y + g.y, z: a.z + g.z))
        if pendingRows >= 100 { flush() }  // about once a second
        if count % 25 == 0, let f = firstT, t > f {
            setLive(count, Double(count - 1) / (t - f))
        }
    }

    private func flush() {
        guard !pending.isEmpty, let h = handle else { return }
        do {
            try h.write(contentsOf: Data(pending.utf8))
        } catch {
            writeError = error.localizedDescription
        }
        pending = ""
        pendingRows = 0
    }

    private func setLive(_ samples: Int, _ rate: Double) {
        liveLock.lock()
        liveSamples = samples
        liveRate = rate
        liveLock.unlock()
    }
}
