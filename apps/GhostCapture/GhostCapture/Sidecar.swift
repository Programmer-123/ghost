import Foundation

/// What GhostCapture writes beside each clip, as <clip>.json.
///
/// Keys are written in snake_case (JSONEncoder.convertToSnakeCase), so `frameTimesUs`
/// becomes `frame_times_us`. services/capture/sidecar.py reads this file and checks it is
/// complete; change both together. Every time is in seconds unless the name says otherwise.
struct Sidecar: Codable {
    static let schemaVersion = "ghostcapture-sidecar/1"

    var schema = Sidecar.schemaVersion
    var app = "GhostCapture"
    var appVersion: String
    var block: String
    var videoFile: String
    var deviceModel: String  // the hardware id, such as iPhone16,1 (never the phone's name)
    var iosVersion: String
    var video: VideoInfo
    var exposure: ExposureInfo
    var audio: AudioInfo
    var clock: ClockInfo
    var recording: RecordingInfo
    var frames: FrameInfo
}

struct VideoInfo: Codable {
    var width: Int
    var height: Int
    var fps: Double  // the frame rate the camera was set to
    var formatMaxFps: Double  // the most this format offers
    var codec: String  // "hevc", or "h264" if the phone cannot write HEVC here
    var pixelFormat: String
    var lens: String
    var fieldOfViewDeg: Double  // horizontal
    var orientation: String  // "landscape_right": the phone's charging port on your right
    var stabilization: String
    var formatNote: String?  // set when the phone had no 1920x1080 at 240 fps
}

struct ExposureInfo: Codable {
    var shutterS: Double  // the exposure time at the first frame
    var shutterLabel: String  // the shutter you picked, such as "1/1000"
    var iso: Double
    var isoMin: Double
    var isoMax: Double
    var exposureLocked: Bool
    var focusLocked: Bool
    var whiteBalanceLocked: Bool
    var lensPosition: Double
}

struct AudioInfo: Codable {
    var sampleRateHz: Double
    var channels: Int
    var format: String  // "lpcm_s16le": uncompressed 16-bit samples
    var sessionCategory: String
    var sessionMode: String  // "AVAudioSessionModeMeasurement" turns off the automatic gain and voice processing
    var input: String
    var dataSource: String?
    var polarPattern: String?
    var inputGain: Double?
    var inputGainSettable: Bool
    var windNoiseRemoval: String  // "off", or "not offered"
}

struct ClockInfo: Codable {
    /// Wall-clock time (UTC, ms since 1970) of the first video frame and of the first audio
    /// sample in the file. Both come from the capture clock plus one offset to UTC, so the
    /// gap between them is as exact as the capture clock; the offset itself is good to
    /// about pairing_gap_us plus the phone's own clock error.
    var firstVideoFrameUtcMs: Double
    var firstAudioSampleUtcMs: Double?
    var hostToUtcOffsetS: Double
    var pairingGapUs: Double
    var clock: String
    var firstVideoPtsS: Double
    var firstAudioPtsS: Double?
}

struct RecordingInfo: Codable {
    var startedUtc: String  // ISO 8601
    var durationS: Double
    var stoppedBy: String
    var thermalStart: String
    var thermalEnd: String
    var freeBytesStart: Int64
    var freeBytesEnd: Int64
}

struct FrameInfo: Codable {
    var count: Int  // frames in the file
    var droppedByCamera: Int  // frames the camera dropped before the app saw them
    var droppedByWriter: Int  // frames the app could not write in time
    var dropped: [DroppedFrame]
    /// Each frame's presentation time in the file, in microseconds after the first frame.
    /// Gaps of more than one frame period are dropped frames. Map a sound's time to the
    /// nearest of these, never to frame number / fps (audit H3).
    var frameTimesUs: [Int64]
}

struct DroppedFrame: Codable {
    var tS: Double  // seconds after the first frame
    var reason: String
    var byWriter: Bool
}

enum SidecarWriter {
    static func write(_ sidecar: Sidecar, to url: URL) throws {
        let encoder = JSONEncoder()
        encoder.keyEncodingStrategy = .convertToSnakeCase
        encoder.outputFormatting = [.sortedKeys]
        let data = try encoder.encode(sidecar)
        try data.write(to: url, options: .atomic)
    }

    /// The hardware id (for example iPhone16,1). The phone's own name is personal, so it is never read.
    static func deviceModel() -> String {
        var info = utsname()
        uname(&info)
        let bytes = Mirror(reflecting: info.machine).children.compactMap { $0.value as? Int8 }
        let chars = bytes.prefix { $0 != 0 }.map { Character(UnicodeScalar(UInt8(bitPattern: $0))) }
        return String(chars)
    }
}
