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
    /// Only when the Watch switch was on for this clip. Absent otherwise, so a clip recorded
    /// without the watch has the same sidecar as before the watch app existed.
    var watch: SidecarWatch?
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

/// The watch app's part in this clip. Its own files arrive after the clip stops.
struct SidecarWatch: Codable {
    var recordingId: String  // the watch app's recording id: this clip's base name
    var startSent: Bool  // false: the watch was not reachable as recording started, so there is no watch file
    var note: String
    var clockFile: String  // beside this sidecar: the watch's clock pings as they reached this phone (WatchClockFile)
    var motionFolder: String  // beside this sidecar, once the watch sends them: WristMotion.csv and watch.json
}

/// <clip base>.watchclock.json beside the clip: this phone's own copy of the watch's clock pings,
/// so the clip's folder has them even if the watch's files never arrive. "clock" has the keys of
/// the watch's watch.json, so services/wrist/watch_app.py reads either; change them together.
struct WatchClockFile: Codable {
    static let schemaVersion = "ghostcapture-watchclock/1"
    static let maxRoundTripS = 0.5  // a slower ping is a stall, not a measurement (as in watch_app.py)

    var schema = WatchClockFile.schemaVersion
    var recordingId: String
    var block: String
    var clock: WatchClockPings

    /// Adds one burst's pings (replacing that burst if it came twice) and picks, for each burst,
    /// the ping with the shortest round trip. rows: [t1, t2, t3, t4] per ping.
    mutating func merge(burst: String, rows: [[Double]], uptimeAtZeroS: Double?, uptimeToUnixS: Double?) {
        clock.exchanges.removeAll { $0.burst == burst }
        clock.exchanges += rows.filter { $0.count == 4 && $0.allSatisfy { $0.isFinite } }.map {
            WatchPing(burst: burst, watchSendS: $0[0], phoneReceiveS: $0[1], phoneReplyS: $0[2], watchReceiveS: $0[3])
        }
        clock.exchanges.sort { $0.watchSendS < $1.watchSendS }
        if let uptimeAtZeroS { clock.uptimeAtZeroS = uptimeAtZeroS }
        if let uptimeToUnixS { clock.uptimeToUnixS = uptimeToUnixS }
        var bursts: [String] = []
        for p in clock.exchanges where !bursts.contains(p.burst) { bursts.append(p.burst) }
        clock.chosen = bursts.compactMap { b in Self.best(clock.exchanges.filter { $0.burst == b }) }
        let top = clock.chosen.min { $0.boundS < $1.boundS }
        clock.offsetS = top?.offsetS
        clock.boundS = top?.boundS
        clock.offsetBurst = top?.burst
    }

    /// The minimum-delay rule: the ping with the shortest round trip, off by at most half of it.
    static func best(_ pings: [WatchPing]) -> ChosenPing? {
        let good = pings.filter { $0.roundTripS > 0 && $0.roundTripS <= maxRoundTripS && $0.phoneReplyS >= $0.phoneReceiveS }
        guard let p = good.min(by: { $0.roundTripS < $1.roundTripS }) else { return nil }
        return ChosenPing(burst: p.burst, offsetS: p.offsetS, boundS: p.roundTripS / 2, roundTripS: p.roundTripS,
                          watchS: (p.watchSendS + p.watchReceiveS) / 2, pingsInBurst: pings.count)
    }

    static func read(_ url: URL) -> WatchClockFile? {
        guard let data = try? Data(contentsOf: url) else { return nil }
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return try? decoder.decode(WatchClockFile.self, from: data)
    }

    static func write(_ file: WatchClockFile, to url: URL) throws {
        let encoder = JSONEncoder()
        encoder.keyEncodingStrategy = .convertToSnakeCase
        encoder.outputFormatting = [.sortedKeys]
        try encoder.encode(file).write(to: url, options: .atomic)
    }
}

struct WatchClockPings: Codable {
    var watchClock = "watch uptime (ProcessInfo.systemUptime on the watch, the base of its motion time stamps)"
    var phoneClock = "this phone's capture clock (the clip sidecar's clock.first_video_pts_s and first_audio_pts_s)"
    var uptimeAtZeroS: Double?  // watch uptime at the watch file's seconds_elapsed = 0
    var uptimeToUnixS: Double?  // the watch's Unix time minus its uptime
    var exchanges: [WatchPing] = []
    var chosen: [ChosenPing] = []  // per burst, the ping with the shortest round trip
    var offsetS: Double?  // the chosen offset with the smallest bound: phone capture clock minus watch uptime
    var boundS: Double?  // the most offset_s can be off: half that ping's round trip
    var offsetBurst: String?
    var note = "offset = phone clock - watch uptime = ((t2 - t1) + (t3 - t4)) / 2 from the ping with the shortest round trip, off by at most half of it: (t4 - t1) - (t3 - t2), halved. Bluetooth round trips are tens of ms, so the claps stay the fine sync unless the bench test says otherwise."
}

struct WatchPing: Codable {
    var burst: String
    var watchSendS: Double  // t1, watch uptime
    var phoneReceiveS: Double  // t2, this phone's capture clock
    var phoneReplyS: Double  // t3, this phone's capture clock
    var watchReceiveS: Double  // t4, watch uptime

    var offsetS: Double { ((phoneReceiveS - watchSendS) + (phoneReplyS - watchReceiveS)) / 2 }
    var roundTripS: Double { (watchReceiveS - watchSendS) - (phoneReplyS - phoneReceiveS) }
}

struct ChosenPing: Codable {
    var burst: String
    var offsetS: Double  // phone capture clock minus watch uptime
    var boundS: Double  // +- this: half the round trip
    var roundTripS: Double
    var watchS: Double  // when, on the watch's uptime: (t1 + t4) / 2
    var pingsInBurst: Int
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
