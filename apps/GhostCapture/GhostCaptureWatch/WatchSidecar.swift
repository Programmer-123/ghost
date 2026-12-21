import Foundation
import WatchKit

/// What the watch app writes beside WristMotion.csv, as watch.json.
///
/// Keys are written in snake_case (JSONEncoder.convertToSnakeCase), like the phone's clip
/// sidecar, so `uptimeAtZeroS` becomes `uptime_at_zero_s`. services/wrist/watch_app.py reads
/// this file and its test checks these names; change both together. Every time is in seconds
/// unless the name says otherwise.
struct WatchSidecar: Codable {
    static let schemaVersion = "ghostcapture-watch/1"

    var schema = WatchSidecar.schemaVersion
    var app = "GhostCaptureWatch"
    var appVersion: String
    var recordingId: String  // the clip's base name (GC_<stamp>_<block>) when the phone started it
    var block: String
    var startedBy: String  // "phone" or "watch"
    var stoppedBy: String
    var startedUtc: String  // ISO 8601, on the watch's own clock
    var deviceModel: String  // the hardware id, such as Watch4,2 (never the watch's name)
    var watchosVersion: String
    var sessionType: String  // what kept the app running with the wrist down
    var motion: MotionInfo
    var clock: WatchClockInfo
    var buzz: BuzzLog?  // only for a buzz test or buzz check (BuzzCore.swift); the key is left out otherwise
}

struct MotionInfo: Codable {
    var file: String  // "WristMotion.csv"
    var referenceFrame: String  // "xArbitraryZVertical": a Series 4 has no compass
    var requestedRateHz: Double
    var achievedRateHz: Double?  // 1 / the median interval between samples
    var sampleCount: Int
    var durationS: Double  // first to last sample
    var gapCount: Int  // intervals longer than 1.5 sample periods
    var longestGapS: Double
    var gaps: [MotionGap]  // the first 500
    var units: String
}

struct MotionGap: Codable {
    var tS: Double  // seconds_elapsed of the sample after the gap
    var gapS: Double
}

struct WatchClockInfo: Codable {
    var watchClock: String
    var phoneClock: String
    var uptimeAtZeroS: Double  // watch uptime at seconds_elapsed = 0
    var uptimeToUnixS: Double  // Unix time minus uptime on the watch's own clock (the CSV's time column)
    var exchanges: [ClockExchange]
    var note: String
}

/// One WatchConnectivity ping from the watch. The phone's two times are on the clip
/// sidecar's capture clock (clock.first_video_pts_s); the watch's are its uptime.
struct ClockExchange: Codable {
    var burst: String  // "start" or "end"
    var watchSendS: Double  // t1
    var phoneReceiveS: Double  // t2
    var phoneReplyS: Double  // t3
    var watchReceiveS: Double  // t4
}

enum WatchSidecarWriter {
    static func write(_ sidecar: WatchSidecar, to url: URL) throws {
        let encoder = JSONEncoder()
        encoder.keyEncodingStrategy = .convertToSnakeCase
        encoder.outputFormatting = [.sortedKeys]
        try encoder.encode(sidecar).write(to: url, options: .atomic)
    }

    /// The hardware id (for example Watch4,2). The watch's own name is personal, so it is never read.
    static func deviceModel() -> String {
        var info = utsname()
        uname(&info)
        let bytes = Mirror(reflecting: info.machine).children.compactMap { $0.value as? Int8 }
        let chars = bytes.prefix { $0 != 0 }.map { Character(UnicodeScalar(UInt8(bitPattern: $0))) }
        return String(chars)
    }

    static func watchosVersion() -> String { WKInterfaceDevice.current().systemVersion }
}
