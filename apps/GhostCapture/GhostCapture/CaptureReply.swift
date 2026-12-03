import Foundation

// What the Mac answers, read defensively: a key the phone does not know is ignored, and a key that is
// missing, null or of another type becomes nil instead of an error. So a newer or older Mac never breaks
// the phone; the screen just shows less.
//
// Two replies are read here:
// - PUT /capture/{file} (services/pipeline/capture_route.py): CaptureReply, for a clip and for a sidecar.
// - POST /remote/coach (services/pipeline/remote_route.py): CoachReply.
// Both answer a refusal as {"ok": false, "stage_failed": ..., "detail": "plain words"}.

extension KeyedDecodingContainer {
    /// A field that may be missing, null, or not the type expected: nil, never an error.
    func lenient<T: Decodable>(_ type: T.Type, _ key: Key) -> T? {
        guard let value = try? decodeIfPresent(type, forKey: key) else { return nil }
        return value
    }
}

/// The reply to a clip's PUT (201 complete, or 422 measured but not complete), or to a refused one.
struct CaptureReply: Decodable {
    var ok: Bool?
    var complete: Bool?
    var stageFailed: String?
    var reason: String?
    var detail: String?
    var session: String?
    var clip: String?
    var hits: Int?
    var rows: [HitRow]?
    var label: String?
    var block: String?
    var played: Int?
    var playedChecked: Bool?
    var rowsMatchPlayed: Bool?
    var seconds: Double?
    var sinceStopS: Double?
    var targetS: Double?
    var alreadyHere: Bool?
    var table: TableInfo?

    enum CodingKeys: String, CodingKey {
        case ok, complete, reason, detail, session, clip, hits, rows, label, block, played, seconds, table
        case stageFailed = "stage_failed"
        case playedChecked = "played_checked"
        case rowsMatchPlayed = "rows_match_played"
        case sinceStopS = "since_stop_s"
        case targetS = "target_s"
        case alreadyHere = "already_here"
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        ok = c.lenient(Bool.self, .ok)
        complete = c.lenient(Bool.self, .complete)
        stageFailed = c.lenient(String.self, .stageFailed)
        reason = c.lenient(String.self, .reason)
        detail = c.lenient(String.self, .detail)
        session = c.lenient(String.self, .session)
        clip = c.lenient(String.self, .clip)
        hits = c.lenient(Int.self, .hits)
        rows = c.lenient([HitRow].self, .rows)
        label = c.lenient(String.self, .label)
        block = c.lenient(String.self, .block)
        played = c.lenient(Int.self, .played)
        playedChecked = c.lenient(Bool.self, .playedChecked)
        rowsMatchPlayed = c.lenient(Bool.self, .rowsMatchPlayed)
        seconds = c.lenient(Double.self, .seconds)
        sinceStopS = c.lenient(Double.self, .sinceStopS)
        targetS = c.lenient(Double.self, .targetS)
        alreadyHere = c.lenient(Bool.self, .alreadyHere)
        table = c.lenient(TableInfo.self, .table)
    }

    /// True when the reply carries a clip's measurements (complete or not), not only a refusal.
    var isMeasured: Bool {
        complete != nil || hits != nil || rows != nil
    }

    /// The ids the Mac's hit table holds for this clip's hits: what the coach is asked about.
    /// None when the Mac says the table was not written, because the coach could not read those hits.
    var hitIds: [String] {
        guard let table, table.written != false else { return [] }
        return table.hitIds ?? []
    }
}

/// What happened to the clip's rows in the Mac's hit table.
struct TableInfo: Decodable {
    var written: Bool?
    var why: String?
    var hitIds: [String]?

    enum CodingKeys: String, CodingKey {
        case written, why
        case hitIds = "hit_ids"
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        written = c.lenient(Bool.self, .written)
        why = c.lenient(String.self, .why)
        hitIds = c.lenient([String].self, .hitIds)
    }
}

/// One hit row, with only the few numbers the phone shows. The Mac measured them; the phone only prints them.
struct HitRow: Decodable {
    var hitId: String?
    var hitNo: Int?
    var speedLaunchMps: Double?
    var wallXM: Double?
    var wallYM: Double?
    var missM: Double?
    var clean: Bool?
    var flags: String?

    enum CodingKeys: String, CodingKey {
        case clean, flags
        case hitId = "hit_id"
        case hitNo = "hit_no"
        case speedLaunchMps = "speed_launch_mps"
        case wallXM = "wall_x_m"
        case wallYM = "wall_y_m"
        case missM = "miss_m"
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        hitId = c.lenient(String.self, .hitId)
        hitNo = c.lenient(Int.self, .hitNo)
        speedLaunchMps = c.lenient(Double.self, .speedLaunchMps)
        wallXM = c.lenient(Double.self, .wallXM)
        wallYM = c.lenient(Double.self, .wallYM)
        missM = c.lenient(Double.self, .missM)
        clean = c.lenient(Bool.self, .clean)
        flags = c.lenient(String.self, .flags)
    }
}

/// A number the way the Mac's tools give it: the value, its unit, its label (MEASURED, PREDICTED or MOCK)
/// and, when it has one, the word it is quoted with ("closer", "more").
struct Quantity: Decodable {
    var value: Double?
    var unit: String?
    var label: String?
    var unc: Double?
    var direction: String?

    enum CodingKeys: String, CodingKey {
        case value, unit, label, unc, direction
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        value = c.lenient(Double.self, .value)
        unit = c.lenient(String.self, .unit)
        label = c.lenient(String.self, .label)
        unc = c.lenient(Double.self, .unc)
        direction = c.lenient(String.self, .direction)
    }

    /// The number as the Mac sent it, with no rounding of the phone's own: 84 -> "84", 10.4 -> "10.4".
    static func plain(_ v: Double) -> String {
        if v.isFinite, v == v.rounded(), abs(v) < 1e12 {
            return String(Int64(v))
        }
        return String(v)
    }

    /// A number with its unit: "84 cm", "10.4°", "62%".
    static func withUnit(_ number: String, _ unit: String?) -> String {
        guard let unit, !unit.isEmpty else { return number }
        if unit == "deg" {
            return number + "°"
        }
        if unit == "%" {
            return number + "%"
        }
        return number + " " + unit
    }

    /// "84 cm", "-12 cm", "10.4°": the value as sent, with its unit, or nil when there is no value.
    var amount: String? {
        guard let value else { return nil }
        return Quantity.withUnit(Quantity.plain(value), unit)
    }

    /// The number the way the Mac's tools mean it to be quoted. With a direction word the word carries the
    /// sign, so the size is printed without it: -12 cm with "further away" reads "12 cm further away".
    /// With no direction word, the amount as sent. nil when there is no value.
    var text: String? {
        guard let value else { return nil }
        guard let direction, !direction.isEmpty else { return amount }
        return Quantity.withUnit(Quantity.plain(abs(value)), unit) + " " + direction
    }
}

/// A low and a high (and sometimes a middle) of the same thing.
struct QuantityRange: Decodable {
    var middle: Quantity?
    var low: Quantity?
    var high: Quantity?

    enum CodingKeys: String, CodingKey {
        case middle, low, high
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        middle = c.lenient(Quantity.self, .middle)
        low = c.lenient(Quantity.self, .low)
        high = c.lenient(Quantity.self, .high)
    }

    /// "43 to 102 cm closer", or nil when either end is missing. Ends that point different ways are each
    /// written in full: "5 cm further away to 30 cm closer".
    var text: String? {
        guard let low, let high, let lowValue = low.value, let lowText = low.text, let highText = high.text else {
            return nil
        }
        let sameWord = (low.direction ?? "") == (high.direction ?? "")
        if low.unit == high.unit, sameWord {
            let lowNumber = (low.direction ?? "").isEmpty ? lowValue : abs(lowValue)
            return Quantity.plain(lowNumber) + " to " + highText
        }
        return lowText + " to " + highText
    }
}

/// The fix the coach logged a prediction for.
struct CoachFix: Decodable {
    var id: String?
    var name: String?
    var size: Quantity?
    var caption: String?

    enum CodingKeys: String, CodingKey {
        case id, name, size, caption
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = c.lenient(String.self, .id)
        name = c.lenient(String.self, .name)
        size = c.lenient(Quantity.self, .size)
        caption = c.lenient(String.self, .caption)
    }
}

/// The coach's PREDICTED numbers for that fix, as its tools computed them in the same turn.
struct CoachPrediction: Decodable {
    var label: String?
    var predictionId: String?
    var basis: String?
    var gain: QuantityRange?
    var hitsUsed: Int?
    var retestRange: QuantityRange?
    var missBefore: Quantity?
    var missAfter: Quantity?
    var detectable: Quantity?

    enum CodingKeys: String, CodingKey {
        case label, basis, gain, detectable
        case predictionId = "prediction_id"
        case hitsUsed = "hits_used"
        case retestRange = "retest_range"
        case missBefore = "miss_before"
        case missAfter = "miss_after"
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        label = c.lenient(String.self, .label)
        predictionId = c.lenient(String.self, .predictionId)
        basis = c.lenient(String.self, .basis)
        gain = c.lenient(QuantityRange.self, .gain)
        hitsUsed = c.lenient(Int.self, .hitsUsed)
        retestRange = c.lenient(QuantityRange.self, .retestRange)
        missBefore = c.lenient(Quantity.self, .missBefore)
        missAfter = c.lenient(Quantity.self, .missAfter)
        detectable = c.lenient(Quantity.self, .detectable)
    }
}

/// The reply to POST /remote/coach: the cue, the fix and its PREDICTED numbers, or a refusal.
struct CoachReply: Decodable {
    var ok: Bool?
    var stageFailed: String?
    var detail: String?
    var session: String?
    var label: String?
    var basis: String?
    var hitIds: [String]?
    var cue: String?
    var fix: CoachFix?
    var prediction: CoachPrediction?
    var declined: Bool?
    var message: String?
    var text: String?
    var audioUrl: String?
    var audioNote: String?
    var ghostPath: String?
    var ghostNote: String?
    var runId: String?
    var rehearsal: Bool?
    var note: String?
    var seconds: Double?

    enum CodingKeys: String, CodingKey {
        case ok, detail, session, label, basis, cue, fix, prediction, declined, message, text, audioUrl
        case rehearsal, note, seconds
        case stageFailed = "stage_failed"
        case hitIds = "hit_ids"
        case audioNote = "audio_note"
        case ghostPath = "ghost_path"
        case ghostNote = "ghost_note"
        case runId = "run_id"
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        ok = c.lenient(Bool.self, .ok)
        stageFailed = c.lenient(String.self, .stageFailed)
        detail = c.lenient(String.self, .detail)
        session = c.lenient(String.self, .session)
        label = c.lenient(String.self, .label)
        basis = c.lenient(String.self, .basis)
        hitIds = c.lenient([String].self, .hitIds)
        cue = c.lenient(String.self, .cue)
        fix = c.lenient(CoachFix.self, .fix)
        prediction = c.lenient(CoachPrediction.self, .prediction)
        declined = c.lenient(Bool.self, .declined)
        message = c.lenient(String.self, .message)
        text = c.lenient(String.self, .text)
        audioUrl = c.lenient(String.self, .audioUrl)
        audioNote = c.lenient(String.self, .audioNote)
        ghostPath = c.lenient(String.self, .ghostPath)
        ghostNote = c.lenient(String.self, .ghostNote)
        runId = c.lenient(String.self, .runId)
        rehearsal = c.lenient(Bool.self, .rehearsal)
        note = c.lenient(String.self, .note)
        seconds = c.lenient(Double.self, .seconds)
    }

    /// The cue's audio, decoded from its "data:audio/mpeg;base64,..." URL, or nil when there is none.
    var audioData: Data? {
        guard let audioUrl, audioUrl.hasPrefix("data:"), let comma = audioUrl.firstIndex(of: ",") else { return nil }
        let head = audioUrl[audioUrl.startIndex..<comma]
        guard head.hasSuffix(";base64") else { return nil }
        let body = String(audioUrl[audioUrl.index(after: comma)...])
        guard let data = Data(base64Encoded: body), !data.isEmpty else { return nil }
        return data
    }
}
