import Foundation
import HealthKit
import WatchKit

/// Keeps the app running, and Core Motion at full rate, with the wrist down.
///
/// First choice: a squash workout (HKWorkoutSession). It runs as long as needed, and the phone
/// can reach the app while it runs. It saves nothing to Health: there is no workout builder
/// and no samples. If HealthKit is unavailable (no HealthKit entitlement in this build, or
/// permission refused), a physical-therapy extended runtime session instead: no HealthKit,
/// but at most an hour, and it only starts while the app is on screen.
protocol BackgroundKeeper: AnyObject {
    var name: String { get }
    /// Called on the main thread when the system ends it.
    var onEnded: ((String) -> Void)? { get set }
    /// `done` is called on the main thread: nil once running, else why not.
    func start(_ done: @escaping (Error?) -> Void)
    func stop()
}

struct KeeperError: LocalizedError {
    let errorDescription: String?
    init(_ text: String) { errorDescription = text }
}

final class WorkoutKeeper: NSObject, BackgroundKeeper, HKWorkoutSessionDelegate {
    let name = "squash workout"
    var onEnded: ((String) -> Void)?
    private let store = HKHealthStore()
    private var session: HKWorkoutSession?

    func start(_ done: @escaping (Error?) -> Void) {
        guard HKHealthStore.isHealthDataAvailable() else {
            done(KeeperError("Health is not available on this watch."))
            return
        }
        store.requestAuthorization(toShare: [HKObjectType.workoutType()], read: nil) { [weak self] _, error in
            DispatchQueue.main.async {
                guard let self else { return }
                if let error {
                    done(error)
                    return
                }
                let config = HKWorkoutConfiguration()
                config.activityType = .squash
                config.locationType = .indoor
                do {
                    let s = try HKWorkoutSession(healthStore: self.store, configuration: config)
                    s.delegate = self
                    self.session = s
                    s.startActivity(with: Date())
                    done(nil)
                } catch {
                    done(error)
                }
            }
        }
    }

    func stop() {
        let s = session
        session = nil
        s?.end()
    }

    func workoutSession(_ workoutSession: HKWorkoutSession, didChangeTo toState: HKWorkoutSessionState,
                        from fromState: HKWorkoutSessionState, date: Date) {
        guard toState == .ended || toState == .stopped else { return }
        DispatchQueue.main.async {
            guard self.session === workoutSession else { return }  // not one we stopped ourselves
            self.session = nil
            self.onEnded?("the workout ended")
        }
    }

    func workoutSession(_ workoutSession: HKWorkoutSession, didFailWithError error: Error) {
        DispatchQueue.main.async {
            guard self.session === workoutSession else { return }
            self.session = nil
            self.onEnded?("the workout failed: \(error.localizedDescription)")
        }
    }
}

final class ExtendedRuntimeKeeper: NSObject, BackgroundKeeper, WKExtendedRuntimeSessionDelegate {
    let name = "one-hour session"
    var onEnded: ((String) -> Void)?
    private var session: WKExtendedRuntimeSession?
    private var pending: ((Error?) -> Void)?

    func start(_ done: @escaping (Error?) -> Void) {
        let s = WKExtendedRuntimeSession()
        s.delegate = self
        session = s
        pending = done
        s.start()
    }

    func stop() {
        let s = session
        session = nil
        s?.invalidate()
    }

    func extendedRuntimeSessionDidStart(_ extendedRuntimeSession: WKExtendedRuntimeSession) {
        DispatchQueue.main.async {
            self.pending?(nil)
            self.pending = nil
        }
    }

    func extendedRuntimeSessionWillExpire(_ extendedRuntimeSession: WKExtendedRuntimeSession) {
        DispatchQueue.main.async { self.onEnded?("the one-hour session is about to run out") }
    }

    func extendedRuntimeSession(_ extendedRuntimeSession: WKExtendedRuntimeSession,
                                didInvalidateWith reason: WKExtendedRuntimeSessionInvalidationReason, error: Error?) {
        DispatchQueue.main.async {
            if let p = self.pending {
                self.pending = nil
                self.session = nil
                p(error ?? KeeperError("it did not start (reason \(reason.rawValue))"))
                return
            }
            guard self.session === extendedRuntimeSession else { return }
            self.session = nil
            self.onEnded?("the one-hour session ended (reason \(reason.rawValue))")
        }
    }
}
