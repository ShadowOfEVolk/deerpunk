//! Server-world inspection snapshots published from the sim thread to the
//! main-thread inspector poll.
//!
//! Single-writer (sim thread) / single-reader (main thread) hand-off through
//! one short-critical-section [`Mutex`]; published values are shared as
//! [`Arc`] so the reader never serializes while the writer rebuilds them.
//! Direction-reversed sibling of the old `ClientInspectShare` (whose client
//! side is now read synchronously).

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant};

use serde_json::Value;

/// How often the sim thread republishes the `mem` snapshot (wall clock, not
/// ticks): `memlist` is a human diagnostic, so per-second is plenty.
const MEM_PUBLISH_INTERVAL: Duration = Duration::from_secs(1);

/// How long a `facts.list` / `facts.get` poll keeps the game-facing
/// `fact_requested` answer true (wall clock). Generous enough to bridge the
/// inspector poll interval, short enough that a closed facts panel quickly
/// stops asking the game for fact-building work.
const FACTS_INTEREST_WINDOW: Duration = Duration::from_secs(2);

/// Common wall-clock reference for the millisecond stamps shared between the
/// main thread (interest note) and the sim thread (`fact_requested` check);
/// an `Instant` itself is not atomically storable.
static PROCESS_START: LazyLock<Instant> = LazyLock::new(Instant::now);

/// Milliseconds since process start, plus one so 0 stays the "never
/// polled" sentinel in the shared stamp; the clock for the facts interest
/// window.
pub(crate) fn now_ms() -> u64 {
    PROCESS_START.elapsed().as_millis() as u64 + 1
}

struct Snapshot {
    gen: u64,
    value: Arc<Value>,
}

/// Game-published `facts` entries: name → validated `{group: {key: scalar}}`
/// object, plus the latest published snapshot for the main-thread reader.
#[derive(Default)]
struct GameFacts {
    map: BTreeMap<String, Value>,
    snap: Option<Snapshot>,
}

/// Cross-thread slot carrying server-world inspector data for the main poll.
#[derive(Default)]
pub struct ServerInspectShare {
    /// Set when an RPC asked for the entity rows / players snapshot; the sim
    /// thread rebuilds once per tick after consuming the flag, so idle ticks
    /// cost one atomic load each.
    entities_request: AtomicBool,
    players_request: AtomicBool,
    /// Set when an RPC asked for the signal-bus snapshot (full, no `since`:
    /// counters move every flowing tick, so deltas never go quiet).
    signals_request: AtomicBool,
    /// `since` revision carried by the pending list request (0 = full).
    entities_since: AtomicU64,
    players_since: AtomicU64,
    /// Single in-flight detail request: (seq, entity id).
    pending_detail: Mutex<Option<(u64, u64)>>,
    next_seq: AtomicU64,
    /// Bumped on every publish; deferred replies wait for a generation newer
    /// than their request so they never serve a pre-request snapshot.
    gen: AtomicU64,
    entities: Mutex<Option<Snapshot>>,
    players: Mutex<Option<Snapshot>>,
    /// Final `signals.list` reply payload (full snapshot; no delta ring).
    signals: Mutex<Option<Snapshot>>,
    /// `memlist` feed: engine heap + server world + game-dll stats. Published
    /// unconditionally (no request flag) at most once per second of wall time.
    mem: Mutex<Option<Snapshot>>,
    /// Wall-clock throttle for [`Self::mem_publish_due`] (sim thread only).
    mem_last: Mutex<Option<Instant>>,
    /// `perf` feed: server tick/tps window reports published by the sim
    /// thread (unconditional — no request flag; one publish per window).
    perf: Mutex<Option<Snapshot>>,
    /// Final `{col}.list` reply payloads (already diffed for the request's
    /// `since` on the sim thread), keyed like the snapshots above.
    entities_list: Mutex<Option<Snapshot>>,
    players_list: Mutex<Option<Snapshot>>,
    /// Completed detail payloads keyed by request seq (bounded by single
    /// in-flight request).
    details: Mutex<HashMap<u64, Value>>,
    /// Millisecond stamp (see [`now_ms`]) of the last main-thread facts poll
    /// (`facts.list` or `facts.get`); 0 = never polled.
    facts_interest_ms: AtomicU64,
    /// Game-published facts (see [`GameFacts`]); the sim thread is the only
    /// writer, the main thread only reads snapshots.
    game_facts: Mutex<GameFacts>,
}

impl ServerInspectShare {
    pub fn new() -> Self {
        Self::default()
    }

    // ── main-thread poll side ──

    /// Ask for the entity rows snapshot; `since` is the request's revision
    /// (0 = full) and is diffed on the sim thread.
    pub fn request_entities(&self, since: u64) {
        self.entities_request.store(true, Ordering::Relaxed);
        self.entities_since.store(since, Ordering::Relaxed);
    }

    /// Same as [`Self::request_entities`] for the players collection.
    pub fn request_players(&self, since: u64) {
        self.players_request.store(true, Ordering::Relaxed);
        self.players_since.store(since, Ordering::Relaxed);
    }

    /// Ask for the signal-bus snapshot (full; no `since` — see
    /// [`Self::take_signals_request`]).
    pub fn request_signals(&self) {
        self.signals_request.store(true, Ordering::Relaxed);
    }

    /// Ask the sim thread for a single entity's component detail.
    pub fn request_detail(&self, entity: u64) -> u64 {
        let seq = self.next_seq.fetch_add(1, Ordering::Relaxed) + 1;
        *self.pending_detail.lock().expect("detail queue") = Some((seq, entity));
        seq
    }

    /// Consume the pending entities request; `Some(since)` when a request was
    /// pending (0 = full snapshot).
    pub(crate) fn take_entities_request(&self) -> Option<u64> {
        if self.entities_request.swap(false, Ordering::Relaxed) {
            Some(self.entities_since.swap(0, Ordering::Relaxed))
        } else {
            None
        }
    }

    /// Same as [`Self::take_entities_request`] for the players collection.
    pub(crate) fn take_players_request(&self) -> Option<u64> {
        if self.players_request.swap(false, Ordering::Relaxed) {
            Some(self.players_since.swap(0, Ordering::Relaxed))
        } else {
            None
        }
    }

    /// Consume the pending signals request (`true` when one was pending).
    /// No `since`: `signals.list` always serves a full snapshot.
    pub(crate) fn take_signals_request(&self) -> bool {
        self.signals_request.swap(false, Ordering::Relaxed)
    }

    pub(crate) fn take_pending_detail(&self) -> Option<(u64, u64)> {
        self.pending_detail.lock().expect("detail queue").take()
    }

    /// Current snapshot generation (for deferred-reply freshness checks).
    pub fn gen_now(&self) -> u64 {
        self.gen.load(Ordering::Relaxed)
    }

    pub fn entities_snapshot(&self) -> Option<(u64, Arc<Value>)> {
        self.entities
            .lock()
            .expect("entities snapshot")
            .as_ref()
            .map(|s| (s.gen, Arc::clone(&s.value)))
    }

    pub fn players_snapshot(&self) -> Option<(u64, Arc<Value>)> {
        self.players
            .lock()
            .expect("players snapshot")
            .as_ref()
            .map(|s| (s.gen, Arc::clone(&s.value)))
    }

    /// Final (already diffed) `serverentities.list` reply payload.
    pub fn entities_list_reply(&self) -> Option<(u64, Arc<Value>)> {
        self.entities_list
            .lock()
            .expect("entities list reply")
            .as_ref()
            .map(|s| (s.gen, Arc::clone(&s.value)))
    }

    /// Final (already diffed) `players.list` reply payload.
    pub fn players_list_reply(&self) -> Option<(u64, Arc<Value>)> {
        self.players_list
            .lock()
            .expect("players list reply")
            .as_ref()
            .map(|s| (s.gen, Arc::clone(&s.value)))
    }

    /// Final `signals.list` reply payload (full snapshot).
    pub fn signals_list_reply(&self) -> Option<(u64, Arc<Value>)> {
        self.signals
            .lock()
            .expect("signals list reply")
            .as_ref()
            .map(|s| (s.gen, Arc::clone(&s.value)))
    }

    /// Last `mem` snapshot published by the sim thread (`None` until the first
    /// one lands, which the reader must show as `n/a`).
    pub fn mem_snapshot(&self) -> Option<(u64, Arc<Value>)> {
        self.mem
            .lock()
            .expect("mem snapshot")
            .as_ref()
            .map(|s| (s.gen, Arc::clone(&s.value)))
    }

    /// Last `perf` window report published by the sim thread (`None` until
    /// the first window closes).
    pub fn perf_snapshot(&self) -> Option<(u64, Arc<Value>)> {
        self.perf
            .lock()
            .expect("perf snapshot")
            .as_ref()
            .map(|s| (s.gen, Arc::clone(&s.value)))
    }

    /// Completed detail payload for a request seq (consumed once).
    pub fn poll_detail(&self, seq: u64) -> Option<Value> {
        self.details.lock().expect("details").remove(&seq)
    }

    // ── game facts ──

    /// Record a facts poll (`facts.list` or `facts.get`) on the main thread;
    /// opens the `fact_requested` interest window for the game.
    pub fn note_facts_requested(&self) {
        self.facts_interest_ms.store(now_ms(), Ordering::Relaxed);
    }

    /// True when a facts poll happened within [`FACTS_INTEREST_WINDOW`] of
    /// `now_ms`; this is the `v1:server:fact_requested` answer. Lock-free.
    pub(crate) fn facts_requested(&self, now_ms: u64) -> bool {
        let last = self.facts_interest_ms.load(Ordering::Relaxed);
        last != 0 && now_ms.saturating_sub(last) <= FACTS_INTEREST_WINDOW.as_millis() as u64
    }

    /// Insert or replace one game fact (`name` → validated groups object)
    /// and republish the snapshot. Caller validated the shape (see
    /// `facts::validate_game_fact`); interest gating happens in the bind.
    pub(crate) fn publish_game_fact(&self, name: String, groups: Value) {
        let mut slot = self.game_facts.lock().expect("game facts");
        slot.map.insert(name, groups);
        self.republish_game_facts(&mut slot);
    }

    /// Remove one game fact (a publish with empty JSON); no-op when unknown.
    pub(crate) fn remove_game_fact(&self, name: &str) {
        let mut slot = self.game_facts.lock().expect("game facts");
        if slot.map.remove(name).is_some() {
            self.republish_game_facts(&mut slot);
        }
    }

    /// Drop every game fact — a map reset must not leak stale facts into the
    /// next world.
    pub(crate) fn clear_game_facts(&self) {
        let mut slot = self.game_facts.lock().expect("game facts");
        slot.map.clear();
        slot.snap = None;
    }

    /// Number of currently published game facts (capacity gate for the
    /// `publish_fact` bind).
    pub(crate) fn game_facts_len(&self) -> usize {
        self.game_facts.lock().expect("game facts").map.len()
    }

    /// Latest `{name: groups}` snapshot, `None` until the first publish (or
    /// after a clear).
    pub fn game_facts_snapshot(&self) -> Option<(u64, Arc<Value>)> {
        self.game_facts
            .lock()
            .expect("game facts")
            .snap
            .as_ref()
            .map(|s| (s.gen, Arc::clone(&s.value)))
    }

    /// Rebuild the shared snapshot from the fact map (`BTreeMap`, so the
    /// entity index order stays sorted and stable while the set is
    /// unchanged) and bump the generation.
    fn republish_game_facts(&self, slot: &mut GameFacts) {
        let gen = self.gen.fetch_add(1, Ordering::Relaxed) + 1;
        let value = Value::Object(
            slot.map
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
        );
        slot.snap = Some(Snapshot {
            gen,
            value: Arc::new(value),
        });
    }

    // ── sim-thread publisher side ──

    pub(crate) fn publish_entities(&self, value: Value) {
        let gen = self.gen.fetch_add(1, Ordering::Relaxed) + 1;
        *self.entities.lock().expect("entities snapshot") = Some(Snapshot {
            gen,
            value: Arc::new(value),
        });
    }

    pub(crate) fn publish_players(&self, value: Value) {
        let gen = self.gen.fetch_add(1, Ordering::Relaxed) + 1;
        *self.players.lock().expect("players snapshot") = Some(Snapshot {
            gen,
            value: Arc::new(value),
        });
    }

    /// Publish a final `serverentities.list` reply (already diffed for the
    /// request's `since`); bumps the shared generation.
    pub(crate) fn publish_entities_list(&self, value: Value) {
        let gen = self.gen.fetch_add(1, Ordering::Relaxed) + 1;
        *self.entities_list.lock().expect("entities list reply") = Some(Snapshot {
            gen,
            value: Arc::new(value),
        });
    }

    /// Publish a final `players.list` reply (already diffed for the
    /// request's `since`); bumps the shared generation.
    pub(crate) fn publish_players_list(&self, value: Value) {
        let gen = self.gen.fetch_add(1, Ordering::Relaxed) + 1;
        *self.players_list.lock().expect("players list reply") = Some(Snapshot {
            gen,
            value: Arc::new(value),
        });
    }

    /// Publish the `signals.list` reply (full snapshot); bumps the shared
    /// generation.
    pub(crate) fn publish_signals_list(&self, value: Value) {
        let gen = self.gen.fetch_add(1, Ordering::Relaxed) + 1;
        *self.signals.lock().expect("signals list reply") = Some(Snapshot {
            gen,
            value: Arc::new(value),
        });
    }

    pub(crate) fn publish_detail(&self, seq: u64, value: Value) {
        self.details.lock().expect("details").insert(seq, value);
    }

    /// True when the `mem` snapshot is due, and records `now` as the last
    /// publish time. At most once per [`MEM_PUBLISH_INTERVAL`] of wall time.
    pub(crate) fn mem_publish_due(&self, now: Instant) -> bool {
        let mut last = self.mem_last.lock().expect("mem throttle");
        let due = match *last {
            None => true,
            Some(prev) => now.duration_since(prev) >= MEM_PUBLISH_INTERVAL,
        };
        if due {
            *last = Some(now);
        }
        due
    }

    /// Publish the `memlist` feed (engine heap + server world + game dll).
    pub(crate) fn publish_mem(&self, value: Value) {
        let gen = self.gen.fetch_add(1, Ordering::Relaxed) + 1;
        *self.mem.lock().expect("mem snapshot") = Some(Snapshot {
            gen,
            value: Arc::new(value),
        });
    }

    /// Publish one server performance window for the `facts` `server` entity.
    pub(crate) fn publish_perf(&self, value: Value) {
        let gen = self.gen.fetch_add(1, Ordering::Relaxed) + 1;
        *self.perf.lock().expect("perf snapshot") = Some(Snapshot {
            gen,
            value: Arc::new(value),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn requests_are_consumed_once() {
        let share = ServerInspectShare::new();
        assert_eq!(
            share.take_entities_request(),
            None,
            "idle: no request pending"
        );
        share.request_entities(3);
        assert_eq!(
            share.take_entities_request(),
            Some(3),
            "first take after request"
        );
        assert_eq!(share.take_entities_request(), None, "consumed");
    }

    #[test]
    fn deferred_reply_waits_for_newer_generation() {
        let share = ServerInspectShare::new();
        let wait_gen = share.gen_now();
        share.publish_entities(json!({ "count": 0 }));
        let (gen, value) = share.entities_snapshot().expect("published");
        assert!(gen > wait_gen, "publish must land after the queued request");
        assert_eq!(value.get("count").and_then(|v| v.as_i64()), Some(0));
    }

    #[test]
    fn signals_list_roundtrip_consumed_once() {
        let share = ServerInspectShare::new();
        assert!(!share.take_signals_request(), "idle: no request pending");
        share.request_signals();
        assert!(share.take_signals_request(), "first take after request");
        assert!(!share.take_signals_request(), "consumed");
        assert!(share.signals_list_reply().is_none(), "not published yet");
        let wait_gen = share.gen_now();
        share.publish_signals_list(json!({ "count": 0 }));
        let (gen, value) = share.signals_list_reply().expect("published");
        assert!(gen > wait_gen, "publish must land after the queued request");
        assert_eq!(value.get("count").and_then(|v| v.as_i64()), Some(0));
    }

    #[test]
    fn mem_publish_is_throttled_to_one_per_second() {
        let share = ServerInspectShare::new();
        let t0 = Instant::now();
        assert!(share.mem_publish_due(t0), "first publish is always due");
        assert!(
            !share.mem_publish_due(t0 + Duration::from_millis(999)),
            "inside the window"
        );
        assert!(
            share.mem_publish_due(t0 + Duration::from_millis(1000)),
            "window elapsed"
        );
        assert!(share.mem_snapshot().is_none(), "nothing published yet");
        share.publish_mem(json!({ "ecs": null }));
        assert!(share.mem_snapshot().is_some(), "published");
    }

    #[test]
    fn perf_roundtrip_publishes_a_window() {
        let share = ServerInspectShare::new();
        assert!(share.perf_snapshot().is_none(), "nothing published yet");
        let wait_gen = share.gen_now();
        share.publish_perf(json!({ "tps": 20.0 }));
        let (gen, value) = share.perf_snapshot().expect("published");
        assert!(gen > wait_gen, "publish must bump the generation");
        assert_eq!(value.get("tps").and_then(|v| v.as_f64()), Some(20.0));
    }

    #[test]
    fn facts_interest_window_tracks_polls() {
        let share = ServerInspectShare::new();
        assert!(!share.facts_requested(1_000), "never polled");
        share.note_facts_requested();
        let now = now_ms();
        assert!(share.facts_requested(now), "inside the window");
        assert!(
            !share.facts_requested(now + FACTS_INTEREST_WINDOW.as_millis() as u64 + 1),
            "window elapsed"
        );
    }

    #[test]
    fn game_facts_lifecycle_publish_remove_clear() {
        let share = ServerInspectShare::new();
        assert!(share.game_facts_snapshot().is_none(), "nothing published");
        share.publish_game_fact("bob".into(), json!({ "health": { "hp": 80, "max": 100 } }));
        share.publish_game_fact("world".into(), json!({ "time": { "secs": 12.5 } }));
        let (_, value) = share.game_facts_snapshot().expect("published");
        let names: Vec<&str> = value
            .as_object()
            .expect("object of facts")
            .keys()
            .map(|k| k.as_str())
            .collect();
        assert_eq!(names, ["bob", "world"], "sorted by name");

        share.publish_game_fact("bob".into(), json!({ "health": { "hp": 55 } }));
        let (_, value) = share.game_facts_snapshot().expect("republished");
        assert_eq!(value["bob"]["health"]["hp"], json!(55), "replace wins");

        share.remove_game_fact("world");
        let (_, value) = share.game_facts_snapshot().expect("after remove");
        assert!(value.get("world").is_none(), "removed");
        share.remove_game_fact("world");
        assert!(
            share.game_facts_snapshot().is_some(),
            "unknown remove is a no-op"
        );

        share.clear_game_facts();
        assert!(share.game_facts_snapshot().is_none(), "cleared");
    }

    #[test]
    fn detail_roundtrip_consumed_once() {
        let share = ServerInspectShare::new();
        let seq = share.request_detail(42);
        assert_eq!(share.take_pending_detail(), Some((seq, 42)));
        assert_eq!(share.take_pending_detail(), None, "single in-flight");
        assert!(share.poll_detail(seq).is_none(), "not answered yet");
        share.publish_detail(seq, json!({ "index": 42 }));
        assert!(share.poll_detail(seq).is_some(), "answered");
        assert!(share.poll_detail(seq).is_none(), "consumed once");
    }
}
