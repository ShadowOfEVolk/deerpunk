//! `sv_showsystems` — per-tick ECS-system timings for the client infobox.
//!
//! A private collector, deliberately separate from
//! [`crate::system_profiler`]: that one holds a global lock shared with the
//! main thread's puffin/tracy zones, and wrapping the long server phases in
//! it stalls every main-thread zone (see the doc comment on
//! [`crate::server_ctx::ServerThreadCtx::tick_sim_step`]). This module has its
//! own lock with no main-thread readers unless the infobox section is on.
//!
//! What is a system row: a ROOT-level named zone of one server tick — the
//! server [`Schedule`] entries ([`Schedule::run`] scopes each system) and
//! top-level gamelib zones (`v1:profile:zone_begin/zone_end`, e.g. the
//! darkdemo `dd.*` frame sections). Zones nested inside a system (gamelib
//! sub-scopes) fold into that system's self time and get no row of their
//! own; self = inclusive − direct children, so nothing double counts.
//! Host-level phases (net IO, inspector pump, the gamelib frame wrapper,
//! physics step, replication, signal drain) are deliberately NOT rows —
//! they surface only through the synthetic `outside` row: tick wall −
//! Σ system self.
//!
//! Storage: fixed [`RING`] of per-tick rows with reused buffers, names
//! interned once per distinct string (allocation only on first sight).
//! Steady state is allocation-free. Recording is gated by the
//! `sv_showsystems` cvar, read once per tick by the server loop
//! ([`tick_begin`]); while off the per-tick cost is one relaxed atomic
//! store.

use deerpunk_engine_common::string_pool::StringPool;
use std::cell::Cell;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Weak};
use std::time::Instant;

// Cvar `sv_showsystems`: render the server ECS-systems section in the
// client infobox (0/1). Not archived — debug overlay; the server thread
// reads it once per tick to gate recording.
deerpunk_engine_common::cvar_def!(
    "sv_showsystems",
    "0",
    "Infobox section: server ECS systems by avg self time over the last 120 ticks, plus the `outside` remainder (0/1)."
);

/// Tick rows kept for per-tick averages.
const RING: usize = 120;
/// System rows shown in the infobox (sorted by self desc, before `outside`).
const TOP_ROWS: usize = 10;

/// One completed tick: wall time, Σ self of system rows, and the flat
/// per-name self sums.
struct TickRow {
    wall_us: u64,
    sys_self_us: u64,
    rows: Vec<(u32, u64)>,
}

/// Open zone: name id, start instant, inclusive µs of direct children
/// closed so far (self = own elapsed − children).
struct OpenZone {
    id: u32,
    start: Instant,
    children_us: u64,
}

#[derive(Default)]
struct Aggregator {
    // The profiler is process-wide, but must not keep the host's pool alive.
    pool: Weak<StringPool>,
    // Dense profiler rows, not host IDs: unrelated names must not size `acc`.
    ids: HashMap<Arc<str>, u32>,
    names: Vec<Arc<str>>,
    /// Current tick self sums (linear scan; a tick has ~10-20 names).
    cur: Vec<(u32, u64)>,
    cur_sys_self: u64,
    tick_start: Option<Instant>,
    zone_stack: Vec<OpenZone>,
    ring: VecDeque<TickRow>,
    /// Snapshot scratch sized to `names` (capacity reused across calls).
    acc: Vec<AggRow>,
}

#[derive(Clone, Copy, Default)]
struct AggRow {
    sum_us: u64,
    last_us: u64,
    max_us: u64,
}

thread_local! {
    /// Only the server thread records; guards against a stray schedule run
    /// on another thread polluting an in-flight tick.
    static SERVER_THREAD: Cell<bool> = const { Cell::new(false) };
}

/// Relaxed mirror of "recording is on" — checked per zone call before any
/// lock, so the cvar-off steady state costs nothing.
static ENABLED: AtomicBool = AtomicBool::new(false);

static AGGREGATOR: std::sync::LazyLock<std::sync::Mutex<Aggregator>> =
    std::sync::LazyLock::new(|| std::sync::Mutex::new(Aggregator::new()));

impl Aggregator {
    fn new() -> Self {
        Self {
            pool: Weak::new(),
            ids: HashMap::new(),
            names: Vec::new(),
            cur: Vec::new(),
            cur_sys_self: 0,
            tick_start: None,
            zone_stack: Vec::new(),
            ring: VecDeque::new(),
            acc: Vec::new(),
        }
    }

    fn begin_tick(&mut self) {
        self.cur.clear();
        self.cur_sys_self = 0;
        self.tick_start = Some(Instant::now());
    }

    fn reset_current(&mut self) {
        self.cur.clear();
        self.cur_sys_self = 0;
        self.zone_stack.clear();
        self.tick_start = None;
    }

    /// Fold the current tick into the ring, recycling the oldest row's
    /// Vec allocation as the next tick's `cur` buffer once full.
    fn complete_tick(&mut self, ran: bool) {
        let Some(start) = self.tick_start.take() else {
            return;
        };
        self.zone_stack.clear();
        if !ran {
            self.cur.clear();
            self.cur_sys_self = 0;
            return;
        }
        let wall_us = u64::try_from(start.elapsed().as_micros()).unwrap_or(u64::MAX);
        let mut completed = TickRow {
            wall_us,
            sys_self_us: self.cur_sys_self,
            rows: Vec::new(),
        };
        // Move the current rows out without giving up `cur`'s buffer.
        std::mem::swap(&mut completed.rows, &mut self.cur);
        self.cur_sys_self = 0;
        if self.ring.len() == RING {
            let Some(mut oldest) = self.ring.pop_front() else {
                unreachable!("ring length checked");
            };
            std::mem::swap(&mut oldest.rows, &mut self.cur);
            std::mem::swap(&mut oldest.rows, &mut completed.rows);
            self.ring.push_back(oldest);
        } else {
            self.ring.push_back(completed);
        }
    }

    fn intern(&mut self, name: &str) -> u32 {
        if let Some(&id) = self.ids.get(name) {
            return id;
        }
        let id = self.names.len() as u32;
        // Only the first occurrence enters the host dictionary. Profiling must
        // still account for a zone whose debug label exceeds the name limit.
        let name = self
            .pool
            .upgrade()
            .and_then(|pool| pool.resolve(pool.intern(name)?))
            .unwrap_or_else(|| Arc::from(name));
        self.ids.insert(Arc::clone(&name), id);
        self.names.push(name);
        id
    }

    fn add_to_cur(&mut self, id: u32, self_us: u64) {
        match self.cur.iter_mut().find(|(row_id, _)| *row_id == id) {
            Some((_, us)) => *us = us.saturating_add(self_us),
            None => self.cur.push((id, self_us)),
        }
    }

    fn begin(&mut self, name: &str) {
        let id = self.intern(name);
        self.zone_stack.push(OpenZone {
            id,
            start: Instant::now(),
            children_us: 0,
        });
    }

    /// Close the innermost zone given its elapsed time. Root-level zones
    /// become system rows; nested zones fold into their parent (their
    /// elapsed is charged to the parent's children) and get no row.
    fn close_zone(&mut self, elapsed_us: u64) {
        let Some(zone) = self.zone_stack.pop() else {
            return;
        };
        if let Some(parent) = self.zone_stack.last_mut() {
            parent.children_us = parent.children_us.saturating_add(elapsed_us);
            return;
        }
        let self_us = elapsed_us.saturating_sub(zone.children_us);
        self.add_to_cur(zone.id, self_us);
        self.cur_sys_self = self.cur_sys_self.saturating_add(self_us);
    }

    /// Close the innermost open zone, timing it here.
    fn zone_end_now(&mut self) {
        if let Some(zone) = self.zone_stack.last() {
            let elapsed_us = u64::try_from(zone.start.elapsed().as_micros()).unwrap_or(u64::MAX);
            self.close_zone(elapsed_us);
        }
    }

    /// Aggregate the ring into `out` (cleared, sorted by avg self desc).
    fn snapshot_into(&mut self, out: &mut Vec<PanelRow>) -> Snapshot {
        out.clear();
        if self.ring.is_empty() {
            return Snapshot::default();
        }
        let ticks = self.ring.len();
        let mut wall_sum_us: u64 = 0;
        let mut sys_self_sum_us: u64 = 0;
        for row in &self.ring {
            wall_sum_us = wall_sum_us.saturating_add(row.wall_us);
            sys_self_sum_us = sys_self_sum_us.saturating_add(row.sys_self_us);
        }
        let wall_avg_us = wall_sum_us / ticks as u64;

        self.acc.clear();
        self.acc.resize(self.names.len(), AggRow::default());
        for (i, row) in self.ring.iter().enumerate() {
            let is_newest = i + 1 == ticks;
            for (id, us) in &row.rows {
                let slot = &mut self.acc[*id as usize];
                slot.sum_us = slot.sum_us.saturating_add(*us);
                slot.max_us = slot.max_us.max(*us);
                if is_newest {
                    slot.last_us = *us;
                }
            }
        }

        for (id, slot) in self.acc.iter().enumerate() {
            if slot.sum_us == 0 {
                continue;
            }
            out.push(PanelRow {
                name: self.names[id].to_string(),
                self_ms: (slot.sum_us as f64) / ticks as f64 / 1000.0,
                last_ms: (slot.last_us as f64) / 1000.0,
                max_ms: (slot.max_us as f64) / 1000.0,
                pct: (slot.sum_us as f64) / (wall_sum_us as f64) * 100.0,
            });
        }
        out.sort_by(|a, b| b.self_ms.total_cmp(&a.self_ms));

        // `outside` per tick = wall − Σ system self; a stale-free ring keeps
        // it ≥ 0 (per tick the systems tile a subset of the wall).
        let outside_avg_us = wall_sum_us.saturating_sub(sys_self_sum_us) / ticks as u64;
        let mut outside_last_us = 0;
        let mut outside_max_us = 0;
        for row in &self.ring {
            let outside = row.wall_us.saturating_sub(row.sys_self_us);
            outside_max_us = outside_max_us.max(outside);
            outside_last_us = outside;
        }

        Snapshot {
            ticks,
            wall_ms: (wall_avg_us as f64) / 1000.0,
            ecs_ms: (sys_self_sum_us as f64) / ticks as f64 / 1000.0,
            outside_ms: (outside_avg_us as f64) / 1000.0,
            outside_last_ms: (outside_last_us as f64) / 1000.0,
            outside_max_ms: (outside_max_us as f64) / 1000.0,
        }
    }
}

fn locked() -> std::sync::MutexGuard<'static, Aggregator> {
    AGGREGATOR.lock().unwrap_or_else(|p| p.into_inner())
}

/// Called once at server-thread start: enables recording on this thread.
pub fn mark_server_thread(pool: &Arc<StringPool>) {
    *locked() = Aggregator {
        pool: Arc::downgrade(pool),
        ..Aggregator::new()
    };
    SERVER_THREAD.with(|t| t.set(true));
}

/// Start one server tick (server thread only). `enabled` mirrors the
/// `sv_showsystems` cvar; while false, [`scope`] / [`zone_begin`] /
/// [`zone_end`] / [`tick_complete`] do nothing and cost no lock.
pub fn tick_begin(enabled: bool) {
    let was = ENABLED.swap(enabled, Ordering::Relaxed);
    if !enabled {
        if was {
            // One-time cleanup on the on→off transition.
            let mut g = locked();
            g.reset_current();
        }
        return;
    }
    let mut g = locked();
    g.begin_tick();
}

/// Finish the tick started by [`tick_begin`]. `ran` = the simulation
/// actually stepped (`tick_sim_step` returned true); skipped ticks are dropped
/// from the window instead of diluting the averages. Leftover open zones
/// (a gamelib begin without its end) are abandoned here, so the ring never
/// carries zones across a tick boundary.
pub fn tick_complete(ran: bool) {
    if !ENABLED.load(Ordering::Relaxed) {
        return;
    }
    let mut g = locked();
    g.complete_tick(ran);
}

fn recording() -> bool {
    SERVER_THREAD.with(Cell::get) && ENABLED.load(Ordering::Relaxed)
}

/// RAII zone for one server [`Schedule`] system (`Schedule::run` calls this
/// per entry — these are the panel's system rows). No-op off the server
/// thread, outside an active tick, or while `sv_showsystems` is off.
pub fn scope(name: &str) -> Scope {
    let active = recording()
        && (|| {
            let mut g = locked();
            if g.tick_start.is_some() {
                g.begin(name);
                true
            } else {
                false
            }
        })();
    Scope { active }
}

pub struct Scope {
    active: bool,
}

impl Drop for Scope {
    fn drop(&mut self) {
        if self.active {
            locked().zone_end_now();
        }
    }
}

/// Gamelib zone begin (`v1:profile:zone_begin`, server side). A ROOT-level
/// zone (not nested inside another) becomes a system row; a zone inside a
/// system folds into its self time. No-op off the server thread or while
/// `sv_showsystems` is off.
pub fn zone_begin(name: &str) {
    if !recording() {
        return;
    }
    let mut g = locked();
    if g.tick_start.is_some() {
        g.begin(name);
    }
}

/// Gamelib zone end (`v1:profile:zone_end`, server side). No-op off the
/// server thread or while `sv_showsystems` is off.
pub fn zone_end() {
    if !recording() {
        return;
    }
    locked().zone_end_now();
}

/// One infobox table row: average over the ring window, per tick (a name
/// absent in a tick counts as zero — averages are per-tick, not
/// per-occurrence).
pub struct PanelRow {
    pub name: String,
    pub self_ms: f64,
    pub last_ms: f64,
    pub max_ms: f64,
    /// Average self time as percent of the average tick wall time.
    pub pct: f64,
}

/// Ring aggregate: system rows plus the synthetic `outside` remainder.
pub struct Snapshot {
    pub ticks: usize,
    pub wall_ms: f64,
    /// Σ system self time per tick.
    pub ecs_ms: f64,
    /// `wall − ecs` per tick (physics step, replication, net IO, the
    /// gamelib frame wrapper, signal drain, unscoped glue).
    pub outside_ms: f64,
    pub outside_last_ms: f64,
    pub outside_max_ms: f64,
}

impl Default for Snapshot {
    fn default() -> Self {
        Self {
            ticks: 0,
            wall_ms: 0.0,
            ecs_ms: 0.0,
            outside_ms: 0.0,
            outside_last_ms: 0.0,
            outside_max_ms: 0.0,
        }
    }
}

/// Aggregate the ring into `out` (cleared, sorted by avg self desc).
pub fn snapshot(out: &mut Vec<PanelRow>) -> Snapshot {
    locked().snapshot_into(out)
}

/// Shape a snapshot into infobox section lines: header, column header, top
/// rows (already sorted), the `OUTSIDE` row last, then a totals line.
fn infobox_lines_from(
    snap: &Snapshot,
    rows: &[PanelRow],
    rate: f64,
    tps: Option<f64>,
) -> Vec<String> {
    let mut lines = Vec::with_capacity(rows.len() + 4);
    let mut header = format!("sv systems ({}t", snap.ticks);
    use std::fmt::Write;
    if let Some(tps) = tps {
        write!(header, " {tps:.0} TPS").unwrap();
    }
    if rate == 0.0 {
        header.push_str(" unlimited)");
    } else {
        write!(header, " budget {:.3}ms)", 1000.0 / rate).unwrap();
    }
    lines.push(header);
    lines.push(format!(
        "{:<16.16} {:>7} {:>6} {:>7} {:>6}",
        "system", "self", "last", "max", "%tick"
    ));
    for row in rows {
        lines.push(format!(
            "{:<16.16} {:>7.3} {:>6.3} {:>7.3} {:>5.1}%",
            row.name, row.self_ms, row.last_ms, row.max_ms, row.pct
        ));
    }
    let outside_pct = if snap.wall_ms > 0.0 {
        snap.outside_ms / snap.wall_ms * 100.0
    } else {
        0.0
    };
    lines.push(format!(
        "{:<16.16} {:>7.3} {:>6.3} {:>7.3} {:>5.1}%",
        "OUTSIDE", snap.outside_ms, snap.outside_last_ms, snap.outside_max_ms, outside_pct
    ));
    lines.push(format!(
        "ecs {:.2}ms · outside {:.2}ms · wall {:.3}ms",
        snap.ecs_ms, snap.outside_ms, snap.wall_ms
    ));
    lines
}

/// Infobox section lines for the host overlay (`sv_showsystems` on).
/// `None` until the first tick completed.
pub fn infobox_lines(rate: f64, tps: Option<f64>) -> Option<Vec<String>> {
    let mut rows: Vec<PanelRow> = Vec::new();
    let snap = snapshot(&mut rows);
    if snap.ticks == 0 {
        return None;
    }
    rows.truncate(TOP_ROWS);
    Some(infobox_lines_from(&snap, &rows, rate, tps))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Push a synthetic open zone (tests bypass `Instant`).
    fn open(a: &mut Aggregator, name: &str) {
        let id = a.intern(name);
        a.zone_stack.push(OpenZone {
            id,
            start: Instant::now(),
            children_us: 0,
        });
    }

    fn self_of(a: &Aggregator, name: &str) -> Option<u64> {
        let id = *a.ids.get(name)?;
        a.cur.iter().find(|(id2, _)| *id2 == id).map(|(_, us)| *us)
    }

    /// Complete a tick and give it a synthetic wall covering Σself the way
    /// a real tick does (real elapsed is ~0µs in-test).
    fn complete_with_wall(a: &mut Aggregator, ran: bool, extra_us: u64) {
        a.complete_tick(ran);
        if ran {
            let newest = a.ring.back_mut().unwrap();
            let sys: u64 = newest.rows.iter().map(|(_, us)| us).sum();
            newest.wall_us = sys + extra_us;
            newest.sys_self_us = sys;
        }
    }

    #[test]
    fn root_zones_are_rows_nested_zones_fold() {
        let mut a = Aggregator::new();
        a.begin_tick();
        // Root system "sys.a"(100) with nested child "sub"(40):
        open(&mut a, "sys.a");
        open(&mut a, "sub");
        a.close_zone(40);
        a.close_zone(100);
        // Second root "dd.x"(25).
        open(&mut a, "dd.x");
        a.close_zone(25);

        assert_eq!(self_of(&a, "sys.a"), Some(60)); // 100 − sub(40)
        assert_eq!(self_of(&a, "dd.x"), Some(25));
        // Nested zone gets NO row of its own.
        assert!(self_of(&a, "sub").is_none());
        assert_eq!(a.cur.len(), 2);
        assert_eq!(a.cur_sys_self, 85);
    }

    #[test]
    fn sibling_occurrences_accumulate() {
        let mut a = Aggregator::new();
        a.begin_tick();
        for _ in 0..3 {
            open(&mut a, "sys");
            a.close_zone(10);
        }
        assert_eq!(self_of(&a, "sys"), Some(30));
        assert_eq!(a.cur_sys_self, 30);
    }

    #[test]
    fn ring_is_fixed_and_drops_oldest() {
        let mut a = Aggregator::new();
        for t in 0..(RING + 7) {
            a.begin_tick();
            open(&mut a, "sys");
            a.close_zone(100 + t as u64);
            complete_with_wall(&mut a, true, 100);
        }
        assert_eq!(a.ring.len(), RING);

        let mut out = Vec::new();
        let snap = a.snapshot_into(&mut out);
        assert_eq!(snap.ticks, RING);
        // Oldest seven ticks dropped: values 107..=226 averaged over RING.
        let expect = ((107usize..=100 + RING + 6).map(|v| v as u64).sum::<u64>()) as f64
            / RING as f64
            / 1000.0;
        assert!((out[0].self_ms - expect).abs() < 1e-9);
        assert_eq!(out[0].name, "sys");
        assert!((out[0].max_ms - (100 + RING + 6) as f64 / 1000.0).abs() < 1e-9);
        // outside = wall − Σself = the synthetic extra.
        assert!((snap.outside_ms - 0.1).abs() < 1e-9);
    }

    #[test]
    fn skipped_ticks_do_not_dilute_the_window() {
        let mut a = Aggregator::new();
        a.begin_tick();
        open(&mut a, "sys");
        a.close_zone(100);
        complete_with_wall(&mut a, true, 50);
        for _ in 0..5 {
            a.begin_tick();
            a.complete_tick(false);
        }
        assert_eq!(a.ring.len(), 1);
        let mut out = Vec::new();
        let snap = a.snapshot_into(&mut out);
        assert!((out[0].self_ms - 0.1).abs() < 1e-9);
        assert!((snap.outside_ms - 0.05).abs() < 1e-9);
    }

    #[test]
    fn interner_is_stable() {
        let mut a = Aggregator::new();
        let id1 = a.intern("dd.pawn_tick");
        let id2 = a.intern("dd.pawn_tick");
        assert_eq!(id1, id2);
        assert_ne!(id1, a.intern("dd.holdable"));
    }

    #[test]
    fn close_without_open_is_noop() {
        let mut a = Aggregator::new();
        a.close_zone(100);
        assert!(a.cur.is_empty());
        assert_eq!(a.cur_sys_self, 0);
    }

    #[test]
    fn abandoned_zones_do_not_leak_across_ticks() {
        let mut a = Aggregator::new();
        a.begin_tick();
        open(&mut a, "never_closed");
        a.complete_tick(true);
        assert!(a.zone_stack.is_empty());
        // Next tick records normally.
        a.begin_tick();
        open(&mut a, "sys");
        a.close_zone(5);
        a.complete_tick(true);
        assert_eq!(a.ring.back().unwrap().rows.len(), 1);
    }

    /// Per tick: Σ system self ≤ wall, `outside` ≥ 0 — across the full-ring
    /// recycling boundary with many names and spike ticks. A duplicated or
    /// stale row would break it.
    #[test]
    fn sys_self_never_exceeds_wall_across_ring_recycling() {
        let mut a = Aggregator::new();
        let names = ["sys.a", "sys.b", "dd.pawn_tick", "dd.prop_sfx"];
        let mut spike_tick = 40;
        for t in 0..(RING + 20) {
            a.begin_tick();
            let spike = t == spike_tick;
            spike_tick += RING / 2;
            for (i, name) in names.iter().enumerate() {
                open(&mut a, name);
                a.close_zone(if spike {
                    100_000 + i as u64
                } else {
                    100 + i as u64
                });
            }
            complete_with_wall(&mut a, true, 100);
        }
        assert_eq!(a.ring.len(), RING);
        for row in &a.ring {
            let sys: u64 = row.rows.iter().map(|(_, us)| us).sum();
            assert_eq!(sys, row.sys_self_us);
            assert!(row.sys_self_us <= row.wall_us);
        }
        // Newest row carries fresh (small) values, not spike values.
        let newest = a.ring.back().unwrap();
        let sys: u64 = newest.rows.iter().map(|(_, us)| us).sum();
        assert!(sys < 10_000, "newest row looks stale: {sys}us");
    }

    #[test]
    fn disabled_recording_costs_and_records_nothing() {
        // Off: zone calls are ignored entirely.
        tick_begin(false);
        zone_begin("dd.pawn_tick");
        zone_end();
        tick_complete(true);
        {
            let g = locked();
            assert!(g.ring.is_empty());
            assert!(g.cur.is_empty());
            assert!(g.tick_start.is_none());
        }
        // On again: recording works (global state touched only here).
        let pool = Arc::new(StringPool::default());
        mark_server_thread(&pool);
        tick_begin(true);
        zone_begin("dd.pawn_tick");
        zone_end();
        tick_complete(true);
        {
            let g = locked();
            assert_eq!(g.ring.len(), 1);
            assert_eq!(g.ring.front().unwrap().rows.len(), 1);
        }
        // Leave the global state clean for other tests.
        tick_begin(false);
    }
}
