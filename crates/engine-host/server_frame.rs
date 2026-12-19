//! One dedicated-server frame, split into named stages.
//!
//! The sim thread ([`crate::server_thread`]) runs `while running { frame.tick() }`;
//! everything the old inline loop body did lives below, in a fixed stage
//! order — the Quake 3 `SV_Frame` shape: drain main-thread commands → wait for
//! the next slot (unless uncapped) → run simulation.
//!
//! Pacing is an absolute deadline, not a poll or a spin: [`Ticker`] sleeps on
//! the OS timer until `start + n * period`. Missed deadlines feed bounded
//! simulation debt, not extra network polls. A new map starts a fresh grid.
//!
//! With `sv_tickrate 0` the active simulation runs without a deadline.
//! Each iteration advances by the measured interval, not a fixed amount.
//!
//! Each wall slot is split in two halves: a real-time half (net + inspector,
//! once per slot, always) and the simulation — a fixed-dt accumulator runs
//! `scale * sv_tickrate` steps of exactly `1/sv_tickrate` each (local
//! single-player only; dedicated/remote servers are pinned to scale 1).
//! Each step drains signals. One-shot messages go out as they occur; state
//! replication and cumulative input acknowledgements run once at the end.
//!
//! Profiling: every stage is a puffin zone nested under one `server.frame`
//! root per iteration. Nested zone closes stay in the thread-local
//! profiler stream, so only the root's close crosses the global profiler
//! lock — once per frame, not once per phase.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use deerpunk_engine_common::cvar::CvarSystem;
use deerpunk_engine_common::deadline::Ticker;
use deerpunk_engine_common::network::ServerPerfRpc;
use deerpunk_engine_renderer::gamelib_profile;

use crate::server_ctx::ServerThreadCtx;
use crate::server_thread::ServerThreadCmd;

/// Wall-clock length of one server performance window.
const PERF_WINDOW: Duration = Duration::from_secs(1);

/// Count in fractional ticks: even very small scales accumulate, and very
/// large ones never have to fit in a Duration.
fn accrue_steps(fraction: f64, scale: f64) -> (f64, u32) {
    let ticks = fraction + scale;
    (ticks.fract(), ticks as u32)
}

#[derive(Default)]
struct StepClock {
    fraction: f64,
    debt: u32,
    rate: f64,
}

impl StepClock {
    /// Keep the normal timescale request separate from catch-up: explicit
    /// fast-forward is still limited by the wall budget, not by 3x speed.
    /// Return the requested steps and, only when time is discarded, the
    /// maximum age of buffered input to keep. Never trim on a normal wake.
    fn begin_slot(
        &mut self,
        rate: f64,
        scale: f64,
        skipped: u32,
        cvar: &CvarSystem,
    ) -> (u32, Option<u32>) {
        if self.rate != rate {
            self.rate = rate;
            self.debt = 0;
        }
        if scale == 0.0 {
            return (0, None);
        }
        let (fraction, normal) = accrue_steps(self.fraction, scale);
        self.fraction = fraction;
        if skipped == 0 && self.debt == 0 {
            self.debt = normal;
            return (normal, None);
        }
        let (fraction, missed) = accrue_steps(fraction, f64::from(skipped) * scale);
        self.fraction = fraction;
        let read = |name, default| {
            cvar.with_string(name, |s| s.parse::<u32>().ok())
                .flatten()
                .unwrap_or(default)
        };
        let extra = read(crate::net_tick::SV_MAX_CATCHUP_TICKS, 2);
        let keep_ms = read(crate::net_tick::SV_MAX_CATCHUP_MS, 200);
        let limit = if extra == 0 {
            0
        } else {
            // Use the configured rate: rounding a 60 Hz period to ns
            // would turn a 200 ms window into 11 steps instead of 12.
            (f64::from(keep_ms) * rate / 1000.0) as u32
        };
        let owed = self.debt.saturating_add(missed);
        let overdue = owed.min(limit);
        self.debt = normal.saturating_add(overdue);
        let steps = normal.saturating_add(overdue.min(extra));
        (steps, (owed > limit).then_some(keep_ms))
    }

    fn finish_slot(&mut self, completed: u32) {
        self.debt -= completed;
    }
}

/// One closed server performance window, handed to
/// [`ServerThreadCtx::publish_perf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PerfReport {
    pub tickrate: f64,
    pub tps: f64,
    pub ticks_total: u64,
    pub tick_ms_last: f64,
    pub tick_ms_avg: f64,
    pub tick_ms_max: f64,
    pub skipped_ticks: u64,
}

/// Accumulates tick wall times and skipped slots over one wall-clock window
/// (sim thread). Arithmetic only — no clock — so the window math is testable.
#[derive(Debug, Default)]
struct PerfWindow {
    ticks: u32,
    skipped: u32,
    tick_ms_sum: f64,
    tick_ms_max: f64,
    tick_ms_last: f64,
}

impl PerfWindow {
    /// Record one completed tick's wall time (ms).
    fn record(&mut self, tick_ms: f64) {
        self.ticks += 1;
        self.tick_ms_sum += tick_ms;
        self.tick_ms_last = tick_ms;
        self.tick_ms_max = self.tick_ms_max.max(tick_ms);
    }

    /// Add the slots one late wake skipped.
    fn add_skipped(&mut self, skipped: u32) {
        self.skipped += skipped;
    }

    /// Close the window: `tps` over `window_secs`, average/max/last tick ms,
    /// total ticks and skipped slots; resets for the next window.
    fn close(&mut self, window_secs: f64, ticks_total: u64, tickrate: f64) -> PerfReport {
        let count = f64::from(self.ticks.max(1));
        let report = PerfReport {
            tickrate,
            tps: f64::from(self.ticks) / window_secs,
            ticks_total,
            tick_ms_last: self.tick_ms_last,
            tick_ms_avg: self.tick_ms_sum / count,
            tick_ms_max: self.tick_ms_max,
            skipped_ticks: u64::from(self.skipped),
        };
        *self = Self::default();
        report
    }
}

/// Sim-thread frame state: the [`ServerThreadCtx`] facade plus what
/// survives across iterations (dll_loaded, tick counter, tick clock).
pub(crate) struct ServerFrame {
    ctx: ServerThreadCtx,
    cmd_rx: crossbeam_channel::Receiver<ServerThreadCmd>,
    running: Arc<AtomicBool>,
    dll_loaded: bool,
    ticks: u64,
    /// Starting a map or leaving uncapped mode starts a new deadline grid.
    ticker: Option<Ticker>,
    /// Previous uncapped tick start. Never carry loading or pause time forward.
    uncapped_start: Option<Instant>,
    last_tick_wall: Duration,
    clock: StepClock,
    /// Per-window perf accumulator, folded in once per tick.
    perf: PerfWindow,
    /// Start of the open perf window; `None` until the first tick (so load
    /// time before the first tick does not skew `tps`).
    perf_window_start: Option<Instant>,
    /// Require two slow windows; one long map load isn't sustained overload.
    slow_windows: u8,
    last_target: f64,
}

impl ServerFrame {
    pub(crate) fn new(
        ctx: ServerThreadCtx,
        cmd_rx: crossbeam_channel::Receiver<ServerThreadCmd>,
        running: Arc<AtomicBool>,
    ) -> Self {
        Self {
            ctx,
            cmd_rx,
            running,
            dll_loaded: false,
            ticks: 0,
            ticker: None,
            uncapped_start: None,
            last_tick_wall: Duration::ZERO,
            clock: StepClock::default(),
            perf: PerfWindow::default(),
            perf_window_start: None,
            slow_windows: 0,
            last_target: 0.0,
        }
    }

    pub(crate) fn running(&self) -> bool {
        self.running.load(Ordering::Relaxed)
    }

    /// Tear the gamelib/engine down after the loop exited.
    pub(crate) fn shutdown(&mut self) {
        self.ctx.shutdown();
    }

    /// One frame iteration: commands, pacing, networking and simulation.
    pub(crate) fn tick(&mut self) {
        let _frame = gamelib_profile::zone_scope("server.frame");
        self.drain_main_commands();
        if !self.running() {
            // `Shutdown` arrived in the drain: leave without ticking.
            return;
        }
        if !self.dll_loaded {
            // No gamelib to simulate: block on the command channel instead of
            // ticking. `Shutdown` arrives as a command, so this still exits,
            // and the tick grid starts only once a gamelib is loaded.
            match self.cmd_rx.recv() {
                Ok(cmd) => self.handle_command(cmd),
                Err(_) => self.running.store(false, Ordering::Relaxed),
            }
            return;
        }
        let rate = crate::net_tick::server_tickrate(&self.ctx.cvar);
        let scale = if crate::cvar::RESERVE_LOCAL_PLAYER && self.ctx.engine.max_players() == 1 {
            f64::from(crate::cvar::simulation_scale(&self.ctx.cvar))
        } else {
            1.0
        };
        if rate == 0.0 && scale > 0.0 && self.ctx.engine.enabled {
            let now = Instant::now();
            let Some(previous) = self.uncapped_start.replace(now) else {
                self.ticker = None;
                self.clock = StepClock::default();
                return;
            };
            let elapsed = now.duration_since(previous).as_secs_f32();
            if elapsed > 0.0 {
                self.ctx.tick_realtime(elapsed);
                self.run_steps(elapsed * scale as f32, 1, Duration::ZERO);
                self.accumulate_perf(0.0, 0);
            }
            return;
        }

        // Keep servicing networking while paused or between maps without
        // burning a core. Restart the deadline grid on leaving unlimited.
        let paced_rate = if rate == 0.0 { 60.0 } else { rate };
        let slot_dt = Duration::from_secs_f64(1.0 / paced_rate);
        self.uncapped_start = None;
        let ticker = self.ticker.get_or_insert_with(|| Ticker::new(slot_dt));
        ticker.set_period(slot_dt);
        let skipped = {
            let _z = gamelib_profile::zone_scope("server.wait");
            ticker.wait()
        };
        self.ctx.tick_realtime(slot_dt.as_secs_f32());
        if rate == 0.0 || !self.ctx.engine.enabled {
            self.clock = StepClock::default();
            self.accumulate_perf(0.0, skipped);
            return;
        }
        let (requested, trim_ms) = self.clock.begin_slot(rate, scale, skipped, &self.ctx.cvar);
        if let Some(keep_ms) = trim_ms {
            self.ctx.engine.players.trim_stale_usercmds(keep_ms);
        }
        let completed = self.run_steps(slot_dt.as_secs_f32(), requested, slot_dt);
        self.clock.finish_slot(completed);
        if completed != 0 {
            self.tick_health(slot_dt, skipped);
        }
        self.accumulate_perf(scale / slot_dt.as_secs_f64(), skipped);
    }

    fn reset_pacing(&mut self) {
        self.clock = StepClock::default();
        self.ticker = None;
        self.uncapped_start = None;
    }

    /// Close the wall-clock window even if the simulation is paused.
    fn accumulate_perf(&mut self, step_rate: f64, skipped: u32) {
        let now = Instant::now();
        let start = *self.perf_window_start.get_or_insert(now);
        self.perf.add_skipped(skipped);
        let elapsed = now.duration_since(start);
        if elapsed < PERF_WINDOW {
            return;
        }
        let report = self
            .perf
            .close(elapsed.as_secs_f64(), self.ticks, step_rate);
        self.perf_window_start = Some(now);
        self.ctx.publish_perf(report);

        // Only send sustained warnings and one reliable clear on recovery.
        // A scale change or pause invalidates the previous rate comparison.
        let was_low = self.slow_windows == 2;
        let target = report.tickrate;
        let threshold = if was_low { 0.95 } else { 0.85 };
        // At fractional simulation speeds a healthy window may contain
        // one fewer step simply because a whole step hasn't accrued yet.
        if self.ctx.enabled_flag.load(Ordering::Relaxed)
            && target == self.last_target
            && report.tps < target * threshold
            && (target - report.tps >= 1.0 || report.skipped_ticks > 0)
        {
            self.slow_windows = (self.slow_windows + 1).min(2);
        } else {
            self.slow_windows = 0;
        }
        self.last_target = target;
        let low = self.slow_windows == 2;
        if low || was_low {
            let stats = ServerPerfRpc {
                target: if low { target as f32 } else { 0.0 },
                tps: report.tps as f32,
                tick_ms: report.tick_ms_avg as f32,
            };
            self.ctx.deliver_s2c_broadcast(&[stats.to_packet()]);
        }
    }

    /// Stage 1 — input: commands queued by the main thread (DLL load, map
    /// start, enable/disable, connect, console lines, shutdown).
    fn drain_main_commands(&mut self) {
        let _z = gamelib_profile::zone_scope("server.cmds");
        while let Ok(cmd) = self.cmd_rx.try_recv() {
            self.handle_command(cmd);
            if !self.running() {
                break;
            }
        }
    }

    /// One command from the main thread. Shared by the drain and by the
    /// blocking wait taken while no gamelib is loaded.
    fn handle_command(&mut self, cmd: ServerThreadCmd) {
        match cmd {
            ServerThreadCmd::LoadDll(path) => {
                // A failed load must not look loaded: `dll_loaded` gates
                // ticking and queued map starts (issue #8).
                self.dll_loaded = self.ctx.load_server_dll(&path);
                self.reset_pacing();
            }
            ServerThreadCmd::StartMap(start) => {
                log::info!(
                    "[server-thread] StartMap '{}' seed={} maxplayers={}",
                    start.world,
                    start.seed,
                    start.max_players
                );
                if self.dll_loaded {
                    self.ctx.apply_gamelib_start_map(start);
                    self.reset_pacing();
                } else {
                    self.ctx.pending_start_map = Some(start);
                }
            }
            ServerThreadCmd::SetEnabled(on) => {
                // Explicit host disable (net_disconnect / loopback stop):
                // attached slots leave for real and the gamelib is
                // notified once before the engine goes down. Map
                // transitions must NOT do this — they call
                // `apply_set_server_enabled(false)` synchronously over
                // MethodDB and retain the local player.
                if !on {
                    self.ctx.detach_all_players_for_disable();
                    self.reset_pacing();
                }
                self.ctx.apply_set_server_enabled(on);
            }
            ServerThreadCmd::ConnectLocal(name) => {
                self.ctx.connect_local(name);
            }
            ServerThreadCmd::ExecCmd { name, args } => {
                log::info!("[server-thread] exec (main → thread): {name} {args:?}");
                self.ctx.exec_console_args(&name, &args);
            }
            ServerThreadCmd::Shutdown => {
                self.running.store(false, Ordering::Relaxed);
            }
        }
    }

    /// Scheduler-side bookkeeping after one tick: the heartbeat debug line
    /// and, under `sv_thread_profile`, the throttled overload warnings (a
    /// slow tick, and slots a late wake skipped).
    fn tick_health(&mut self, tick_dt: Duration, skipped: u32) {
        if self.ticks == 1 || self.ticks % 3600 == 0 {
            log::debug!(
                "[server-thread] tick={} sv_enabled={}",
                self.ticks,
                self.ctx.enabled_flag.load(Ordering::Relaxed)
            );
        }
        if self.ctx.cvar.get_f32_or("sv_thread_profile", 0.0) == 0.0 {
            return;
        }
        let budget_ms = tick_dt.as_secs_f64() * 1000.0;
        let wall_ms = self.last_tick_wall.as_secs_f64() * 1000.0;
        if wall_ms > budget_ms * 1.5 && self.ctx.warn_throttled() {
            log::warn!(
                "[server-thread] Can't keep up! tick={} wall={wall_ms:.1}ms budget={budget_ms:.1}ms",
                self.ticks
            );
        }
        if skipped > 0 && self.ctx.warn_throttled() {
            log::warn!(
                "[server-thread] missed {skipped} deadline(s) (want {:.0}hz)",
                1.0 / tick_dt.as_secs_f64()
            );
        }
    }

    /// Stop early if simulation alone has spent a wall slot. Replication
    /// belongs to the last actual step, including an early budget exit.
    fn run_steps(&mut self, dt: f32, requested: u32, budget: Duration) -> u32 {
        if requested == 0 {
            return 0;
        }
        let start = Instant::now();
        let systems_cvar = self.ctx.cvar.get_bool_or("sv_showsystems", false);
        let mut completed = 0;
        while completed < requested {
            let tick_t0 = Instant::now();
            crate::server_systems::tick_begin(systems_cvar);
            if !self.ctx.tick_sim_step(dt) {
                crate::server_systems::tick_complete(false);
                break;
            }
            // Signal drain phase between completed ctx borrows: the
            // copied drain fn runs with no live borrow into the facade,
            // so the DLL re-entering through its stored ctx pointer
            // cannot alias a Rust `&mut`. Data still queued after the
            // callback stays queued for the next tick.
            if let Some(drain) = self.ctx.signal_phase_begin() {
                let _z = gamelib_profile::zone_scope("server.signals");
                drain();
                self.ctx.signal_phase_end();
            }
            self.ctx.finish_sim_step();
            completed += 1;
            let last = completed == requested || start.elapsed() >= budget;
            if last {
                let _z = gamelib_profile::zone_scope("server.replicate");
                self.ctx.tick_replicate();
            }
            crate::server_systems::tick_complete(true);
            self.last_tick_wall = tick_t0.elapsed();
            self.perf.record(self.last_tick_wall.as_secs_f64() * 1000.0);
            self.ticks += 1;
            deerpunk_engine_common::mem::mark_frame(deerpunk_engine_common::mem::Domain::Server);
            if last {
                break;
            }
        }
        completed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missed_deadlines_are_repaid_once_even_after_a_budget_exit() {
        let mut clock = StepClock::default();
        let cvar = CvarSystem::new();
        for (skipped, expected, completed) in [(4, 3, 1), (0, 3, 3), (0, 3, 3), (0, 1, 1)] {
            assert_eq!(
                clock.begin_slot(30.0, 1.0, skipped, &cvar),
                (expected, None)
            );
            clock.finish_slot(completed);
        }
        assert_eq!(clock.begin_slot(30.0, 1.0, 0, &cvar), (1, None));
    }

    #[test]
    fn catch_up_limits_are_live_and_exactly_full_is_not_overflow() {
        let mut clock = StepClock::default();
        let cvar = CvarSystem::new();
        let set = |name, value| crate::cvar::set_cvar(&cvar, name, value);
        assert_eq!(clock.begin_slot(60.0, 1.0, 12, &cvar), (3, None));
        clock.finish_slot(3);
        assert!(set("sv_maxcatchupticks", "1"));
        assert!(set("sv_maxcatchupms", "100"));
        assert!(!set("sv_maxcatchupms", "-1"));
        assert!(!set("sv_maxcatchupticks", "1.5"));
        assert_eq!(clock.begin_slot(60.0, 1.0, 0, &cvar), (2, Some(100)));
        clock.finish_slot(2);
        assert!(set("sv_maxcatchupticks", "0"));
        assert_eq!(clock.begin_slot(60.0, 1.0, 1, &cvar), (1, Some(100)));
        clock.finish_slot(1);
        assert!(set("sv_maxcatchupticks", "2"));
        assert_eq!(clock.begin_slot(60.0, 1.0, 0, &cvar), (1, None));
        clock.finish_slot(1);
        assert!(set("sv_maxcatchupms", "0"));
        assert_eq!(clock.begin_slot(30.0, 1.0, 1, &cvar), (1, Some(0)));
    }

    #[test]
    fn repeated_30hz_stalls_do_not_build_a_timed_input_queue() {
        use deerpunk_engine_common::network::UserCmd;
        use deerpunk_engine_server::PlayerConnections;

        let mut players = PlayerConnections::default();
        players.connect_local("local");
        let mut clock = StepClock::default();
        let dt = Duration::from_secs_f64(1.0 / 30.0);
        let cvar = CvarSystem::new();
        let mut sent = 0;
        let mut consumed = 0;
        // 60 input samples/s, one missed server deadline each second.
        // The initial 200 ms of banked credit must not hide long-term drift.
        for wake in 1..=29 * 60 {
            let skipped = u32::from(wake % 29 == 0);
            for _ in 0..2 * (1 + skipped) {
                sent += 1;
                players.push_timed_usercmd(
                    0,
                    UserCmd {
                        sequence: sent,
                        duration_us: 16_667,
                        ..Default::default()
                    },
                );
            }
            let (steps, trim) = clock.begin_slot(30.0, 1.0, skipped, &cvar);
            assert_eq!(trim, None);
            for _ in 0..steps {
                players.replenish_cmd_budget(dt.as_secs_f32());
                while let Some(cmd) = players.pop_timed_usercmd(0) {
                    consumed += 1;
                    assert_eq!(cmd.sequence, consumed);
                }
            }
            clock.finish_slot(steps);
            assert!(sent - consumed <= 1, "input backlog at wake {wake}");
        }
    }

    #[test]
    fn long_stall_is_bounded_and_pause_adds_no_debt() {
        let mut clock = StepClock::default();
        // One current tick plus 200 ms of recovery, spread across two wakes.
        let cvar = CvarSystem::new();
        assert_eq!(clock.begin_slot(20.0, 1.0, u32::MAX, &cvar), (3, Some(200)));
        clock.finish_slot(3);
        assert_eq!(clock.begin_slot(20.0, 0.0, 100, &cvar), (0, None));
        assert_eq!(clock.begin_slot(20.0, 1.0, 0, &cvar), (3, None));
        clock.finish_slot(3);
        assert_eq!(clock.begin_slot(20.0, 1.0, 0, &cvar), (1, None));
        clock.finish_slot(1);
        assert_eq!(clock.begin_slot(20.0, 0.5, 2, &cvar), (1, None));
        clock.finish_slot(1);
        assert_eq!(clock.begin_slot(20.0, 0.5, 0, &cvar), (1, None));
    }

    #[test]
    fn catch_up_steps_replenish_input_and_send_one_final_ack() {
        use deerpunk_engine_common::network::{UserCmd, UserCmdAckRpc};

        let mut ctx = crate::server_ctx::tests::test_ctx();
        ctx.engine.initialize(".").unwrap();
        ctx.engine.set_enabled(true);
        ctx.engine.players.connect_local("local");
        ctx.engine.slots_play.mark_ready(0);
        ctx.engine.players.set_usercmd(
            0,
            UserCmd {
                sequence: 17,
                ..Default::default()
            },
        );
        // Exhaust a second slot's initial 200 ms of input credit.
        ctx.engine.players.connect_remote(1, "remote");
        for sequence in 1..=6 {
            ctx.engine.players.push_timed_usercmd(
                1,
                UserCmd {
                    sequence,
                    duration_us: if sequence <= 2 { 100_000 } else { 49_000 },
                    ..Default::default()
                },
            );
        }
        let pop = |ctx: &mut ServerThreadCtx| ctx.engine.players.pop_timed_usercmd(1);
        assert_eq!(pop(&mut ctx).unwrap().sequence, 1);
        assert_eq!(pop(&mut ctx).unwrap().sequence, 2);
        assert!(pop(&mut ctx).is_none());

        let wire = ctx.loopback.clone();
        ctx.gamelib_schedule.add_system(move |dt| {
            assert_eq!(dt, 0.05);
            assert!(wire.receive_server_packets().is_empty(), "premature ACK");
        });
        let (_, rx) = crossbeam_channel::unbounded();
        let mut frame = ServerFrame::new(ctx, rx, Arc::new(AtomicBool::new(true)));
        assert_eq!(frame.run_steps(0.05, 3, Duration::from_secs(10)), 3);
        for sequence in 3..=5 {
            assert_eq!(pop(&mut frame.ctx).unwrap().sequence, sequence);
        }
        assert!(pop(&mut frame.ctx).is_none());
        let packets = frame.ctx.loopback.receive_server_packets();
        let [packet] = packets.as_slice() else {
            panic!("expected one cumulative ACK: {packets:?}");
        };
        let ack = UserCmdAckRpc::decode_packet(packet).unwrap();
        assert_eq!((ack.ack_sequence, ack.server_tick), (17, 3));

        // A hard wall-budget exit still has to flush the step that ran.
        frame.ctx.engine.players.set_usercmd(
            0,
            UserCmd {
                sequence: 18,
                ..Default::default()
            },
        );
        assert_eq!(frame.run_steps(0.05, 3, Duration::ZERO), 1);
        let packets = frame.ctx.loopback.receive_server_packets();
        let ack = UserCmdAckRpc::decode_packet(&packets[0]).unwrap();
        assert_eq!((ack.ack_sequence, ack.server_tick), (18, 4));
    }

    #[test]
    fn perf_window_reports_tps_avg_max_and_skipped() {
        let mut window = PerfWindow::default();
        // 20 ticks in one second, 5 ms apart, one late wake skipping 2 slots.
        for _ in 0..20 {
            window.record(5.0);
        }
        window.add_skipped(2);
        let report = window.close(1.0, 1234, 20.0);
        assert_eq!(report.tps, 20.0);
        assert_eq!(report.tick_ms_last, 5.0);
        assert_eq!(report.tick_ms_avg, 5.0);
        assert_eq!(report.tick_ms_max, 5.0);
        assert_eq!(report.skipped_ticks, 2);
        assert_eq!(report.ticks_total, 1234);
        assert_eq!(report.tickrate, 20.0);
    }

    #[test]
    fn perf_window_max_tracks_the_slowest_tick_and_resets() {
        let mut window = PerfWindow::default();
        window.record(3.0);
        window.record(11.5);
        window.record(4.0);
        let report = window.close(0.5, 3, 60.0);
        assert_eq!(report.tick_ms_max, 11.5);
        assert_eq!(report.tick_ms_avg, (3.0 + 11.5 + 4.0) / 3.0);
        assert_eq!(report.tps, 6.0); // 3 ticks / 0.5 s

        // Closed window resets: a fresh close reports the empty window.
        let empty = window.close(1.0, 4, 60.0);
        assert_eq!(empty.tps, 0.0);
        assert_eq!(empty.skipped_ticks, 0);
    }

    #[test]
    fn accumulator_preserves_fraction_across_pause_and_speed_changes() {
        let (fraction, steps) = accrue_steps(0.0, 0.015625);
        assert_eq!(steps, 0);
        assert_eq!(accrue_steps(fraction, 0.0), (fraction, 0));
        assert_eq!(accrue_steps(fraction, 32.984375), (0.0, 33));
        assert_eq!(accrue_steps(0.0, 1.0), (0.0, 1));
    }
}
