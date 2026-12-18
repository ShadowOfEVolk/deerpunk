//! One dedicated-server frame, split into named stages.
//!
//! The sim thread ([`crate::server_thread`]) runs `while running { frame.tick() }`;
//! everything the old inline loop body did lives below, in a fixed stage
//! order — the Quake 3 `SV_Frame` shape: drain main-thread commands → wait for
//! the next slot (unless uncapped) → run simulation.
//!
//! Pacing is an absolute deadline, not a poll or a spin: [`Ticker`] sleeps on
//! the OS timer until `start + n * period`, and a late wake skips the whole
//! slots it missed — the server never catches up. The grid starts at the
//! ticker's first wait, so loading a gamelib does not deliver a burst.
//!
//! With `sv_tickrate 0` the active simulation runs without a deadline.
//! Each iteration advances by the measured interval, not a fixed amount.
//!
//! Each wall slot is split in two halves: a real-time half (net + inspector,
//! once per slot, always) and the simulation — a fixed-dt accumulator runs
//! `scale * sv_tickrate` steps of exactly `1/sv_tickrate` each (local
//! single-player only; dedicated/remote servers are pinned to scale 1).
//! Pausing accrues nothing, so there is no catch-up debt; each actual step
//! repeats the signal drain phase and replication. At the default scale of
//! 1 this is exactly one tick per slot — the old behavior.
//!
//! Profiling: every stage is a puffin zone nested under one `server.frame`
//! root per iteration. Nested zone closes stay in the thread-local
//! profiler stream, so only the root's close crosses the global profiler
//! lock — once per frame, not once per phase.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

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
    /// Absolute-grid tick clock; the period is refreshed from `sv_tickrate`
    /// before every wait.
    ticker: Ticker,
    /// Previous uncapped tick start. Never carry loading or pause time forward.
    uncapped_start: Option<Instant>,
    /// Wall time of the last [`Self::step`], read by the pacing check.
    last_tick_wall: Duration,
    /// Fraction of a simulation tick carried into the next wall slot.
    sim_acc: f64,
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
            ticker: Ticker::new(Duration::from_secs_f64(1.0 / 60.0)),
            uncapped_start: None,
            last_tick_wall: Duration::ZERO,
            sim_acc: 0.0,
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
                self.sim_acc = 0.0;
                return;
            };
            let elapsed = now.duration_since(previous).as_secs_f32();
            if elapsed > 0.0 {
                self.ctx.tick_realtime(elapsed);
                self.step(elapsed * scale as f32);
                self.accumulate_perf(0.0, 0);
            }
            return;
        }

        // Keep servicing networking while paused or between maps without
        // burning a core. Restart the deadline grid on leaving unlimited.
        let paced_rate = if rate == 0.0 { 60.0 } else { rate };
        let slot_dt = Duration::from_secs_f64(1.0 / paced_rate);
        if self.uncapped_start.take().is_some() {
            self.ticker = Ticker::new(slot_dt);
        } else {
            self.ticker.set_period(slot_dt);
        }
        let skipped = {
            let _z = gamelib_profile::zone_scope("server.wait");
            self.ticker.wait()
        };
        self.ctx.tick_realtime(slot_dt.as_secs_f32());
        if rate == 0.0 {
            self.accumulate_perf(0.0, skipped);
            return;
        }
        let (fraction, requested) = accrue_steps(self.sim_acc, scale);
        self.sim_acc = fraction;
        // Drop excess work rather than starving pause, shutdown and networking.
        let start = Instant::now();
        let mut steps = 0;
        while steps < requested {
            self.step(slot_dt.as_secs_f32());
            steps += 1;
            if steps < requested && start.elapsed() >= slot_dt {
                break;
            }
        }
        self.tick_health(slot_dt, skipped);
        self.accumulate_perf(scale / slot_dt.as_secs_f64(), skipped);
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
                    self.uncapped_start = None;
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
                "[server-thread] cannot keep up: skipped {skipped} tick(s) (want {:.0}hz)",
                1.0 / tick_dt.as_secs_f64()
            );
        }
    }

    /// One simulation step, in the order the old inline body ran it:
    /// the `sv_showsystems` tick window opens, sim → signal drain phase →
    /// replication run inside it, the window closes. Wall time is stored
    /// for the scheduler's pacing checks. Net and inspector already ran in
    /// the caller's real-time half; they do not repeat per step.
    fn step(&mut self, dt: f32) {
        let tick_t0 = Instant::now();
        // `sv_showsystems` read once per tick: while off the systems
        // collector costs one atomic store.
        let systems_cvar = self.ctx.cvar.get_bool_or("sv_showsystems", false);
        crate::server_systems::tick_begin(systems_cvar);
        let mut sim_ran = false;
        if self.ctx.tick_sim_step(dt) {
            sim_ran = true;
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
            self.replicate();
        }
        crate::server_systems::tick_complete(sim_ran);
        self.last_tick_wall = tick_t0.elapsed();
        self.perf.record(self.last_tick_wall.as_secs_f64() * 1000.0);
        self.ticks += 1;
        deerpunk_engine_common::mem::mark_frame(deerpunk_engine_common::mem::Domain::Server);
    }

    /// Replication half of one tick (AOI packets → delivery → usercmd
    /// acks); a zone of its own so the flame graph separates send work
    /// from the sim.
    fn replicate(&mut self) {
        let _z = gamelib_profile::zone_scope("server.replicate");
        self.ctx.tick_replicate();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
