//! One dedicated-server frame, split into named stages.
//!
//! The sim thread ([`crate::server_thread`]) runs `while running { frame.tick() }`;
//! everything the old inline loop body did lives below, in a fixed stage
//! order — the Quake 3 `SV_Frame` shape: drain main-thread commands → wait for
//! the next slot → run one fixed tick.
//!
//! Pacing is an absolute deadline, not a poll or a spin: [`Ticker`] sleeps on
//! the OS timer until `start + n * period`, and a late wake skips the whole
//! slots it missed — the server never catches up. The grid starts at the
//! ticker's first wait, so loading a gamelib does not deliver a burst.
//!
//! Profiling: every stage is a puffin zone nested under one `server.frame`
//! root per iteration. Nested zone closes stay in the thread-local
//! profiler stream, so only the root's close crosses the global profiler
//! lock — once per frame, not once per phase.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use deerpunk_engine_common::deadline::Ticker;
use deerpunk_engine_renderer::gamelib_profile;

use crate::server_ctx::ServerThreadCtx;
use crate::server_thread::ServerThreadCmd;

/// Wall-clock length of one server performance window.
const PERF_WINDOW: Duration = Duration::from_secs(1);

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
    /// Wall time of the last [`Self::run_frame`], read by the pacing check.
    last_tick_wall: Duration,
    /// Per-window perf accumulator, folded in once per tick.
    perf: PerfWindow,
    /// Start of the open perf window; `None` until the first tick (so load
    /// time before the first tick does not skew `tps`).
    perf_window_start: Option<Instant>,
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
            // Placeholder: `tick` sets the real period before the first wait,
            // which is also where the grid starts.
            ticker: Ticker::new(Duration::from_millis(50)),
            last_tick_wall: Duration::ZERO,
            perf: PerfWindow::default(),
            perf_window_start: None,
        }
    }

    pub(crate) fn running(&self) -> bool {
        self.running.load(Ordering::Relaxed)
    }

    /// Tear the gamelib/engine down after the loop exited.
    pub(crate) fn shutdown(&mut self) {
        self.ctx.shutdown();
    }

    /// One frame iteration: commands → wait for the next slot → one fixed tick.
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
        let tick_dt = self.tick_period();
        self.ticker.set_period(tick_dt);
        let skipped = {
            let _z = gamelib_profile::zone_scope("server.wait");
            self.ticker.wait()
        };
        self.run_frame(tick_dt);
        self.ticks += 1;
        self.tick_health(tick_dt, skipped);
        self.accumulate_perf(tick_dt, skipped);
    }

    /// Fold this tick into the perf window and publish it when the window
    /// closes (once per [`PERF_WINDOW`] of wall time), like the `mem` feed.
    fn accumulate_perf(&mut self, tick_dt: Duration, skipped: u32) {
        let now = Instant::now();
        let start = *self.perf_window_start.get_or_insert(now);
        self.perf.record(self.last_tick_wall.as_secs_f64() * 1000.0);
        self.perf.add_skipped(skipped);
        let elapsed = now.duration_since(start);
        if elapsed < PERF_WINDOW {
            return;
        }
        let report = self.perf.close(
            elapsed.as_secs_f64(),
            self.ticks,
            1.0 / tick_dt.as_secs_f64(),
        );
        self.perf_window_start = Some(now);
        self.ctx.publish_perf(report);
    }

    /// The current fixed tick interval from `sv_tickrate` (same clamp as ever).
    fn tick_period(&self) -> Duration {
        let tickrate = self
            .ctx
            .cvar
            .get_f32_or("sv_tickrate", 20.0)
            .clamp(1.0, 240.0);
        Duration::from_secs_f64(1.0 / tickrate as f64)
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

    /// One fixed tick, in the order the old inline body ran it: the
    /// `sv_showsystems` tick window opens, sim → signal drain phase →
    /// replication run inside it, the window closes. Wall time is stored
    /// for the scheduler's pacing checks.
    fn run_frame(&mut self, dt: Duration) {
        let tick_t0 = Instant::now();
        // `sv_showsystems` read once per tick: while off the systems
        // collector costs one atomic store.
        let systems_cvar = self.ctx.cvar.get_bool_or("sv_showsystems", false);
        crate::server_systems::tick_begin(systems_cvar);
        let mut sim_ran = false;
        if self.ctx.tick_sim(dt.as_secs_f32()) {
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
}
