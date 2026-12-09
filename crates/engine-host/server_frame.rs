//! One dedicated-server frame, split into named stages.
//!
//! The sim thread ([`crate::server_thread`]) runs `while running { frame.tick() }`;
//! everything the old inline loop body did lives below, in a fixed stage
//! order — the Quake 3 `SV_Frame` shape: drain main-thread commands →
//! advance the fixed-tick catch-up loop → idle sleep.
//!
//! Profiling: every stage is a puffin zone nested under one `server.frame`
//! root per iteration. Nested zone closes stay in the thread-local
//! profiler stream, so only the root's close crosses the global profiler
//! lock — once per frame, not once per phase.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use deerpunk_engine_renderer::gamelib_profile;

use crate::server_ctx::ServerThreadCtx;
use crate::server_thread::ServerThreadCmd;

/// Sim-thread frame state: the [`ServerThreadCtx`] facade plus what
/// survives across iterations (dll_loaded, tick counter, fixed-tick
/// accumulator).
pub(crate) struct ServerFrame {
    ctx: ServerThreadCtx,
    cmd_rx: crossbeam_channel::Receiver<ServerThreadCmd>,
    running: Arc<AtomicBool>,
    dll_loaded: bool,
    ticks: u64,
    /// Wall time not yet consumed by whole ticks (`sv.timeResidual`).
    tick_accum: Duration,
    last: Instant,
    /// Wall time of the last `run_tick`, read by the scheduler's pacing check.
    last_tick_wall: Duration,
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
            tick_accum: Duration::ZERO,
            last: Instant::now(),
            last_tick_wall: Duration::ZERO,
        }
    }

    pub(crate) fn running(&self) -> bool {
        self.running.load(Ordering::Relaxed)
    }

    /// Tear the gamelib/engine down after the loop exited.
    pub(crate) fn shutdown(&mut self) {
        self.ctx.shutdown();
    }

    /// One frame iteration: commands → fixed ticks → idle sleep.
    pub(crate) fn tick(&mut self) {
        let _frame = gamelib_profile::zone_scope("server.frame");
        self.drain_main_commands();
        if !self.running() {
            // `Shutdown` arrived in the drain: leave without ticking.
            return;
        }
        self.step_fixed_ticks();
        self.idle_sleep();
    }

    /// Stage 1 — input: commands queued by the main thread (DLL load, map
    /// start, enable/disable, connect, console lines, shutdown).
    fn drain_main_commands(&mut self) {
        let _z = gamelib_profile::zone_scope("server.frame.cmds");
        while let Ok(cmd) = self.cmd_rx.try_recv() {
            match cmd {
                ServerThreadCmd::LoadDll(path) => {
                    self.ctx.load_server_dll(&path);
                    self.dll_loaded = true;
                }
                ServerThreadCmd::StartMap { world, seed } => {
                    log::info!("[server-thread] StartMap '{world}' seed={seed}");
                    if self.dll_loaded {
                        self.ctx.apply_gamelib_start_map(&world, seed);
                    } else {
                        self.ctx.queue_start_map(world, seed);
                    }
                }
                ServerThreadCmd::SetEnabled(on) => {
                    // Explicit host disable (net_disconnect / loopback stop):
                    // attached slots leave for real and the gamelib is
                    // notified once before the engine goes down. Map
                    // transitions must NOT do this — they call
                    // `apply_set_server_enabled(false)` synchronously over
                    // MethodDB and retain players.
                    if !on {
                        self.ctx.detach_all_players_for_disable();
                    }
                    self.ctx.apply_set_server_enabled(on);
                }
                ServerThreadCmd::ConnectLocal(name) => {
                    self.ctx.connect_local(name);
                }
                ServerThreadCmd::ExecCmd(line) => {
                    log::info!("[server-thread] exec (main → thread): {line}");
                    self.ctx.exec_console_line(&line);
                }
                ServerThreadCmd::Shutdown => {
                    self.running.store(false, Ordering::Relaxed);
                    break;
                }
            }
        }
    }

    /// Stage 2 — frame pacing + fixed-tick catch-up: accumulate wall time,
    /// run whole ticks while a full tick interval has passed, then warn
    /// (throttled) when the thread cannot keep the tick rate.
    fn step_fixed_ticks(&mut self) {
        let _z = gamelib_profile::zone_scope("server.frame.ticks");
        let now = Instant::now();
        let frame_dt = now - self.last;
        self.last = now;
        self.tick_accum += frame_dt;

        let tickrate = self
            .ctx
            .cvar
            .get_f32_or("sv_tickrate", 20.0)
            .clamp(1.0, 240.0);
        let tick_dt = Duration::from_secs_f64(1.0 / tickrate as f64);

        let tick_budget_ms = tick_dt.as_secs_f64() * 1000.0;
        let profile = self.ctx.cvar.get_f32_or("sv_thread_profile", 0.0) != 0.0;
        let mut ticks_this_loop = 0u32;
        while self.tick_accum >= tick_dt {
            self.tick_accum -= tick_dt;
            self.run_tick(tick_dt.as_secs_f32());
            self.ticks += 1;
            ticks_this_loop += 1;
            self.tick_health(tick_budget_ms, profile, ticks_this_loop);
        }
        if profile && ticks_this_loop > 0 {
            let hz = ticks_this_loop as f64 / frame_dt.as_secs_f64().max(1e-6);
            if hz < tickrate as f64 * 0.75 && self.ctx.warn_throttled() {
                log::warn!(
                    "[server-thread] catch-up loop: frame_dt={:.1}ms ran {} tick(s) (~{:.1}hz, want {:.0}hz)",
                    frame_dt.as_secs_f64() * 1000.0,
                    ticks_this_loop,
                    hz,
                    tickrate
                );
            }
        }
    }

    /// Scheduler-side bookkeeping after one tick: the heartbeat debug line
    /// and, under `sv_thread_profile`, the throttled "cannot keep up" warning.
    fn tick_health(&mut self, tick_budget_ms: f64, profile: bool, ticks_this_loop: u32) {
        let wall = self.last_tick_wall;
        if self.ticks == 1 || self.ticks % 3600 == 0 {
            log::debug!(
                "[server-thread] tick={} sv_enabled={}",
                self.ticks,
                self.ctx.enabled_flag.load(Ordering::Relaxed)
            );
        }
        if profile {
            let wall_ms = wall.as_secs_f64() * 1000.0;
            if wall_ms > tick_budget_ms * 1.5 && self.ctx.warn_throttled() {
                let accum_ms = self.tick_accum.as_secs_f64() * 1000.0;
                log::warn!(
                    "[server-thread] Can't keep up! tick={} wall={wall_ms:.1}ms budget={tick_budget_ms:.1}ms \
                     loop_ticks={ticks_this_loop} accum_ms={accum_ms:.1}",
                    self.ticks
                );
            }
        }
    }

    /// One fixed tick, in the order the old inline body ran it: the
    /// `sv_showsystems` tick window opens, sim → signal drain phase →
    /// replication run inside it, the window closes. Wall time is stored
    /// for the scheduler's pacing checks.
    fn run_tick(&mut self, dt: f32) {
        let _tick = gamelib_profile::zone_scope("server.tick");
        let tick_t0 = Instant::now();
        // `sv_showsystems` read once per tick: while off the systems
        // collector costs one atomic store.
        let systems_cvar = self.ctx.cvar.get_bool_or("sv_showsystems", false);
        crate::server_systems::tick_begin(systems_cvar);
        let mut sim_ran = false;
        if self.ctx.tick_sim(dt) {
            sim_ran = true;
            // Signal drain phase between completed ctx borrows: the
            // copied drain fn runs with no live borrow into the facade,
            // so the DLL re-entering through its stored ctx pointer
            // cannot alias a Rust `&mut`. Data still queued after the
            // callback stays queued for the next tick.
            if let Some(drain) = self.ctx.signal_phase_begin() {
                let _z = gamelib_profile::zone_scope("server.tick.signal_drain");
                drain();
                self.ctx.signal_phase_end();
            }
            self.replicate();
        }
        crate::server_systems::tick_complete(sim_ran);
        self.last_tick_wall = tick_t0.elapsed();
    }

    /// Replication half of one tick (AOI packets → delivery → usercmd
    /// acks); a zone of its own so the flame graph separates send work
    /// from the sim.
    fn replicate(&mut self) {
        let _z = gamelib_profile::zone_scope("server.tick.replicate");
        self.ctx.tick_replicate();
    }

    /// Stage 3 — idle pacing: coarse sleep while no gamelib is loaded
    /// (nothing to simulate), fine sleep otherwise so the catch-up loop
    /// wakes shortly after each tick interval.
    fn idle_sleep(&self) {
        let _z = gamelib_profile::zone_scope("server.frame.idle");
        if !self.dll_loaded {
            std::thread::sleep(Duration::from_millis(1));
        } else {
            std::thread::sleep(Duration::from_micros(200));
        }
    }
}
