//! Simulation-thread server facade.
//!
//! The single main-thread [`Host`] hands the sim thread this explicit facade:
//! the [`ServerEngine`] it owns, shared `Arc`s (loopback, cvar, inspector
//! share, enabled mirror) and per-side registries (user messages, resources,
//! mesh registry, gamelib schedule). This is NOT a Host: no cmd system, no fs,
//! no gameinfo, no inspector, no client. Console lines and gamelib command
//! registrations route to the main Host over [`ServerToMain`].

use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use deerpunk_engine_common::cvar::CvarSystem;
use deerpunk_engine_common::network::field_apply::read_field;
use deerpunk_engine_common::network::field_path::FieldValue;
use deerpunk_engine_common::network::protocol::{CLC, SVC};
use deerpunk_engine_common::network::sound_event::{SoundPlayRpc, SoundStopRpc};
use deerpunk_engine_common::network::user_message::write_packet;
use deerpunk_engine_common::network::{
    HostCommand, NetLoopback, UserCmd, UserCmdAckRpc, USERCMD_SIZE,
};
use deerpunk_engine_common::physics::{PhysicsStats, PhysicsUnits};
use deerpunk_engine_common::property::PropertyId;
use deerpunk_engine_common::resource::{MeshRegistry, ResourceManager};
use deerpunk_engine_common::world::World;
use deerpunk_engine_server::server_net::UdpAccess;

use crate::cmd::CmdCallback;
use crate::connect_auth;
use crate::engine_api::engine_api::MethodDB;
use crate::inspector::ServerInspectShare;
use crate::lan;
use crate::net;
use crate::schedule::{CallbackSystem, Schedule};
use crate::signal_bus::SignalBus;
use crate::system_profiler;
use crate::user_messages::UserMessageRegistry;
use crate::{ServerDll, ServerEngine};

use deerpunk_engine_api::signal::{SignalBatchRaw, SignalError};

/// Messages from the sim thread to the main-thread Host.
pub enum ServerToMain {
    /// Register a main-console PROXY for a server gamelib command: the proxy
    /// forwards the typed line back over `ServerThreadCmd::ExecCmd`, and the
    /// command executes on the sim thread (same shape as the old
    /// `main_cmd_proxy`).
    RegisterProxyCommand(String),
    /// Server DLL finished `init` — main execs configs + starts the inspector.
    ServerDllStarted,
    /// Server DLL failed to load (missing file, ABI mismatch): the main
    /// thread stops waiting on the handshake immediately (issue #8).
    ServerDllFailed(String),
}

/// Physics stats snapshot shared sim-thread → host UI (`phys_speeds` infobox
/// block). The sim thread publishes each tick while the cvar is on; the main
/// thread reads without touching the engine — same shape as the enabled
/// mirror / inspector share.
pub struct PhysStatsShare {
    stats: parking_lot::Mutex<PhysicsStats>,
}

impl PhysStatsShare {
    pub fn new() -> Self {
        Self {
            stats: parking_lot::Mutex::new(PhysicsStats::default()),
        }
    }

    /// Replace the snapshot (sim thread, per tick while `phys_speeds` is on).
    pub fn publish(&self, stats: PhysicsStats) {
        *self.stats.lock() = stats;
    }

    /// Copy for formatting on the main thread (small: counts + ≤5 rows).
    pub fn snapshot(&self) -> PhysicsStats {
        self.stats.lock().clone()
    }
}

/// Server-side collider debug wireframe (`r_phys_debug` bit 1), shared sim
/// thread → local host. The sim thread publishes the server world's real
/// collider geometry (world-space line segments: player capsules + prop
/// compounds) each tick while the cvar is on; the host appends it to its own
/// debug draw. A remote client has no such share, so it never sees server
/// geometry, and there is no net/FFI and no per-frame roundtrip — the same
/// shape as [`PhysStatsShare`].
///
/// The snapshot is culled on the sim thread around the local pawn's
/// authoritative `TransformComponent` position (see `tick_sim_step`), not the
/// client camera: server geometry is server-side, so it must not depend on
/// the client's presentation view (which a freecam can move anywhere).
pub struct PhysDebugShare {
    /// Published world-space line segments (empty when the cvar is off).
    lines: parking_lot::Mutex<Vec<deerpunk_engine_renderer::DebugPrimitive>>,
}

impl PhysDebugShare {
    pub fn new() -> Self {
        Self {
            lines: parking_lot::Mutex::new(Vec::new()),
        }
    }

    /// Sim thread: replace the snapshot (reuses the stored allocation).
    pub fn publish(&self, lines: &[deerpunk_engine_renderer::DebugPrimitive]) {
        let mut dst = self.lines.lock();
        dst.clear();
        dst.extend_from_slice(lines);
    }

    /// Host: append the snapshot to `out` (no-op while empty).
    pub fn append_to(&self, out: &mut Vec<deerpunk_engine_renderer::DebugPrimitive>) {
        let src = self.lines.lock();
        if !src.is_empty() {
            out.extend_from_slice(&src);
        }
    }
}

/// Everything the server simulation genuinely needs on its thread.
pub struct ServerThreadCtx {
    /// The simulation itself + the loaded server gamelib DLL.
    pub engine: ServerEngine,
    /// Shared in-process CLC/SVC wire queues (no thread required).
    pub loopback: Arc<NetLoopback>,
    /// Shared cvar table (internally locked; same `Arc` the main Host holds).
    pub cvar: Arc<CvarSystem>,
    /// Same dictionary as the main host, including on a listen server.
    pub strings: Arc<deerpunk_engine_common::string_pool::StringPool>,
    /// Game dir (the main Host owns the fs; the thread only needs the path).
    pub gamedir: PathBuf,
    /// Per-side user-message registry (ids must match the client side by
    /// registration order; hooks live on the main Host's registry).
    pub um: UserMessageRegistry,
    /// Reused `SVC::UserMessage` packet buffer for [`Self::um_send`] (cleared
    /// per send) so per-tick sends do not allocate a fresh `Vec`.
    pub(crate) um_packet_scratch: Vec<u8>,
    /// Gamelib systems from `v1:schedule:add_system` (ticked from [`Self::tick`]).
    pub gamelib_schedule: Schedule,
    /// Server-only SignalBus (topics, FIFO, drain callback). Lives on the sim
    /// thread; drained once per tick after the engine sim, before replication.
    pub signal_bus: SignalBus,
    /// Server-side resource manager. `ResourceManager` is `RefCell`-based
    /// (not `Sync`), so the thread keeps its own loader set like the old
    /// server-thread Host did.
    pub resources: ResourceManager,
    /// Server-side mesh handles for spawn + `Mesh3D` component writes.
    pub mesh_registry: MeshRegistry,
    /// Console lines / command registrations → main Host.
    pub server_to_host: crossbeam_channel::Sender<ServerToMain>,
    /// Mirrored `engine.enabled` so the main thread can read server state
    /// without touching the engine (old server-thread enabled sink).
    pub enabled_flag: Arc<AtomicBool>,
    /// Inspector publisher for server-world collections (rows, players, detail).
    pub inspect_share: Arc<ServerInspectShare>,
    /// `phys_speeds` infobox feed, published by the sim thread each tick.
    pub phys_stats: Arc<PhysStatsShare>,
    /// Collider debug wireframe (`r_phys_debug` bit 1) → local host.
    pub phys_debug: Arc<PhysDebugShare>,
    /// `r_phys_debug` bit 1 was on last tick (clears the snapshot once off).
    pub(crate) phys_debug_was_on: bool,
    /// Server gamelib console commands, registered thread-side and executed
    /// here (old server-thread CmdSystem semantics).
    pub console_commands: Vec<ConsoleCommand>,
    /// Set once the gamelib started a map; gates inspector publishes so the
    /// no-world case defers/errors instead of replying with empty snapshots.
    pub inspect_world_ready: bool,
    /// Delta history for `serverentities` / `players` (sim-thread owned;
    /// diffs are computed here so no per-revision state crosses threads).
    pub entities_delta: crate::inspector::CollectionDelta,
    pub players_delta: crate::inspector::CollectionDelta,
    /// Start-map request that arrived before the gamelib loaded.
    pub(crate) pending_start_map: Option<crate::server_thread::MapStart>,
    /// Once a map starts, server cvar reads use its latched slot count.
    pub(crate) map_started: bool,
    /// Overload-warning throttle state (5s, shared by both warning kinds).
    pub last_overload_warn: Option<Instant>,
}

/// One server gamelib console command (`v1:cmd:register`). Lives in the
/// facade's own registry; invoked from [`ServerThreadCtx::exec_console_line`]
/// on the sim thread.
#[derive(Clone)]
pub(crate) struct ConsoleCommand {
    pub(crate) name: String,
    pub(crate) callback: CmdCallback,
    pub(crate) user: *mut c_void,
}

impl ServerThreadCtx {
    /// The loaded server gamelib DLL's own heap counters, or `None` when no
    /// DLL is loaded / it predates the `deerpunk_gamelib_heap_stats` export.
    /// The counters are plain atomics inside the DLL, so this is safe from any
    /// thread that holds the handle.
    pub fn gamelib_heap_stats(&self) -> Option<deerpunk_engine_ffi::GamelibHeapStats> {
        self.engine
            .dll
            .as_ref()
            .and_then(|dll| dll.gamelib_heap_stats())
    }

    /// One-time setup on the sim thread (old `Host::server_initialize`):
    /// loaders, engine init, server-world component registration.
    pub fn setup(&mut self) {
        let cvar = self.cvar.clone();
        self.engine.world.set_log_registrations(move || {
            cvar.get_bool_or(crate::cvar::ECS_LOG_REGISTRATION, false)
        });
        deerpunk_engine_common::resource::register_default_loaders(&self.resources, &self.gamedir);
        if let Err(e) = self.engine.initialize(&self.gamedir) {
            log::error!("[host] server_engine.initialize: {e}");
        }
        self.engine.configure_player_slots(
            crate::cvar::DEFAULT_MAX_PLAYERS,
            crate::cvar::RESERVE_LOCAL_PLAYER,
        );
        let world = &self.engine.world;
        Self::register_server_world_components(world);
    }

    fn register_server_world_components(world: &World) {
        use deerpunk_engine_common::components::*;
        use deerpunk_engine_common::physics::Collider;
        deerpunk_engine_common::scene::register_engine_prefab_appliers(world);
        deerpunk_engine_common::scene::register_engine_component_inspect(world);
        world.component_init::<Terrain>();
        world.component_init::<TerrainSplatMaterial>();
        world.component_init::<Collider>();
        world.component_init::<ParticleEmitter>();
    }

    /// Load the server gamelib on this thread. `init` runs here with the
    /// facade as the gamelib's ctx and a facade-overridden resolver; configs
    /// exec + inspector start happen on the main thread after
    /// [`ServerToMain::ServerDllStarted`].
    /// Returns `true` when the gamelib loaded and `init` ran; callers must
    /// not treat a failed load as a loaded DLL (issue #8).
    pub fn load_server_dll(&mut self, path: &str) -> bool {
        log::debug!("[server-thread] loading gamelib: {path}");
        // A new DLL is a new identity: stale topics, the old gamelib's drain
        // callback (a fn pointer into code about to be replaced) and queued
        // events must never reach or fire into it.
        self.signal_bus.reset_dll();
        let ctx_ptr = self as *mut ServerThreadCtx as *mut u8;
        let resolver = MethodDB::new_facade().into_resolver();
        match ServerDll::load(path) {
            Ok(server) => {
                unsafe {
                    server.init(ctx_ptr, resolver);
                }
                self.engine.dll = Some(server);
                self.engine.world.log_registration_summary("server");
                log::info!("[server-thread] gamelib loaded: {path}");
            }
            Err(e) => {
                log::error!("server DLL load failed: {e}");
                let _ = self
                    .server_to_host
                    .send(ServerToMain::ServerDllFailed(format!("{e}")));
                return false;
            }
        }
        let _ = self.server_to_host.send(ServerToMain::ServerDllStarted);
        if let Some(start) = self.pending_start_map.take() {
            self.apply_gamelib_start_map(start);
        }
        true
    }

    pub(crate) fn apply_gamelib_start_map(&mut self, start: crate::server_thread::MapStart) {
        let crate::server_thread::MapStart {
            world,
            seed,
            max_players,
        } = start;
        if self.engine.dll.is_none() {
            log::error!("[host] StartMap '{world}': server DLL not loaded");
            return;
        }
        let restart_listener =
            self.engine.network.is_listening() && self.engine.max_players() != max_players;
        if restart_listener {
            self.disconnect_udp_players();
        }
        self.engine.network.cancel_local();
        // Activation reconnects the local client with sequence 1. Retire its
        // old play gate and ACK cursor before the new world can stream.
        if let Some(slot) = self.engine.players.local_slot() {
            self.on_player_left(slot);
            drop(self.loopback.receive_client_packets());
            drop(self.loopback.receive_server_packets());
        }
        self.engine
            .configure_player_slots(max_players, crate::cvar::RESERVE_LOCAL_PLAYER);
        self.map_started = true;
        // Same DLL identity, new map: drop queued events from the old world
        // so none of them reach the new one. Topic registrations and the
        // drain callback are DLL-owned and survive. Game-published inspector
        // facts are world state too — stale facts must not survive the map.
        self.signal_bus.reset_map();
        self.inspect_share.clear_game_facts();
        // New map, fresh visibility tables: the gamelib re-declares zones in
        // `server_start_map` before any pawn joins.
        self.engine.rep.visibility.reset();
        let dll = self
            .engine
            .dll
            .as_ref()
            .expect("DLL checked before map setup");
        unsafe {
            dll.start_map(&world, seed);
        }
        if restart_listener && self.engine.enabled && !self.engine.network.is_listening() {
            self.apply_set_server_enabled(true);
        }
        self.engine.lan_map = world;
        // The server world exists now — inspector publishes may answer.
        self.inspect_world_ready = true;
    }

    /// Apply enable/disable on this thread's engine (listen / dedicated):
    /// enable flag, auto-listen, LAN advertise/teardown.
    pub fn apply_set_server_enabled(&mut self, on: bool) {
        if !on && self.engine.network.is_listening() {
            self.disconnect_udp_players();
        }
        self.engine.set_enabled(on);
        if !on {
            self.engine.slots_play.clear();
        }
        if on {
            if !self.engine.network.is_listening() {
                if !self.public_net_enabled() {
                    // Loopback-only listen (net_lan_advertise 0): local
                    // clients are served over the in-process loopback
                    // channel, so no UDP socket is bound and LAN discovery
                    // stays off by design. A remote `connect` fails with the
                    // client's connect-challenge timeout, not a hang.
                    log::info!(
                        "[net] loopback-only listen: net_lan_advertise 0 (no public socket, no LAN advertise)"
                    );
                } else if let Err(e) = self.start_udp_listener() {
                    log::error!("[net] auto-listen failed: {e}");
                }
            }
        } else {
            self.engine.lan_map.clear();
        }
        self.enabled_flag
            .store(self.engine.enabled, Ordering::Relaxed);
    }

    fn start_udp_listener(&mut self) -> Result<(), String> {
        let port = self.cvar.get_f32_or("sv_port", net::DEFAULT_PORT as f32) as u16;
        let addr = (std::net::Ipv4Addr::UNSPECIFIED, port).into();
        let (access, public_ip) = if self.cvar.get_bool_or("sv_lan", true) {
            (UdpAccess::Lan, None)
        } else {
            let public_ip = self
                .cvar
                .with_string("sv_public_ip", |value| {
                    let value = value.trim();
                    if value.is_empty() {
                        Ok(None)
                    } else {
                        value
                            .parse()
                            .map(Some)
                            .map_err(|e| format!("invalid sv_public_ip '{value}': {e}"))
                    }
                })
                .unwrap_or(Ok(None))?;
            (UdpAccess::Wan, public_ip)
        };
        let key = connect_auth::load_or_create_private_key(&self.gamedir)?;
        self.engine.network.listen(addr, key, access, public_ip)
    }

    /// Real-time half of one server frame slot: loopback drain → net →
    /// inspector publish. The frame loop runs this once per wall-clock slot
    /// regardless of the simulation scale, so
    /// networking and inspector/management stay responsive while the
    /// simulation runs slower, faster, or not at all (paused).
    pub fn tick_realtime(&mut self, dt: f32) {
        {
            let _z = deerpunk_engine_renderer::gamelib_profile::zone_scope("server.net");
            self.drain_loopback_client_packets();
            self.tick_net_server(dt);
        }
        // Publish server-world inspector snapshots when the main-thread poll
        // asked for them (same per-tick cadence the old poll had).
        {
            let _z = deerpunk_engine_renderer::gamelib_profile::zone_scope("server.inspector");
            self.pump_server_inspector();
        }
        self.enabled_flag
            .store(self.engine.enabled, Ordering::Relaxed);
    }

    /// Simulation half of one fixed server step: enabled gate → gamelib DLL →
    /// schedule → sim. `dt` is a fixed tick or the scaled elapsed time
    /// when uncapped. On success drain signals, then call [`Self::finish_sim_step`].
    ///
    /// The signal drain phase deliberately does NOT run inside this method:
    /// the caller invokes the copied drain `fn()` between completed `ctx`
    /// borrows, so the DLL re-entering through its stored facade pointer
    /// cannot alias a live Rust `&mut` reference.
    ///
    /// Stages are puffin zones under the per-frame `server.frame` root opened
    /// by the frame loop ([`crate::server_frame`]): nested closes stay in the
    /// thread-local profiler stream, so the long phases here do not take the
    /// global profiler lock — only the per-frame root merges. `server.world`
    /// groups the whole world step (game systems + engine systems). The
    /// schedule keeps its `system_profiler::scope("gamelib.schedule")` (same
    /// name as ever): it feeds the host-collector systems rows the inspector
    /// serves, on top of being a puffin zone.
    pub fn tick_sim_step(&mut self, dt: f32) -> bool {
        if !self.engine.enabled {
            return false;
        }
        self.engine.sim_time_secs += dt as f64;
        self.sync_physics_units();
        // Bank per-tick sim-time credit before the gamelib consumes timed
        // usercmds (bounded burst, see `USERCMD_MAX_BURST_SECS`).
        self.engine.players.replenish_cmd_budget(dt);
        {
            let _z = deerpunk_engine_renderer::gamelib_profile::zone_scope("server.gamelib");
            if let Some(dll) = self.engine.dll.as_ref() {
                unsafe {
                    dll.frame(dt);
                }
            }
        }
        {
            let _z = deerpunk_engine_renderer::gamelib_profile::zone_scope("server.world");
            let _g = system_profiler::scope("gamelib.schedule");
            self.gamelib_schedule.run(dt);
            let _ = self.engine.frame(dt);
        }
        // `phys_speeds` feed: publish only while the cvar is on — the body
        // walk + top-N sort is cheap, but nobody reads it otherwise.
        if self.cvar.get_f32_or("phys_speeds", 0.0) != 0.0 {
            self.phys_stats
                .publish(self.engine.physics.stats_snapshot());
        }
        // `r_phys_debug` server snapshot (bit 1): the client world has no
        // props, so the sim thread builds the real collider wireframe from
        // the server world/backend and publishes it for the local host.
        // Cull around the local pawn's authoritative position (not the client
        // camera: a freecam would move the snapshot with a view the server
        // does not own). Publish only while the cvar is on; clear once when
        // it turns off, and publish an empty snapshot when the pawn is absent.
        // Client-only: the snapshot feeds the local host's collider wireframe.
        #[cfg(feature = "client")]
        {
            let on = self.cvar.get_usize_or("r_phys_debug", 0)
                & deerpunk_engine_client::phys_debug::SHOW_PROPS
                != 0;
            if on {
                match self.local_pawn_position() {
                    Some(origin) => {
                        let dist = self.cvar.get_f32_or(
                            "r_phys_debug_dist",
                            deerpunk_engine_client::phys_debug::SHOW_DIST_DEFAULT,
                        );
                        let mut draw = deerpunk_engine_renderer::DebugDraw::new();
                        deerpunk_engine_client::phys_debug::build_server_lines(
                            &self.engine.world,
                            &*self.engine.physics,
                            origin,
                            dist,
                            &mut draw,
                        );
                        self.phys_debug.publish(&draw.primitives);
                    }
                    None => self.phys_debug.publish(&[]),
                }
                self.phys_debug_was_on = true;
            } else if self.phys_debug_was_on {
                self.phys_debug.publish(&[]);
                self.phys_debug_was_on = false;
            }
        }
        true
    }

    /// Authoritative world position of the local player's pawn, read on the
    /// sim thread from its replicated `TransformComponent`. `None` before the
    /// pawn spawns or when no local slot is in play. The camera is a client
    /// concept the sim thread does not own, so the debug snapshot anchors here.
    fn local_pawn_position(&self) -> Option<[f32; 3]> {
        let entity = self
            .engine
            .players
            .local_slot()
            .and_then(|slot| self.engine.players.get(slot))
            .and_then(|p| p.entity)?;
        match read_field(&self.engine.world, entity, PropertyId::TRANSFORM_POSITION) {
            Some(FieldValue::Vec3(pos)) => Some(pos),
            _ => None,
        }
    }

    /// Per-tick physics tuning from cvars, read every tick so console
    /// changes apply live (the backend writes only what changed). Floors
    /// guard the values Rapier cannot survive: length_unit 0 zeroes the
    /// solver epsilons, zero solver iterations would skip the solver
    /// entirely. Contact/penetration tuning (jelly-sink report): the three
    /// length-scaled tolerances use the 0 sentinel = Rapier's normalized
    /// default; springs guard the zeros Rapier's softness math divides by.
    fn sync_physics_units(&mut self) {
        let skin = self.cvar.get_f32_or("ph_capsule_skin", 0.5);
        self.engine.physics.set_capsule_skin(skin);
        self.engine.physics.set_units(PhysicsUnits {
            gravity: self.cvar.get_f32_or("ph_gravity", 9.0),
            length_unit: self.cvar.get_f32_or("ph_length_unit", 1.0).max(0.001),
            solver_iterations: self.cvar.get_f32_or("ph_solver_iterations", 2.0).max(1.0) as usize,
            sleep_threshold: self.cvar.get_f32_or("ph_sleep_threshold", 0.2),
            stabilization_iterations: self
                .cvar
                .get_f32_or("ph_stabilization_iterations", 1.0)
                .max(1.0) as usize,
            contact_natural_frequency: self
                .cvar
                .get_f32_or("ph_contact_frequency", 30.0)
                .max(0.001),
            contact_damping_ratio: self.cvar.get_f32_or("ph_contact_damping", 10.0).max(0.001),
            static_contact_natural_frequency: self
                .cvar
                .get_f32_or("ph_static_contact_frequency", 60.0)
                .max(0.001),
            static_contact_damping_ratio: self
                .cvar
                .get_f32_or("ph_static_contact_damping", 10.0)
                .max(0.001),
            allowed_linear_error: self
                .cvar
                .get_f32_or("ph_allowed_linear_error", 0.0)
                .max(0.0),
            max_penetration_correction_speed: self
                .cvar
                .get_f32_or("ph_max_penetration_correction_speed", 0.0)
                .max(0.0),
            prediction_distance: self.cvar.get_f32_or("ph_prediction_distance", 0.0).max(0.0),
        });
    }

    /// Opens the signal drain phase (after the sim, before replication) and
    /// hands back the copied drain callback, or `None` when the phase is
    /// skipped: server disabled, empty FIFO, or no callback registered. The
    /// callback pulls through `v1:signal:pull` until the queue is empty or
    /// the per-phase budget is spent; whatever remains stays queued for the
    /// next tick. Pulls outside this window are rejected (`OutsidePhase`).
    ///
    /// The caller must invoke the returned `fn()` with no live borrow into
    /// the facade and then call [`Self::signal_phase_end`].
    pub fn signal_phase_begin(&mut self) -> Option<extern "C" fn()> {
        if !self.engine.enabled || !self.signal_bus.has_pending() {
            return None;
        }
        let drain = self.signal_bus.registered_drain()?;
        self.signal_bus.phase_begin();
        Some(drain)
    }

    /// Closes the signal drain phase: warns (throttled) when the per-phase
    /// budget stopped delivery with data still queued, then clears the
    /// phase-active gate (and any leftover loan, per the bus contract).
    pub fn signal_phase_end(&mut self) {
        if self.signal_bus.has_pending() && self.warn_throttled() {
            log::warn!(
                "[signal] drain budget reached, {} record(s) / {} byte(s) still queued",
                self.signal_bus.pending_records(),
                self.signal_bus.pending_bytes()
            );
        }
        self.signal_bus.phase_end();
    }

    /// Capture each consumed sequence at its own simulation boundary, even
    /// when several steps share a single outbound snapshot.
    pub(crate) fn finish_sim_step(&mut self) {
        let engine = &mut self.engine;
        engine.sim_tick = engine.sim_tick.wrapping_add(1);
        engine
            .players
            .capture_usercmd_acks(engine.sim_tick, |entity| {
                match read_field(&engine.world, entity, PropertyId::TRANSFORM_POSITION) {
                    Some(FieldValue::Vec3(pos)) => Some(pos),
                    _ => None,
                }
            });
    }

    /// Once after the last step: AOI packets → delivery → cumulative ACKs.
    pub fn tick_replicate(&mut self) {
        let aoi_radius = self.aoi_radius();
        let out = self.engine.replication_packets_aoi(aoi_radius);
        // Play gate: a connected-but-not-play slot receives nothing here (its
        // world state comes exclusively from the join bundle). Per-slot output
        // is already staged only for play slots; broadcast packets (dormant
        // binds, destroys) are re-split per play slot so they cannot reach a
        // slot still inside join init.
        let ready: Vec<u32> = self
            .engine
            .players
            .list()
            .iter()
            .map(|p| p.slot)
            .filter(|&slot| self.engine.slots_play.is_ready(slot))
            .collect();
        for slot in &ready {
            self.deliver_s2c_to_slot(*slot, &out.broadcast);
        }
        for (slot, packets) in out.per_slot {
            if self.engine.slots_play.is_ready(slot) {
                self.deliver_s2c_to_slot(slot, &packets);
            }
        }
        self.deliver_usercmd_acks();
        self.flush_blob_s2c();
    }

    /// Paced per-slot blob emission, strictly AFTER snapshots and acks so a
    /// busy blob backlog can never delay them. No allocations while every
    /// queue is idle.
    fn flush_blob_s2c(&mut self) {
        if self.engine.blob_out.is_empty() {
            return;
        }
        let now = std::time::Instant::now();
        let slots: Vec<u32> = self
            .engine
            .blob_out
            .iter()
            .filter(|(_, s)| !s.is_empty())
            .map(|(slot, _)| *slot)
            .collect();
        for slot in slots {
            let Some(sender) = self.engine.blob_out.get_mut(&slot) else {
                continue;
            };
            let packets = sender.take_packets(now);
            if !packets.is_empty() {
                self.deliver_s2c_to_slot(slot, &packets);
            }
        }
    }

    /// AOI radius (`sv_aoi_radius`); `<= 0` disables distance gating.
    fn aoi_radius(&self) -> f32 {
        self.cvar.get_f32_or("sv_aoi_radius", 64.0)
    }

    /// Public server visibility (`net_lan_advertise`). Read when the server
    /// enables, so flipping the cvar needs `net_disconnect` + `listen` (or a
    /// restart) to take effect.
    fn public_net_enabled(&self) -> bool {
        self.cvar.get_bool_or("net_lan_advertise", false)
    }

    /// Overload warning shared by the tick scheduler's checks (5s throttle,
    /// old server-thread loop behavior).
    pub fn warn_throttled(&mut self) -> bool {
        let now = Instant::now();
        let should = match self.last_overload_warn {
            None => true,
            Some(t) => now.duration_since(t).as_secs_f64() >= 5.0,
        };
        if should {
            self.last_overload_warn = Some(now);
        }
        should
    }

    /// Persist nothing (configs live on the main Host); tear the DLL down.
    pub fn shutdown(&mut self) {
        // Kill the bus first: the drain callback must never fire into a DLL
        // that is being torn down, and queued events die with it. A pull
        // attempted from inside `dll.shutdown` reports `OutsidePhase`.
        self.signal_bus.reset_dll();
        if let Some(dll) = self.engine.dll.as_ref() {
            unsafe {
                dll.shutdown();
            }
        }
        self.engine.dll = None;
        self.engine.set_enabled(false);
        self.enabled_flag.store(false, Ordering::Relaxed);
        self.engine.shutdown();
    }
}

// ── Net + loopback ───────────────────────────────────────────

impl ServerThreadCtx {
    /// GS-style: one match for every CLC the server accepts.
    fn parse_client_message(&mut self, slot: u32, packet: &[u8]) {
        crate::net_packet_log::log_clc_in(&self.cvar, slot, packet);
        let Some(&cmd) = packet.first() else {
            return;
        };
        let Some(clc) = CLC::from_u8(cmd) else {
            log::warn!("[sv] unknown CLC cmd={cmd} from slot={slot}");
            return;
        };
        match clc {
            CLC::Nop => {}
            CLC::Bad => log::warn!("[sv] CLC::Bad from slot={slot}"),
            CLC::UserCmd => {
                let engine = &mut self.engine;
                if engine.enabled && !engine.slots_play.accepts_usercmd(slot) {
                    return;
                }
                let payload = &packet[1..];
                // The batch validates the whole packet; per-cmd routing keeps
                // the legacy latest-value path for zero-duration cmds and the
                // per-slot dedup queue for timed ones. A timed cmd never
                // downgrades to the legacy slot, and a legacy cmd never
                // enters the queue.
                let Some(cmds) = UserCmd::decode_batch(payload) else {
                    log::warn!("[sv] bad UserCmd len={} from slot={slot}", payload.len());
                    return;
                };
                for ucmd in cmds {
                    if !ucmd.is_timed() {
                        engine.players.set_usercmd(slot, ucmd);
                    } else {
                        engine.players.push_timed_usercmd(slot, ucmd);
                    }
                }
            }
            CLC::ClientCommand => {
                let engine = &mut self.engine;
                if engine.enabled && !engine.slots_play.accepts_usercmd(slot) {
                    return;
                }
                let payload = &packet[1..];
                let Some(line) =
                    deerpunk_engine_common::network::decode_client_command_payload(payload)
                else {
                    log::warn!("[sv] bad ClientCommand from slot={slot}");
                    return;
                };
                if !line.is_empty() {
                    engine
                        .pending_client_commands
                        .push_back((slot, line.to_owned()));
                }
            }
            CLC::Voice => {
                let engine = &mut self.engine;
                if engine.enabled && !engine.slots_play.accepts_usercmd(slot) {
                    return;
                }
                let Some((sequence, opus)) =
                    deerpunk_engine_common::network::decode_clc_voice_body(&packet[1..])
                else {
                    // Malformed voice is dropped silently: it is unreliable
                    // and the sender has no retransmit path.
                    return;
                };
                const MAX_VOICE_INCOMING: usize = 32;
                if engine.voice_incoming.len() >= MAX_VOICE_INCOMING {
                    engine.voice_incoming.pop_front();
                }
                engine
                    .voice_incoming
                    .push_back((slot, sequence, opus.to_vec()));
            }
            CLC::BlobChunk => {
                let engine = &mut self.engine;
                if engine.enabled && !engine.slots_play.accepts_usercmd(slot) {
                    return;
                }
                let Some((id, index, total, total_len, payload)) =
                    deerpunk_engine_common::network::blob::decode_blob_chunk_body(&packet[1..])
                else {
                    log::warn!("[sv] bad CLC::BlobChunk from slot={slot}");
                    return;
                };
                let now = std::time::Instant::now();
                let asm = engine
                    .blob_asm
                    .entry(slot)
                    .or_insert_with(deerpunk_engine_common::network::blob::BlobAssembler::new);
                match asm.feed(now, id, index, total, total_len, payload) {
                    Some(deerpunk_engine_common::network::blob::BlobFeed::Completed(blob)) => {
                        engine.blob_ready.push(slot, id, blob);
                    }
                    Some(_) => {}
                    None => log::warn!("[sv] blob chunk rejected slot={slot} id={id}"),
                }
            }
        }
    }

    fn drain_loopback_client_packets(&mut self) {
        for packet in self.loopback.receive_client_packets() {
            if let Some(body) =
                packet.strip_prefix(&[deerpunk_engine_server::server_net::AUTH_FRAME])
            {
                self.engine.network.local_proof(body);
            } else if let Some(slot) = self.engine.players.local_slot() {
                self.parse_client_message(slot, &packet);
            }
        }
    }

    /// Server-side net console commands; client commands stay in the queue.
    fn drain_pending_net_cmds(&mut self) {
        for cmd in crate::net_console::take_server_pending() {
            match cmd {
                crate::net_console::PendingNetCmd::Listen(port_opt) => {
                    let port = port_opt.unwrap_or_else(|| {
                        self.cvar.get_f32_or("sv_port", net::DEFAULT_PORT as f32) as u16
                    });
                    self.cvar.set_or_create("sv_port", &port.to_string());
                    self.apply_set_server_enabled(true);
                }
                crate::net_console::PendingNetCmd::NetDisconnect => {
                    self.disconnect_all_server_net();
                    self.engine.slots_play.clear();
                    println!("[net] net_disconnect (server)");
                }
                _ => unreachable!("only server commands were taken"),
            }
        }
    }

    fn disconnect_all_server_net(&mut self) {
        self.detach_all_players_for_disable();
        self.engine.network.disconnect();
        self.enabled_flag
            .store(self.engine.enabled, Ordering::Relaxed);
    }

    /// Keep the verified identity readable through the last gamelib callback.
    pub(crate) fn on_player_left(&mut self, slot: u32) {
        if self.engine.players.get(slot).is_none() {
            return;
        }
        if let Some(dll) = &self.engine.dll {
            unsafe {
                dll.player_disconnected(slot);
            }
        }
        self.engine.on_udp_player_disconnected(slot);
    }

    /// Explicit host disable (`ServerThreadCmd::SetEnabled(false)` —
    /// `net_disconnect`, loopback stop): every attached slot leaves for real
    /// and the gamelib is told once, while the world is still enabled.
    /// Deliberately NOT part of [`Self::apply_set_server_enabled`]: game map
    /// transitions call that synchronously over MethodDB and retain the local player.
    /// Idempotent — loopback stop sends the disable twice; the second pass
    /// finds no attached slots and notifies nothing.
    pub fn detach_all_players_for_disable(&mut self) {
        self.engine.network.cancel_local();
        for slot in self.engine.players.slots() {
            self.on_player_left(slot);
        }
    }

    fn drain_udp_disconnects(&mut self) {
        for slot in std::mem::take(&mut self.engine.network.pending_player_disconnect) {
            self.on_player_left(slot);
        }
    }

    fn disconnect_udp_players(&mut self) {
        self.engine.network.disconnect();
        self.drain_udp_disconnects();
    }

    /// Server simulation net tick: listen socket + LAN + C2S.
    pub fn tick_net_server(&mut self, dt: f32) {
        crate::particles_net::drain_pending_sv_emits(self);
        self.drain_pending_net_cmds();
        let duration = std::time::Duration::from_secs_f32(dt.max(0.0));
        let lan_reply = self
            .engine
            .network
            .listen_port()
            .map(|port| self.lan_advertise_state(port));
        let c2s = self.engine.network.poll(duration, lan_reply.as_ref());

        // A freed slot can be reused in the same poll.
        self.drain_udp_disconnects();
        // Deliver the old connection's last packets before any slot handoff.
        for (slot, packet) in c2s {
            self.parse_client_message(slot, &packet);
        }
        let mut joined = Vec::new();
        while let Some(join) = self.engine.network.next_admission(&self.engine.players) {
            self.on_player_left(join.slot);
            joined.push(join.slot);
            self.engine.network.attach(&mut self.engine.players, join);
        }
        if std::mem::take(&mut self.engine.network.local_auth_failed) {
            log::warn!("[net] local authentication rejected");
            self.loopback
                .send_server_packet(vec![deerpunk_engine_server::server_net::AUTH_FRAME]);
        }
        self.finish_client_join(&joined);
    }

    fn lan_advertise_state(&self, port: u16) -> lan::LanAdvertiseState {
        let hostname = self
            .cvar
            .get_string("hostname")
            .unwrap_or_else(|| "My Server".into());
        let map = if self.engine.lan_map.is_empty() {
            "?".into()
        } else {
            self.engine.lan_map.clone()
        };
        let players = self.engine.players.list().len().min(255) as u8;
        lan::LanAdvertiseState {
            hostname,
            map,
            port,
            players,
            max_players: self.engine.max_players() as u8,
        }
    }
}

// ── S2C delivery + join ──────────────────────────────────────

impl ServerThreadCtx {
    fn local_client_in_play(&self) -> bool {
        let Some(slot) = self.engine.players.local_slot() else {
            return false;
        };
        self.engine.slots_play.accepts_usercmd(slot)
    }

    /// S2C to one slot: UDP or in-process Channel.
    fn deliver_s2c_to_slot(&mut self, slot: u32, packets: &[Vec<u8>]) {
        if packets.is_empty() {
            return;
        }
        let is_local = self
            .engine
            .players
            .get(slot)
            .map(|p| p.local)
            .unwrap_or(false);
        let via = if is_local {
            format!("s2c slot={slot} local")
        } else {
            format!("s2c slot={slot} udp")
        };
        for p in packets {
            crate::net_packet_log::log_s2c_out(&self.cvar, &via, p);
        }
        if is_local {
            for p in packets {
                self.loopback.send_server_packet(p.clone());
            }
        } else {
            self.engine.network.send_s2c_to_slot(slot, packets);
        }
    }

    /// Play-phase replication to all clients in play (UDP + local channel).
    pub(crate) fn deliver_s2c_broadcast(&mut self, packets: &[Vec<u8>]) {
        if packets.is_empty() {
            return;
        }
        for p in packets {
            crate::net_packet_log::log_s2c_out(&self.cvar, "s2c broadcast", p);
        }
        self.engine.network.broadcast_s2c(packets);
        if self.local_client_in_play() {
            for p in packets {
                self.loopback.send_server_packet(p.clone());
            }
        }
    }

    fn deliver_usercmd_acks(&mut self) {
        let tick = self.engine.sim_tick;
        for slot in self.engine.players.slots() {
            let Some(p) = self.engine.players.get_mut(slot) else {
                continue;
            };
            let packet = if let Some(seq) = p.cmd_pending_ack {
                let Some(rpc) = p.take_timed_ack() else {
                    continue;
                };
                rpc.encode_packet_with_payload(p.take_ack_payload(seq).unwrap_or_default())
                    .expect("timed ACK has a position and a size-checked payload")
            } else {
                let seq = p.usercmd.sequence;
                if seq <= p.cmd_ack_sent {
                    continue;
                }
                p.cmd_ack_sent = seq;
                UserCmdAckRpc {
                    ack_sequence: seq,
                    server_tick: tick,
                    position: None,
                }
                .encode_packet()
            };
            self.deliver_s2c_to_slot(slot, &[packet]);
        }
    }

    /// `player_connected` + catchup + join init (UDP remote or in-process).
    pub(crate) fn finish_client_join(&mut self, slots: &[u32]) {
        if slots.is_empty() {
            return;
        }
        if !self.engine.enabled {
            return;
        }
        for &slot in slots {
            if let Some(ref dll) = self.engine.dll {
                unsafe {
                    dll.player_connected(slot);
                }
            }
        }
        for &slot in slots {
            self.send_join_init(slot);
        }
        // Catch-up tick after join init, routed through AOI like the per-tick
        // path (new bindings since snapshot go out gated).
        let aoi_radius = self.aoi_radius();
        let out = self.engine.replication_packets_aoi(aoi_radius);
        if !out.broadcast.is_empty() {
            self.deliver_s2c_broadcast(&out.broadcast);
        }
        for (slot, packets) in out.per_slot {
            self.deliver_s2c_to_slot(slot, &packets);
        }
    }

    /// Join init bundle for one slot (then play via `InitDone`).
    fn send_join_init(&mut self, slot: u32) {
        let fields = self.engine.rep.field_table_packet().to_vec();
        self.deliver_s2c_to_slot(slot, &[fields]);
        let engine = &mut self.engine;
        let defs = engine
            .rep
            .prefab_definition_packets(&self.gamedir, &engine.world);
        let def_count = defs.len();
        self.deliver_s2c_to_slot(slot, &defs);
        if let Some(ref dll) = self.engine.dll {
            unsafe {
                dll.join_init(slot, 0);
            }
        }
        // Phase 1 (gamelib) may send its join-time state sync (game-defined
        // user messages) BEFORE the entity snapshot: streamed entities must
        // spawn into the state the gamelib considers current.
        if let Some(ref dll) = self.engine.dll {
            unsafe {
                dll.join_init(slot, 1);
            }
        }
        // Join callbacks may assign a pawn or select its starting PVS.
        let engine = &mut self.engine;
        let pawn = engine.players.get(slot).and_then(|p| p.entity);
        engine.rep.visibility.set_pawn(slot, pawn);
        let snap = engine.rep.snapshot_for_slot(&engine.world, slot);
        let snap_count = snap.len();
        self.deliver_s2c_to_slot(slot, &snap);
        self.deliver_s2c_to_slot(slot, &[vec![SVC::InitDone as u8]]);
        self.engine.slots_play.mark_ready(slot);
        log::info!(
            "[net] init slot={slot}: {def_count} prefab defs, {snap_count} snap pkts → InitDone"
        );
    }

    /// Local listen client joins the running server (channel hop from main).
    pub fn connect_local(&mut self, name: String) {
        if let Some(slot) = self.engine.players.local_slot() {
            self.on_player_left(slot);
        }
        match self.engine.network.begin_local(name) {
            Ok(packet) => self.loopback.send_server_packet(packet),
            Err(e) => {
                log::warn!("[net] cannot start local authentication: {e}");
                self.engine.network.local_auth_failed = true;
            }
        }
    }

    /// Send a registered UserMessage (`slot = None` → broadcast remotes).
    pub fn um_send(&mut self, name: &str, data: &[u8], slot: Option<u32>) -> Result<(), String> {
        let Some(msg_id) = self.um.id_of(name) else {
            return Err(format!("user message '{name}' not registered"));
        };
        let mut scratch = std::mem::take(&mut self.um_packet_scratch);
        write_packet(msg_id, data, &mut scratch);
        let packets = std::slice::from_ref(&scratch);
        match slot {
            None => self.deliver_s2c_broadcast(packets),
            Some(s) => self.deliver_s2c_to_slot(s, packets),
        }
        self.um_packet_scratch = scratch;
        Ok(())
    }
}

// ── Sound + particles ────────────────────────────────────────

impl ServerThreadCtx {
    pub fn alloc_sound_id(&mut self) -> u32 {
        let id = self.engine.next_sound_id;
        self.engine.next_sound_id = self.engine.next_sound_id.wrapping_add(1);
        if self.engine.next_sound_id == 0 {
            self.engine.next_sound_id = 1;
        }
        id
    }

    pub fn queue_sound_packet(&mut self, packet: Vec<u8>) {
        self.loopback.send_server_packet(packet);
    }

    /// Emit a particle burst from the server to all play-phase clients.
    pub fn particles_emit(
        &mut self,
        effect: &str,
        pos: [f32; 3],
        vel: [f32; 3],
        payload: &deerpunk_engine_particles::SpawnPayload,
    ) {
        let rpc = crate::particles_net::ParticlesEmitRpc {
            effect: effect.to_string(),
            pos,
            vel,
            payload: payload.clone(),
        };
        self.deliver_s2c_broadcast(&[rpc.to_packet()]);
    }
}

// ── Inspector publisher ──────────────────────────────────────

impl ServerThreadCtx {
    /// Build server-side inspector snapshots the main-thread poll asked for.
    /// Reply JSON shapes are identical to the old synchronous server path,
    /// plus `revision`/`full`/`added`/`updated`/`removed` for delta-capable
    /// collections and `parent`/`rev` on entity rows. `signals` is a fresh
    /// full snapshot per request (no delta history — the cumulative topic
    /// counters move every flowing tick).
    fn pump_server_inspector(&mut self) {
        if !self.inspect_world_ready {
            // No map yet: never publish, so deferred requests hit the 2s cap
            // with an error instead of instant empty snapshots.
            return;
        }
        if let Some(since) = self.inspect_share.take_entities_request() {
            let world = &self.engine.world;
            let time = self.engine.sim_time_secs as f32;
            let entities: Vec<serde_json::Value> = world
                .inspect_entities()
                .into_iter()
                .map(|e| {
                    let mut row = serde_json::json!({
                        "index": e.id,
                        "name": crate::inspector::entity_display_name(world, e.id, &e.name),
                        "parent": world
                            .get_parent(e.id)
                            .map(|p| serde_json::json!(p))
                            .unwrap_or(serde_json::Value::Null),
                        "rev": world.entity_rev(e.id),
                    });
                    let obj = row.as_object_mut().expect("entity row object");
                    if let Some(prefab_id) = crate::inspector::entity_prefab_id(world, e.id) {
                        obj.insert("prefabId".into(), serde_json::json!(prefab_id));
                    }
                    if let Some(position) = crate::inspector::entity_position(world, e.id) {
                        obj.insert("position".into(), serde_json::json!(position));
                    }
                    row
                })
                .collect();
            let value = serde_json::json!({
                "time": time,
                "count": entities.len(),
                "entities": entities,
            });
            self.entities_delta.publish(&value, "entities");
            // Diffed reply for this request's `since` (full when since == 0
            // or the ring no longer holds it, empty delta when unchanged).
            let reply = match self.entities_delta.list_reply(since, &value, "entities") {
                crate::inspector::ListReply::Full(v)
                | crate::inspector::ListReply::Unchanged(v)
                | crate::inspector::ListReply::Delta(v) => v,
            };
            self.inspect_share.publish_entities(value);
            self.inspect_share.publish_entities_list(reply);
        }
        if let Some(since) = self.inspect_share.take_players_request() {
            let value = self.players_value();
            self.players_delta.publish(&value, "players");
            let reply = match self.players_delta.list_reply(since, &value, "players") {
                crate::inspector::ListReply::Full(v)
                | crate::inspector::ListReply::Unchanged(v)
                | crate::inspector::ListReply::Delta(v) => v,
            };
            self.inspect_share.publish_players(value);
            self.inspect_share.publish_players_list(reply);
        }
        if self.inspect_share.take_signals_request() {
            // Fresh full snapshot per request (no delta ring): topic counters
            // are cumulative and move every flowing tick, so `since` diffs
            // would never go quiet. Observer-only read; the bus's per-event
            // path is untouched.
            let snap = self.signal_bus.snapshot();
            let value = crate::inspector::signals_value(&snap, self.engine.sim_time_secs as f32);
            self.inspect_share.publish_signals_list(value);
        }
        if let Some((seq, entity)) = self.inspect_share.take_pending_detail() {
            let world = &self.engine.world;
            let value = match world.inspect_entity(entity) {
                None => serde_json::json!({ "_error": "entity not found" }),
                Some(ent) => {
                    // Every component on the entity; unregistered ones surface
                    // as `_unregistered`.
                    let components: Vec<serde_json::Value> = world
                        .inspect_entity_all_components(ent.id)
                        .iter()
                        .map(|slug| {
                            serde_json::to_value(crate::inspector::component_snapshot(
                                world, ent.id, slug,
                            ))
                            .unwrap_or(serde_json::Value::Null)
                        })
                        .collect();
                    serde_json::json!({
                        "index": ent.id,
                        "name": ent.name,
                        "rev": world.entity_rev(ent.id),
                        "components": components,
                    })
                }
            };
            self.inspect_share.publish_detail(seq, value);
        }
        // `memlist` feed: engine heap + server world + game-dll stats, at most
        // once per second of wall time (unconditional — no request flag).
        if self.inspect_share.mem_publish_due(Instant::now()) {
            let ecs = self.engine.world.memory_usage();
            let game = self.gamelib_heap_stats();
            let value = serde_json::json!({
                "ecs": {
                    "bytes": ecs.bytes,
                    "entities": ecs.entities,
                    "components": ecs.components,
                },
                "game": game.map(|g| serde_json::json!({
                    "live_bytes": g.live_bytes,
                    "peak_bytes": g.peak_bytes,
                    "allocs": g.allocs,
                })),
            });
            self.inspect_share.publish_mem(value);
        }
    }

    /// Publish one server performance window for the `facts` `server` entity
    /// (`perf` component). Called by the frame loop when a window closes.
    pub(crate) fn publish_perf(&self, report: crate::server_frame::PerfReport) {
        self.inspect_share.publish_perf(serde_json::json!({
            "tickrate": report.tickrate,
            "tps": report.tps,
            "ticks_total": report.ticks_total,
            "tick_ms_last": report.tick_ms_last,
            "tick_ms_avg": report.tick_ms_avg,
            "tick_ms_max": report.tick_ms_max,
            "skipped_ticks": report.skipped_ticks,
        }));
    }

    /// Players snapshot (`players.list` shape; `client` was always `false` on
    /// the sim thread — kept that way).
    fn players_value(&self) -> serde_json::Value {
        use serde_json::json;
        let remote_addrs: std::collections::HashMap<u32, String> = self
            .engine
            .network
            .remote_slot_debug()
            .into_iter()
            .collect();
        let players: Vec<serde_json::Value> = self
            .engine
            .players
            .list()
            .iter()
            .map(|p| {
                let net_id = p
                    .entity
                    .and_then(|e| self.engine.rep.net_id_of(&self.engine.world, e));
                json!({
                    "index": p.slot,
                    "name": p.name,
                    "local": p.local,
                    "entity": p.entity,
                    "netId": net_id,
                    "parent": p
                        .entity
                        .and_then(|e| self.engine.world.get_parent(e))
                        .map(|parent| json!(parent))
                        .unwrap_or(serde_json::Value::Null),
                    "rev": p
                        .entity
                        .map(|e| self.engine.world.entity_rev(e))
                        .unwrap_or(0),
                    "addr": remote_addrs.get(&p.slot).cloned().unwrap_or_else(|| {
                        if p.local { "local".into() } else { "?".into() }
                    }),
                })
            })
            .collect();
        json!({
            "time": self.engine.sim_time_secs as f32,
            "count": players.len(),
            "players": players,
            "role": self.engine.network.hud_stats().role,
            "hosting": self.engine.network.is_listening(),
            "client": false,
        })
    }
}

// ── Server world helpers ─────────────────────────────────────

impl ServerThreadCtx {
    pub fn clear_server_world(&mut self) {
        self.engine.rep.visibility.reset();
        // Connections survive map changes, but their AOI anchors belong to the old world.
        for slot in self.engine.players.slots() {
            if let Some(player) = self.engine.players.get_mut(slot) {
                player.entity = None;
            }
        }
        let world = &mut self.engine.world;
        world.clear_deferred_destroy();
        let ids: Vec<u64> = world.inspect_entities().into_iter().map(|e| e.id).collect();
        log::info!("[world] clear — destroying {} entities", ids.len());
        for id in ids {
            world.destroy(id);
        }
        world.simulate(0.0);
        log::debug!("[world] clear done");
    }

    pub fn world_get_component_ptr(&mut self, entity: u64, comp: u64) -> *mut c_void {
        let ptr = self.engine.world.get_raw(entity, comp);
        if ptr.is_null() {
            std::ptr::null_mut()
        } else {
            ptr as *mut std::ffi::c_void
        }
    }

    pub fn world_set_component_raw(
        &mut self,
        entity: u64,
        comp: u64,
        data: *const std::ffi::c_void,
        size: usize,
    ) {
        if size == std::mem::size_of::<deerpunk_engine_common::components::mesh3d::Mesh3D>() {
            crate::mesh_components::set_mesh3d_raw(
                &mut self.engine.world,
                &mut self.mesh_registry,
                entity,
                comp,
                data,
                size,
            );
            return;
        }
        let world = &mut self.engine.world;
        crate::world_host_api::set_component_raw_fallback(world, entity, comp, data, size);
    }

    /// Spawn `{gamedir}/prefabs/{name}.prefab` into the server world.
    pub fn spawn_prefab(&mut self, name: &str) -> Result<u64, String> {
        deerpunk_engine_common::scene::spawn_prefab_entity(
            &mut self.engine.world,
            &mut self.mesh_registry,
            &self.gamedir,
            &self.resources,
            name,
        )
        .map_err(|e| e.message)
    }

    pub fn register_component_desc(
        &mut self,
        desc: &deerpunk_engine_ffi::ComponentRegisterDesc,
    ) -> u64 {
        let Some(reg) = crate::engine_api::components::build_component_descriptor(desc) else {
            return 0;
        };
        self.engine.world.component_init_raw(&reg)
    }

    /// Shared `RayCastHit` → `physics_trace::PhysicsTraceResult` conversion.
    fn trace_hit_to_result(
        h: deerpunk_engine_common::physics::backend::RayCastHit,
    ) -> crate::physics_trace::PhysicsTraceResult {
        crate::physics_trace::PhysicsTraceResult {
            hit: 1,
            entity: h.entity,
            fraction: h.fraction,
            point: h.point,
            normal: h.normal,
        }
    }

    /// Rapier segment trace — returns hit entity + fraction/normal/point.
    #[allow(clippy::too_many_arguments)]
    pub fn physics_trace_line(
        &mut self,
        ox: f32,
        oy: f32,
        oz: f32,
        ex: f32,
        ey: f32,
        ez: f32,
        exclude_entity: u64,
        out: &mut crate::physics_trace::PhysicsTraceResult,
    ) -> i32 {
        let origin = [ox, oy, oz];
        let delta = [ex - ox, ey - oy, ez - oz];
        let len = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
        if len < 1e-6 {
            *out = crate::physics_trace::PhysicsTraceResult {
                hit: 0,
                entity: 0,
                fraction: 1.0,
                point: origin,
                normal: [0.0, 0.0, 1.0],
            };
            return 0;
        }
        let dir = [delta[0] / len, delta[1] / len, delta[2] / len];
        match self
            .engine
            .physics
            .cast_ray(origin, dir, len, exclude_entity)
        {
            Some(h) => {
                *out = Self::trace_hit_to_result(h);
                1
            }
            None => {
                *out = crate::physics_trace::PhysicsTraceResult {
                    hit: 0,
                    entity: 0,
                    fraction: 1.0,
                    point: [ex, ey, ez],
                    normal: [0.0, 0.0, 1.0],
                };
                0
            }
        }
    }

    /// Segment trace with a multi-entity exclusion list. Same result
    /// conversion as [`ServerThreadCtx::physics_trace_line`]; an empty list
    /// excludes nothing.
    pub fn physics_trace_line_excluding(
        &mut self,
        origin: [f32; 3],
        end: [f32; 3],
        excluded: &[u64],
        out: &mut crate::physics_trace::PhysicsTraceResult,
    ) -> i32 {
        let delta = [end[0] - origin[0], end[1] - origin[1], end[2] - origin[2]];
        let len = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
        if len < 1e-6 {
            *out = crate::physics_trace::PhysicsTraceResult {
                hit: 0,
                entity: 0,
                fraction: 1.0,
                point: origin,
                normal: [0.0, 0.0, 1.0],
            };
            return 0;
        }
        let dir = [delta[0] / len, delta[1] / len, delta[2] / len];
        match self
            .engine
            .physics
            .cast_ray_excluding(origin, dir, len, excluded)
        {
            Some(h) => {
                *out = Self::trace_hit_to_result(h);
                1
            }
            None => {
                *out = crate::physics_trace::PhysicsTraceResult {
                    hit: 0,
                    entity: 0,
                    fraction: 1.0,
                    point: end,
                    normal: [0.0, 0.0, 1.0],
                };
                0
            }
        }
    }
}

/// Bounded id-list validation for the `v1:physics:*_excluding` binds: null
/// only with zero length, 8-byte aligned, at most
/// [`deerpunk_engine_api::physics::MAX_EXCLUDED`] entries.
///
/// # Safety
/// `ptr` must be valid for `len` reads of `u64` when non-null.
unsafe fn excluded_ids<'a>(ptr: *const u64, len: usize) -> Option<&'a [u64]> {
    if ptr.is_null() {
        return if len == 0 { Some(&[]) } else { None };
    }
    if len > deerpunk_engine_api::physics::MAX_EXCLUDED
        || ptr as usize % std::mem::align_of::<u64>() != 0
    {
        return None;
    }
    Some(std::slice::from_raw_parts(ptr, len))
}

// ── Facade MethodDB binds (server DLL ctx) ───────────────────
//
// These trampolines dereference the gamelib ctx pointer as
// `ServerThreadCtx`. They never touch main-Host state — only the facade's
// fields and the shared Arcs.

use deerpunk_engine_macro as methoddb;

#[methoddb::namespace(name = "v1:world", on_host, ctx = "server", scope = ["server", "client"])]
impl ServerThreadCtx {
    #[methoddb::bind(name = "spawn")]
    pub fn api_world_spawn(&mut self) -> u64 {
        self.engine.world.spawn()
    }

    #[methoddb::bind(name = "spawn_child")]
    pub fn api_world_spawn_child(&mut self, parent: u64) -> u64 {
        self.engine.world.spawn_child(parent)
    }

    #[methoddb::bind(name = "set_parent")]
    pub fn api_world_set_parent(&mut self, child: u64, parent: u64, has_parent: bool) {
        self.engine
            .world
            .set_parent(child, if has_parent { Some(parent) } else { None });
    }

    #[methoddb::bind(name = "is_alive")]
    pub fn api_world_is_alive(&self, entity: u64) -> bool {
        self.engine.world.is_alive(entity)
    }

    #[methoddb::bind(name = "has")]
    pub fn api_world_has(&self, entity: u64, comp: u64) -> bool {
        self.engine.world.has(entity, comp)
    }

    #[methoddb::bind(name = "remove")]
    pub fn api_world_remove(&mut self, entity: u64, comp: u64) {
        self.engine.world.remove(entity, comp);
    }

    #[methoddb::bind(name = "get")]
    pub fn api_world_get(&mut self, entity: u64, comp: u64) -> *mut c_void {
        self.world_get_component_ptr(entity, comp)
    }

    #[methoddb::bind(name = "set")]
    pub fn api_world_set(&mut self, entity: u64, comp: u64, data: *const c_void, size: usize) {
        self.world_set_component_raw(entity, comp, data, size);
    }

    #[methoddb::bind(name = "clear")]
    pub fn api_world_clear(&mut self) {
        self.clear_server_world();
    }

    /// Set the entity display name: `EntityName` component + native flecs name.
    #[methoddb::bind(name = "set_entity_name")]
    pub fn api_world_set_entity_name(&mut self, entity: u64, name: &str) {
        use deerpunk_engine_common::components::EntityName;
        let id = self.engine.world.component_init::<EntityName>();
        self.engine.world.set(entity, id, EntityName::new(name));
        self.engine.world.set_entity_name(entity, name);
    }

    #[methoddb::bind(name = "free_value")]
    pub fn api_world_free_value(&mut self, _ptr: *mut c_void) {}

    /// Spawn `{gamedir}/prefabs/{name}.prefab` into the server world.
    #[methoddb::bind(name = "spawn_prefab")]
    pub fn api_world_spawn_prefab(&mut self, name: &str) -> u64 {
        if name.is_empty() {
            return 0;
        }
        match self.spawn_prefab(name) {
            Ok(id) => id,
            Err(e) => {
                log::error!("[world] spawn_prefab {name}: {e}");
                0
            }
        }
    }
}

#[methoddb::namespace(name = "v1:world", on_host, ctx = "server", scope = ["server"])]
impl ServerThreadCtx {
    #[methoddb::bind(name = "destroy")]
    pub fn api_world_destroy(&mut self, entity: u64) {
        self.engine.world.destroy(entity);
    }

    #[methoddb::bind(name = "destroy_deferred")]
    pub fn api_world_destroy_deferred(&mut self, entity: u64) {
        self.engine.world.destroy_deferred(entity);
    }

    #[methoddb::bind(name = "component_register")]
    pub fn api_world_component_register(
        &mut self,
        desc: &deerpunk_engine_ffi::ComponentRegisterDesc,
    ) -> u64 {
        self.register_component_desc(desc)
    }
}

#[methoddb::namespace(name = "v1:world", on_host, ctx = "server", scope = ["server", "client"])]
impl ServerThreadCtx {
    #[methoddb::bind(name = "query")]
    pub fn api_world_query(
        &mut self,
        require: &[u64],
        exclude: &[u64],
        out: *mut u64,
        max: usize,
    ) -> usize {
        if out.is_null() {
            return 0;
        }
        let mut written = 0usize;
        // Stream directly into the caller's buffer: no intermediate allocation.
        self.engine
            .world
            .query_scoped_filtered(require, exclude, |batches| {
                if let Some(batches) = batches {
                    'batches: for batch in batches {
                        let entities =
                            unsafe { std::slice::from_raw_parts(batch.entities, batch.count) };
                        for &e in entities {
                            if written >= max {
                                break 'batches;
                            }
                            unsafe {
                                *out.add(written) = e;
                            }
                            written += 1;
                        }
                    }
                }
            });
        written
    }

    #[methoddb::bind(name = "query_count")]
    pub fn api_world_query_count(&mut self, require: &[u64], exclude: &[u64]) -> usize {
        let mut count = 0usize;
        self.engine
            .world
            .query_scoped_filtered(require, exclude, |batches| {
                if let Some(batches) = batches {
                    for batch in batches {
                        count += batch.count;
                    }
                }
            });
        count
    }

    #[methoddb::bind(name = "query_matches")]
    pub fn api_world_query_matches(&self, entity: u64, require: &[u64], exclude: &[u64]) -> bool {
        for &c in require {
            if !self.engine.world.has(entity, c) {
                return false;
            }
        }
        for &c in exclude {
            if self.engine.world.has(entity, c) {
                return false;
            }
        }
        true
    }

    #[methoddb::bind(name = "query_prepare")]
    pub fn api_world_query_prepare(&mut self, expr: &str) -> u32 {
        self.engine.world.query_prepare(expr) as u32
    }

    #[methoddb::bind(name = "query_execute")]
    pub fn api_world_query_execute(
        &mut self,
        query_id: u32,
        callback: crate::gamelib_abi::WorldQueryCallback,
        ctx: *mut c_void,
    ) {
        let qid = query_id as usize;
        if let Some(batches) = self.engine.world.query_batches(qid) {
            for batch in batches {
                let entities = unsafe { std::slice::from_raw_parts(batch.entities, batch.count) };
                let field_count = batch.columns.len();
                for (i, &entity) in entities.iter().enumerate() {
                    let fields: Vec<*const std::ffi::c_void> = (0..field_count)
                        .map(|f| unsafe { batch.columns[f].add(i * batch.sizes[f]) })
                        .collect();
                    callback(entity, fields.as_ptr(), field_count, ctx);
                }
            }
        }
    }

    #[methoddb::bind(name = "system_register")]
    pub fn api_world_system_register(
        &mut self,
        name: &str,
        query: &str,
        run: crate::gamelib_abi::WorldProgressSystemFn,
        user_data: *mut c_void,
        interval_secs: f32,
    ) -> u64 {
        crate::gamelib_system::register_progress_system(
            &self.engine.world,
            name,
            query,
            run,
            user_data,
            interval_secs,
        )
    }

    #[methoddb::bind(name = "system_set_stage")]
    pub fn api_world_system_set_stage(&mut self, system_id: u64, stage: &str) -> i32 {
        crate::gamelib_system::set_system_stage(&self.engine.world, system_id, stage)
    }

    #[methoddb::bind(name = "system_set_interval")]
    pub fn api_world_system_set_interval(&mut self, system_id: u64, interval_secs: f32) -> i32 {
        crate::gamelib_system::set_progress_system_interval(
            &self.engine.world,
            system_id,
            interval_secs,
        );
        0
    }
}

#[methoddb::namespace(name = "v1:server", on_host, ctx = "server", scope = ["server"])]
impl ServerThreadCtx {
    #[methoddb::bind(name = "set_enabled")]
    pub fn api_set_server_enabled(&mut self, enabled: bool) {
        self.apply_set_server_enabled(enabled);
    }

    #[methoddb::bind(name = "activated")]
    pub fn api_server_activated(&mut self) {
        // Loopback hop → main thread connects the local client next frame.
        self.loopback
            .post_host_command(deerpunk_engine_common::network::HostCommand::InprocessConnect);
    }

    #[methoddb::bind(name = "is_enabled")]
    pub fn api_server_is_enabled(&self) -> i32 {
        if self.engine.enabled {
            1
        } else {
            0
        }
    }

    /// Monotonic simulation time (seconds) while the server is enabled.
    #[methoddb::bind(name = "sim_time_secs")]
    pub fn api_server_sim_time_secs(&self) -> f32 {
        self.engine.sim_time_secs as f32
    }

    /// 1 when the inspector polled `facts.list` / `facts.get` within the
    /// facts interest window (see `ServerInspectShare`), 0 otherwise; the
    /// game uses this to skip building fact payloads nobody reads. `name` is
    /// the fact the caller intends to publish; an invalid name answers 0.
    #[methoddb::bind(name = "fact_requested")]
    pub fn api_server_fact_requested(&self, name: &str) -> i32 {
        if crate::inspector::validate_fact_name(name).is_err() {
            return 0;
        }
        i32::from(
            self.inspect_share
                .facts_requested(crate::inspector::now_ms()),
        )
    }

    /// Publish one game fact for the inspector `facts` collection: `name` →
    /// a flat `{group: {key: scalar}}` JSON object; each group becomes one
    /// component of the fact's entity (`facts.list` indices follow the
    /// `renderer` and `server` entities, stable while the fact set is
    /// unchanged). Empty `json` removes the fact (0 even when unknown). 0 =
    /// success, nonzero = [`crate::inspector::fact_status`] code. Payloads
    /// arriving outside the interest window are dropped unread — gate
    /// publishes on `fact_requested`. All facts are cleared on map reset.
    #[methoddb::bind(name = "publish_fact")]
    pub fn api_server_publish_fact(&mut self, name: &str, json: &str) -> i32 {
        use crate::inspector::fact_status;
        if let Err(code) = crate::inspector::validate_fact_name(name) {
            return code;
        }
        if json.is_empty() {
            // Removal stays live even when unwatched: a stale fact must not
            // resurface on the next poll. (Cheap, rare — no gating.)
            self.inspect_share.remove_game_fact(name);
            return 0;
        }
        if !self
            .inspect_share
            .facts_requested(crate::inspector::now_ms())
        {
            // The poll window can expire while the game prepares a requested snapshot.
            return 0;
        }
        let groups = match crate::inspector::validate_game_fact(json) {
            Ok(groups) => groups,
            Err(code) => return code,
        };
        if self.inspect_share.game_facts_len() >= crate::inspector::MAX_GAME_FACTS {
            return fact_status::CAPACITY;
        }
        self.inspect_share
            .publish_game_fact(name.to_owned(), groups);
        0
    }
}

#[methoddb::namespace(name = "v1:signal", on_host, ctx = "server", scope = ["server"])]
impl ServerThreadCtx {
    /// Registers a runtime topic. Returns the topic id, or a negative
    /// [`SignalError`] status. Re-registering the same name with byte-equal
    /// metadata is idempotent; different metadata is a conflict.
    #[methoddb::bind(name = "register")]
    pub fn api_signal_register(&mut self, name: &str, metadata_json: &str) -> i32 {
        match self.signal_bus.register(name, metadata_json) {
            Ok(id) => id as i32,
            Err(e) => e as i32,
        }
    }

    /// Registers the drain phase callback, passed as an opaque pointer:
    /// the tramp ABI has no bare fn-pointer type.
    #[methoddb::bind(name = "set_drain")]
    pub fn api_signal_set_drain(&mut self, callback: *mut c_void) -> i32 {
        if callback.is_null() {
            return SignalError::InvalidCallback as i32;
        }
        // SAFETY: the SDK passes a valid `extern "C" fn()` as an opaque
        // pointer (same layout as the pointer); the host casts it back. The
        // alternative would require a new MethodDB ABI type for one call.
        let callback = unsafe { std::mem::transmute::<*mut c_void, extern "C" fn()>(callback) };
        match self.signal_bus.set_drain(callback) {
            Ok(()) => 0,
            Err(e) => e as i32,
        }
    }

    /// Queues a signal on the topic FIFO. 0 on success, negative status on
    /// failure (unknown topic, payload/queue caps, ...). Targets are not
    /// liveness-checked here — stale generational targets are discarded at
    /// pull time.
    #[methoddb::bind(name = "publish")]
    pub fn api_signal_publish(&mut self, topic_id: u32, target: u64, bytes: &[u8]) -> i32 {
        match self.signal_bus.publish(topic_id, target, bytes) {
            Ok(()) => 0,
            Err(e) => e as i32,
        }
    }

    /// Fills `out` (`*mut SignalBatchRaw`) with one delivery-capped batch
    /// from the FIFO head: 1 = batch delivered, 0 = queue empty or the
    /// per-phase budget is spent, negative = [`SignalError`]. The loaned
    /// records/bytes stay valid and unmodified until `v1:signal:release`
    /// with the same batch.
    #[methoddb::bind(name = "pull")]
    pub fn api_signal_pull(&mut self, out: *mut c_void) -> i32 {
        let out_ptr = out as *mut SignalBatchRaw;
        if out_ptr.is_null() || out_ptr as usize % std::mem::align_of::<SignalBatchRaw>() != 0 {
            return SignalError::InvalidBatch as i32;
        }
        // SAFETY: non-null and aligned, validated above; the SDK owns the
        // pointee (a local `SignalBatchRaw`) for the duration of the call.
        let out = unsafe { &mut *out_ptr };
        match self
            .signal_bus
            .pull_raw(&mut |entity| self.engine.world.is_alive(entity))
        {
            Ok(Some(raw)) => {
                *out = raw;
                1
            }
            Ok(None) => 0,
            Err(e) => e as i32,
        }
    }

    /// Releases the loan identified by `batch` (`*const SignalBatchRaw`).
    /// 0 on success, negative status for a missing or mismatched loan.
    #[methoddb::bind(name = "release")]
    pub fn api_signal_release(&mut self, batch: *const c_void) -> i32 {
        let raw_ptr = batch as *const SignalBatchRaw;
        if raw_ptr.is_null() || raw_ptr as usize % std::mem::align_of::<SignalBatchRaw>() != 0 {
            return SignalError::InvalidBatch as i32;
        }
        // SAFETY: non-null and aligned, validated above; the SDK owns the
        // pointee for the duration of the call.
        let raw = unsafe { &*raw_ptr };
        match self.signal_bus.release_raw(raw) {
            Ok(()) => 0,
            Err(e) => e as i32,
        }
    }
}

#[methoddb::namespace(name = "v1:physics", on_host, ctx = "server", scope = ["server", "client"])]
impl ServerThreadCtx {
    /// Rapier segment trace — returns hit entity + fraction/normal/point.
    #[methoddb::bind(name = "trace_line")]
    pub fn api_physics_trace_line(
        &mut self,
        ox: f32,
        oy: f32,
        oz: f32,
        ex: f32,
        ey: f32,
        ez: f32,
        exclude_entity: u64,
        out: &mut crate::physics_trace::PhysicsTraceResult,
    ) -> i32 {
        self.physics_trace_line(ox, oy, oz, ex, ey, ez, exclude_entity, out)
    }

    #[methoddb::bind(name = "create_shape")]
    pub fn api_physics_create_shape(&mut self, abi: &[u8]) -> u32 {
        if abi.is_empty() {
            return 0;
        }
        self.engine.physics.create_shape(abi)
    }

    #[methoddb::bind(name = "destroy_shape")]
    pub fn api_physics_destroy_shape(&mut self, handle: u32) -> i32 {
        self.engine.physics.destroy_shape(handle);
        0
    }

    #[methoddb::bind(name = "create_parts")]
    pub fn api_physics_create_parts(
        &mut self,
        parts_ptr: *const deerpunk_engine_common::physics::ColliderPart,
        count: usize,
    ) -> u32 {
        if parts_ptr.is_null() || count == 0 {
            return 0;
        }
        let parts = unsafe { std::slice::from_raw_parts(parts_ptr, count) };
        self.engine.physics.create_parts(parts)
    }

    #[methoddb::bind(name = "destroy_parts")]
    pub fn api_physics_destroy_parts(&mut self, handle: u32) -> i32 {
        self.engine.physics.destroy_parts(handle);
        0
    }

    #[methoddb::bind(name = "set_body_linvel")]
    pub fn api_physics_set_body_linvel(&mut self, entity: u64, vx: f32, vy: f32, vz: f32) -> i32 {
        self.engine.physics.set_body_linvel(entity, [vx, vy, vz]);
        0
    }

    #[methoddb::bind(name = "cast_capsule")]
    pub fn api_physics_cast_capsule(
        &mut self,
        center: *const f32,
        half_height: f32,
        radius: f32,
        dir: *const f32,
        max_dist: f32,
        exclude_entity: u64,
        out: &mut crate::engine_api::physics::CapsuleCastHitOut,
    ) -> i32 {
        self.api_physics_cast_capsule_masked(
            center,
            half_height,
            radius,
            dir,
            max_dist,
            exclude_entity,
            u32::MAX,
            out,
        )
    }

    #[methoddb::bind(name = "cast_capsule_masked")]
    pub fn api_physics_cast_capsule_masked(
        &mut self,
        center: *const f32,
        half_height: f32,
        radius: f32,
        dir: *const f32,
        max_dist: f32,
        exclude_entity: u64,
        mask: u32,
        out: &mut crate::engine_api::physics::CapsuleCastHitOut,
    ) -> i32 {
        // SAFETY: both input vectors are borrowed from the SDK for this call.
        unsafe {
            out.cast(
                self.engine.physics.as_mut(),
                center,
                half_height,
                radius,
                dir,
                max_dist,
                exclude_entity,
                mask,
            )
        }
    }

    /// Opt `entity`'s colliders into (`enable != 0`) or out of contact-force
    /// event reporting. Server-sim only; a no-op on backends without contact
    /// events. The request persists across body rebuilds.
    #[methoddb::bind(name = "set_contact_events")]
    pub fn api_physics_set_contact_events(&mut self, entity: u64, enable: u32) -> i32 {
        self.engine.physics.set_contact_events(entity, enable != 0);
        0
    }

    /// Drain contact pairs aggregated since the last call into the caller's
    /// buffer of up to `max` [`deerpunk_engine_common::physics::PhysContactPair`]s.
    /// Returns the count written, or `-1` for a null buffer / zero capacity.
    #[methoddb::bind(name = "pop_contacts")]
    pub fn api_physics_pop_contacts(&mut self, out: *mut c_void, max: usize) -> i32 {
        if out.is_null() || max == 0 {
            return -1;
        }
        // SAFETY: the SDK passes a buffer of `max` `PhysContactPair`s (the
        // layout is `repr(C)` and mirrored in the SDK); we write at most `max`.
        let buf = unsafe {
            std::slice::from_raw_parts_mut(
                out as *mut deerpunk_engine_common::physics::PhysContactPair,
                max,
            )
        };
        self.engine.physics.pop_contacts(buf) as i32
    }
}

/// Server-only multi-exclusion variants. Not registered for client scope:
/// client callers resolve to nothing and the engine-api wrappers degrade to
/// `None`.
#[methoddb::namespace(name = "v1:physics", on_host, ctx = "server", scope = ["server"])]
impl ServerThreadCtx {
    #[methoddb::bind(name = "trace_line_excluding")]
    pub fn api_physics_trace_line_excluding(
        &mut self,
        ox: f32,
        oy: f32,
        oz: f32,
        ex: f32,
        ey: f32,
        ez: f32,
        excluded_ptr: *const u64,
        excluded_len: usize,
        out: &mut crate::physics_trace::PhysicsTraceResult,
    ) -> i32 {
        let Some(excluded) = (unsafe { excluded_ids(excluded_ptr, excluded_len) }) else {
            return -1;
        };
        self.physics_trace_line_excluding([ox, oy, oz], [ex, ey, ez], excluded, out)
    }

    #[methoddb::bind(name = "cast_capsule_excluding")]
    pub fn api_physics_cast_capsule_excluding(
        &mut self,
        center: *const f32,
        half_height: f32,
        radius: f32,
        dir: *const f32,
        max_dist: f32,
        excluded_ptr: *const u64,
        excluded_len: usize,
        out: &mut crate::engine_api::physics::CapsuleCastHitOut,
    ) -> i32 {
        let Some(excluded) = (unsafe { excluded_ids(excluded_ptr, excluded_len) }) else {
            return -1;
        };
        if center.is_null() || dir.is_null() {
            return -1;
        }
        let center = unsafe { [*center, *center.add(1), *center.add(2)] };
        let dir = unsafe { [*dir, *dir.add(1), *dir.add(2)] };
        *out = crate::engine_api::physics::CapsuleCastHitOut::default();
        match self.engine.physics.cast_capsule_excluding(
            center,
            half_height,
            radius,
            dir,
            max_dist,
            excluded,
        ) {
            Some(hit) => {
                out.hit = 1;
                out.start_solid = u32::from(hit.start_solid);
                out.toi = hit.toi;
                out.normal = hit.normal;
                out.point = hit.point;
                out.entity = hit.entity;
                1
            }
            None => 0,
        }
    }
}

#[methoddb::namespace(name = "v1:players", on_host, ctx = "server", scope = ["server", "client"])]
impl ServerThreadCtx {
    #[methoddb::bind(name = "set_entity")]
    pub fn api_players_set_entity(&mut self, slot: u32, entity: u64) -> i32 {
        self.engine.players.set_entity(slot, entity);
        0
    }

    /// Pop the oldest queued timed usercmd for this slot into `out`
    /// (64-byte encoded [`UserCmd`]). `0` consumed, `1` empty / out of
    /// sim-time budget, `-1` error. Consumed commands are acked after sim
    /// with the pawn transform; queued-but-unconsumed commands are never
    /// acked.
    #[methoddb::bind(name = "pop_usercmd")]
    pub fn api_players_pop_usercmd(&mut self, slot: u32, out: *mut u8, out_len: usize) -> i32 {
        if out.is_null() || out_len < USERCMD_SIZE {
            return -1;
        }
        if self.engine.players.get(slot).is_none() {
            return -1;
        }
        let Some(cmd) = self.engine.players.pop_timed_usercmd(slot) else {
            return 1;
        };
        self.engine
            .players
            .note_consumed_usercmd(slot, cmd.sequence);
        let bytes = cmd.encode();
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), out, USERCMD_SIZE);
        }
        0
    }

    /// Stage opaque game bytes onto the ack of `sequence` — it must be the
    /// latest consumed-but-not-yet-acked timed cmd of `slot`. The payload
    /// rides with that ack exactly once and is dropped by the next
    /// consumption. `0` staged, negative on error (unknown slot, wrong
    /// sequence, `len > UserCmdAckRpc::MAX_GAME_PAYLOAD`, or null `data`).
    #[methoddb::bind(name = "set_usercmd_ack_payload")]
    pub fn api_players_set_usercmd_ack_payload(
        &mut self,
        slot: u32,
        sequence: u32,
        data: *const u8,
        len: usize,
    ) -> i32 {
        if len > UserCmdAckRpc::MAX_GAME_PAYLOAD {
            return -2;
        }
        if len > 0 && data.is_null() {
            return -1;
        }
        let data = if len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(data, len) }
        };
        match self
            .engine
            .players
            .set_usercmd_ack_payload(slot, sequence, data)
        {
            Ok(()) => 0,
            Err(_) => -1,
        }
    }

    #[methoddb::bind(name = "get_usercmd")]
    pub fn api_players_get_usercmd(&self, slot: u32, out: *mut u8, out_len: usize) -> i32 {
        if out.is_null() || out_len < USERCMD_SIZE {
            return -1;
        }
        let Some(cmd) = self.engine.players.usercmd(slot) else {
            return -1;
        };
        let bytes = cmd.encode();
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), out, USERCMD_SIZE);
        }
        0
    }
}

#[methoddb::namespace(name = "v1:net", on_host, ctx = "server", scope = ["server", "client"])]
impl ServerThreadCtx {
    #[methoddb::bind(name = "msg_register")]
    pub fn api_net_msg_register(&mut self, name: &str, size: i16) -> i32 {
        match self.um.register(name, size) {
            Ok(id) => id as i32,
            Err(e) => {
                log::warn!("[um] register: {e}");
                -1
            }
        }
    }

    #[methoddb::bind(name = "msg_send")]
    pub fn api_net_msg_send(&mut self, dest: i32, name: &str, data: &[u8]) -> i32 {
        let slot = if dest <= 0 {
            None
        } else {
            Some((dest - 1) as u32)
        };
        match self.um_send(name, data, slot) {
            Ok(()) => 0,
            Err(e) => {
                log::warn!("[um] send: {e}");
                -1
            }
        }
    }

    #[methoddb::bind(name = "pop_client_command")]
    pub fn api_net_pop_client_command(
        &mut self,
        out_slot: *mut f32,
        out_buf: *mut u8,
        out_buf_len: usize,
    ) -> i32 {
        if out_slot.is_null() || out_buf.is_null() {
            return -1;
        }
        let engine = &mut self.engine;
        let Some((slot, line)) = engine.pending_client_commands.front() else {
            return 0;
        };
        let bytes = line.as_bytes();
        if bytes.len() > out_buf_len {
            return -2;
        }
        let len = bytes.len();
        unsafe {
            *out_slot = *slot as f32;
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf, len);
        }
        engine.pending_client_commands.pop_front();
        len as i32
    }

    #[methoddb::bind(name = "player_net_id")]
    pub fn api_net_player_net_id(&self, slot: u32) -> u32 {
        let engine = &self.engine;
        let sid = engine.players.get(slot).and_then(|p| p.entity);
        match sid {
            Some(e) => engine.rep.net_id_of(&engine.world, e).unwrap_or(0) as u32,
            None => 0,
        }
    }

    /// Queue a reliable bounded blob for one player slot (`SVC::BlobChunk`,
    /// paced per peer, emitted after snapshots/voice). `1` = queued, `0` =
    /// rejected (idle peer, oversized, id 0 or already in flight, full
    /// queue), negative = invalid args.
    #[methoddb::bind(name = "blob_send")]
    pub fn api_net_blob_send(&mut self, slot: u32, id: u64, data: &[u8]) -> i32 {
        if id == 0 || data.is_empty() {
            return -1;
        }
        if data.len() > deerpunk_engine_common::network::blob::MAX_BLOB_BYTES {
            return -1;
        }
        if !self.engine.enabled || self.engine.players.get(slot).is_none() {
            return 0;
        }
        let sender = self.engine.blob_out.entry(slot).or_default();
        if sender.enqueue(SVC::BlobChunk as u8, id, data) {
            1
        } else {
            0
        }
    }

    /// Pop one completed blob. `0` = none; `>0` = full blob length (slot and
    /// id always written; data copied AND popped only when
    /// `out_buf_len >= len`, otherwise nothing is popped — the caller
    /// retries with a bigger buffer); negative = invalid args.
    #[methoddb::bind(name = "blob_take")]
    pub fn api_net_blob_take(
        &mut self,
        out_slot: *mut u32,
        out_id: *mut u64,
        out_buf: *mut u8,
        out_buf_len: usize,
    ) -> i32 {
        if out_slot.is_null() || out_id.is_null() || out_buf.is_null() {
            return -1;
        }
        let engine = &mut self.engine;
        let Some((slot, id, blob)) = engine.blob_ready.items_front() else {
            return 0;
        };
        // SAFETY: null-checked above; callers own the out buffers.
        unsafe {
            *out_slot = slot;
            *out_id = id;
        }
        let len = blob.len();
        if len > out_buf_len {
            return len as i32;
        }
        // SAFETY: copy within the caller-provided buffer, bounds checked above.
        unsafe { std::ptr::copy_nonoverlapping(blob.as_ptr(), out_buf, len) };
        engine.blob_ready.pop();
        len as i32
    }
}

/// Bounded slice validation for the `v1:visibility:*` binds: null only with
/// zero length, at most `max` elements (8 KiB mask rows, 64 Ki zone ids).
///
/// # Safety
/// `ptr` must be valid for `len` reads of `T` when non-null.
unsafe fn visibility_slice<'a, T>(ptr: *const T, len: usize, max: usize) -> Option<&'a [T]> {
    if len == 0 {
        return Some(&[]);
    }
    if len > max || ptr.is_null() || !ptr.is_aligned() {
        return None;
    }
    // SAFETY: the caller lends the buffer for this call; both element types
    // have bounded lengths well below isize::MAX.
    Some(unsafe { std::slice::from_raw_parts(ptr, len) })
}

const PVS_MAX_MASK_BYTES: usize = 8192;
const PVS_MAX_ZONE_IDS: usize = 65536;

/// Map a [`deerpunk_engine_server::network::visibility::VisibilityError`] to
/// the wire code agreed with the SDK: `-1` invalid argument, `-2`
/// not-configured / missing zone row.
fn visibility_status(
    result: Result<(), deerpunk_engine_server::network::visibility::VisibilityError>,
) -> i32 {
    use deerpunk_engine_server::network::visibility::VisibilityError;
    match result {
        Ok(()) => 0,
        Err(VisibilityError::InvalidArgument) => -1,
        Err(VisibilityError::NotConfigured | VisibilityError::MissingRow) => -2,
    }
}

/// `v1:visibility:*` — server-only PVS zoning: the gamelib declares the zone
/// count during `server_start_map`, tags entities with zones, uploads per-zone
/// PVS rows (zone bitmaps, LSB first) and pins players to zones. While
/// unconfigured, replication keeps its plain AOI behavior.
#[methoddb::namespace(name = "v1:visibility", on_host, ctx = "server", scope = ["server"])]
impl ServerThreadCtx {
    /// Declare `count` zones (1..=65536); rows are `ceil(count/8)` bytes.
    #[methoddb::bind(name = "configure")]
    pub fn api_visibility_configure(&mut self, count: u32) -> i32 {
        visibility_status(self.engine.rep.visibility.configure(count))
    }

    /// Tag a live networked entity with zone memberships (empty clears).
    #[methoddb::bind(name = "set_zones")]
    pub fn api_visibility_set_zones(&mut self, entity: u64, zones: *const u8, len: usize) -> i32 {
        // SAFETY: MethodDB passes an opaque pointer to `len` native u32 IDs,
        // borrowed from the SDK slice for this call. Check alignment before use.
        let Some(zones) = (unsafe { visibility_slice(zones.cast::<u32>(), len, PVS_MAX_ZONE_IDS) })
        else {
            return -1;
        };
        // Net IDs are assigned later, during the first snapshot or spawn gate.
        let world = &self.engine.world;
        if !world.is_alive(entity)
            || !world.has(
                entity,
                world.component_init::<deerpunk_engine_common::components::NetworkEntity>(),
            )
        {
            return -1;
        }
        visibility_status(self.engine.rep.visibility.set_zones(entity, zones))
    }

    /// Upload the PVS row for one zone: `ceil(count/8)` bytes, bit `i` =
    /// target zone `i` is visible from `zone`.
    #[methoddb::bind(name = "set_zone_pvs")]
    pub fn api_visibility_set_zone_pvs(&mut self, zone: u32, mask: *const u8, len: usize) -> i32 {
        // SAFETY: the SDK lends its mask bytes for this call.
        let Some(mask) = (unsafe { visibility_slice(mask, len, PVS_MAX_MASK_BYTES) }) else {
            return -1;
        };
        visibility_status(self.engine.rep.visibility.set_zone_pvs(zone, mask))
    }

    /// Pin a connected player slot to one zone (its PVS row applies; a
    /// missing row for `zone` is an error — use `clear_player_pvs` to lift
    /// the restriction).
    #[methoddb::bind(name = "set_player_zone")]
    pub fn api_visibility_set_player_zone(&mut self, slot: u32, zone: u32) -> i32 {
        if self.engine.players.get(slot).is_none() {
            return -1;
        }
        visibility_status(self.engine.rep.visibility.set_player_zone(slot, zone))
    }

    /// Upload the PVS row directly for one connected player slot, bypassing
    /// the zone table (same layout as `set_zone_pvs`).
    #[methoddb::bind(name = "set_player_pvs")]
    pub fn api_visibility_set_player_pvs(&mut self, slot: u32, mask: *const u8, len: usize) -> i32 {
        if self.engine.players.get(slot).is_none() {
            return -1;
        }
        // SAFETY: the SDK lends its mask bytes for this call.
        let Some(mask) = (unsafe { visibility_slice(mask, len, PVS_MAX_MASK_BYTES) }) else {
            return -1;
        };
        visibility_status(self.engine.rep.visibility.set_player_pvs(slot, mask))
    }

    /// Drop all zone memberships of a live networked entity.
    #[methoddb::bind(name = "clear_zones")]
    pub fn api_visibility_clear_zones(&mut self, entity: u64) -> i32 {
        self.api_visibility_set_zones(entity, std::ptr::null(), 0)
    }

    /// Lift the PVS restriction from a connected player slot.
    #[methoddb::bind(name = "clear_player_pvs")]
    pub fn api_visibility_clear_player_pvs(&mut self, slot: u32) -> i32 {
        if self.engine.players.get(slot).is_none() {
            return -1;
        }
        visibility_status(self.engine.rep.visibility.clear_player_pvs(slot))
    }
}

/// `v1:voice:*` — server relay: gamelib pulls validated client frames and
/// pushes routed packets. The route byte is opaque to the engine; one
/// decoder per sender on the client, so route is metadata only. Slots are
/// engine-internal (0-based, same as `pop_client_command`).
#[methoddb::namespace(name = "v1:voice", on_host, ctx = "server", scope = ["server"])]
impl ServerThreadCtx {
    /// Poll one validated `CLC::Voice` frame. Writes the sender slot to
    /// `out_sender` and the frame to `out_buf` as `[u32 LE sequence][opus]`;
    /// returns the byte count, `0` when empty, negative on invalid args.
    #[methoddb::bind(name = "receive")]
    pub fn api_voice_receive(
        &mut self,
        out_sender: *mut f32,
        out_buf: *mut u8,
        out_buf_len: usize,
    ) -> i32 {
        if out_sender.is_null() || out_buf.is_null() {
            return -1;
        }
        let engine = &mut self.engine;
        let Some((slot, sequence, opus)) = engine.voice_incoming.front() else {
            return 0;
        };
        let frame_len = 4 + opus.len();
        if frame_len > out_buf_len {
            return -2;
        }
        unsafe {
            *out_sender = *slot as f32;
            let bytes = sequence.to_le_bytes();
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf, 4);
            std::ptr::copy_nonoverlapping(opus.as_ptr(), out_buf.add(4), opus.len());
        }
        engine.voice_incoming.pop_front();
        frame_len as i32
    }

    /// Send one frame to `recipient` as `SVC::Voice`. The engine does not
    /// decode; delivery is best-effort (a full connection queue drops the
    /// packet like any lossy transport). Returns `0` on send, negative on
    /// invalid slot or oversized payload.
    #[methoddb::bind(name = "send")]
    pub fn api_voice_send(
        &mut self,
        sender: u8,
        recipient: u8,
        route: u8,
        sequence: u32,
        payload: &[u8],
    ) -> i32 {
        let engine = &mut self.engine;
        let slot = recipient as u32;
        if !engine.players.get(slot).is_some() {
            return -1;
        }
        let Some(pkt) = deerpunk_engine_common::network::encode_svc_voice_packet(
            sender, route, sequence, payload,
        ) else {
            return -2;
        };
        self.deliver_s2c_to_slot(slot, &[pkt]);
        0
    }
}

#[methoddb::namespace(name = "v1:cmd", on_host, ctx = "server", scope = ["server", "client"])]
impl ServerThreadCtx {
    /// Register the real handler in the facade's thread-side registry and
    /// ask the main thread for a same-name console proxy (which forwards
    /// typed lines back here via `ServerThreadCmd::ExecCmd`).
    #[methoddb::bind(name = "register")]
    pub fn api_cmd_register(
        &mut self,
        name: &str,
        callback: CmdCallback,
        user: *mut c_void,
    ) -> i32 {
        let name = name.trim();
        if name.is_empty() {
            log::error!("[cmd] register: empty name");
            return -1;
        }
        if let Some(slot) = self.console_commands.iter_mut().find(|c| c.name == name) {
            slot.callback = callback;
            slot.user = user;
        } else {
            self.console_commands.push(ConsoleCommand {
                name: name.to_string(),
                callback,
                user,
            });
        }
        let _ = self
            .server_to_host
            .send(ServerToMain::RegisterProxyCommand(name.to_string()));
        0
    }

    /// Execute a console line on the sim thread (thread-side registry).
    #[methoddb::bind(name = "execute")]
    pub fn api_cmd_execute(&mut self, command_line: &str) {
        self.exec_console_line(command_line);
    }
}

impl ServerThreadCtx {
    /// Run a console line against the facade registry (old server-thread
    /// `CmdSystem::execute_command` semantics: gamelib callback, else
    /// `name value` cvar set, else query/warn).
    pub fn exec_console_line(&mut self, line: &str) {
        let tokens: Vec<&str> = line.split_whitespace().collect();
        let Some(name) = tokens.first() else {
            return;
        };
        let args: Vec<String> = tokens[1..].iter().map(|s| (*s).to_string()).collect();
        self.exec_console_args(name, &args);
    }

    /// Dispatch with pre-split arguments — the main-console proxy forwards
    /// structured args, so quoted values (e.g. `Big World`) arrive as one.
    pub fn exec_console_args(&mut self, name: &str, args: &[String]) {
        if let Some(cmd) = self
            .console_commands
            .iter()
            .find(|c| c.name == name)
            .cloned()
        {
            let argc = args.len() as i32;
            let ptrs: Vec<*const u8> = args.iter().map(|s| s.as_ptr()).collect();
            let lens: Vec<usize> = args.iter().map(|s| s.len()).collect();
            (cmd.callback)(argc, ptrs.as_ptr(), lens.as_ptr(), cmd.user);
            return;
        }
        if !args.is_empty() {
            // GoldSrc / Xash: `name value` sets the cvar silently.
            crate::cvar::set_cvar(&self.cvar, name, &args.join(" "));
        } else if !self.cvar.print_query(name) {
            log::info!("Unknown command: {name}");
        }
    }
}

#[methoddb::namespace(name = "v1:host", on_host, ctx = "server", scope = ["server"])]
impl ServerThreadCtx {
    /// Kept for gamelib ABI compatibility: commands register on the single
    /// main CmdSystem via `v1:cmd:register`, so no proxy is needed.
    #[methoddb::bind(name = "register_main_console")]
    pub fn api_host_register_main_console(&mut self, name: &str) -> i32 {
        let _ = name;
        0
    }
}

#[methoddb::namespace(name = "v1:schedule", on_host, ctx = "server", scope = ["server", "client"])]
impl ServerThreadCtx {
    #[methoddb::bind(name = "add_system")]
    pub fn api_schedule_add_system(
        &mut self,
        system_fn: crate::gamelib_abi::ScheduleSystemFn,
        user_data: *mut c_void,
    ) {
        self.gamelib_schedule
            .add_named("gamelib", CallbackSystem::new(system_fn, user_data));
    }

    /// Named per-tick gamelib system. The name is owned by the schedule
    /// entry and becomes the `sv_showsystems` row.
    #[methoddb::bind(name = "add_named_system")]
    pub fn api_schedule_add_named_system(
        &mut self,
        name: &str,
        system_fn: crate::gamelib_abi::ScheduleSystemFn,
        user_data: *mut c_void,
    ) {
        self.gamelib_schedule
            .add_named(name, CallbackSystem::new(system_fn, user_data));
    }

    /// Named gamelib system running at most `rate_hz` times per second
    /// (dt-accumulator wrapper; see [`crate::schedule::Schedule::add_named_rate`]).
    #[methoddb::bind(name = "add_named_rate_system")]
    pub fn api_schedule_add_named_rate_system(
        &mut self,
        name: &str,
        rate_hz: f32,
        system_fn: crate::gamelib_abi::ScheduleSystemFn,
        user_data: *mut c_void,
    ) {
        self.gamelib_schedule.add_named_rate(
            name,
            rate_hz,
            CallbackSystem::new(system_fn, user_data),
        );
    }

    #[methoddb::bind(name = "clear")]
    pub fn api_schedule_clear(&mut self) {
        self.gamelib_schedule.clear();
    }

    #[methoddb::bind(name = "run")]
    pub fn api_schedule_run(&mut self, delta_time: f32) {
        self.gamelib_schedule.run(delta_time);
    }
}

#[methoddb::namespace(name = "v1:engine", on_host, ctx = "server", scope = ["server", "client"])]
impl ServerThreadCtx {
    #[methoddb::bind(name = "frame")]
    pub fn api_engine_frame(&mut self, _delta_time: f32) -> i32 {
        0
    }

    /// Gamelib `server_shutdown` hook — the thread's `shutdown` calls the DLL.
    #[methoddb::bind(name = "shutdown")]
    pub fn api_engine_shutdown(&mut self) {}
}

#[methoddb::namespace(name = "v1:profile", on_host, ctx = "server", scope = ["server", "client"])]
impl ServerThreadCtx {
    /// Zones also feed the `sv_showsystems` collector (self/inclusive
    /// per-tick timings on the server thread); the tracy/puffin routing
    /// below is unchanged.
    #[methoddb::bind(name = "zone_begin")]
    pub fn api_profile_zone_begin(&self, name: &str) -> i32 {
        crate::server_systems::zone_begin(name);
        deerpunk_engine_renderer::gamelib_profile::zone_begin(name);
        0
    }

    #[methoddb::bind(name = "zone_end")]
    pub fn api_profile_zone_end(&self) -> i32 {
        crate::server_systems::zone_end();
        deerpunk_engine_renderer::gamelib_profile::zone_end();
        0
    }

    #[methoddb::bind(name = "frame_mark")]
    pub fn api_profile_frame_mark(&self) -> i32 {
        deerpunk_engine_renderer::gamelib_profile::frame_mark();
        0
    }
}

#[methoddb::namespace(name = "v1:log", on_host, ctx = "server", scope = ["server", "client"])]
impl ServerThreadCtx {
    /// `level`: 1=error, 2=warn, 3=info, 4=debug, 5=trace.
    #[methoddb::bind(name = "write")]
    pub fn api_log_write(&self, level: i32, msg: &str) -> i32 {
        match level {
            1 => log::error!(target: "gamelib", "{msg}"),
            2 => log::warn!(target: "gamelib", "{msg}"),
            3 => log::info!(target: "gamelib", "{msg}"),
            4 => log::debug!(target: "gamelib", "{msg}"),
            5 => log::trace!(target: "gamelib", "{msg}"),
            _ => log::info!(target: "gamelib", "{msg}"),
        }
        0
    }
}

/// The server DLL's `v1:mem` entry points. The main-host binds would deref the
/// sim-thread ctx as a `Host`; these facade tramps keep the server gamelib's
/// allocator proxy pointing at the same process-wide allocator (see
/// `engine-common::mem::host_alloc`).
#[methoddb::namespace(name = "v1:mem", on_host, ctx = "server", scope = ["server", "client"])]
impl ServerThreadCtx {
    #[methoddb::bind(name = "alloc")]
    pub fn api_mem_alloc(&self, size: usize, align: usize) -> usize {
        deerpunk_engine_common::mem::host_alloc(size, align) as usize
    }

    #[methoddb::bind(name = "realloc")]
    pub fn api_mem_realloc(
        &self,
        ptr: usize,
        old_size: usize,
        align: usize,
        new_size: usize,
    ) -> usize {
        deerpunk_engine_common::mem::host_realloc(ptr as *mut u8, old_size, align, new_size)
            as usize
    }

    #[methoddb::bind(name = "dealloc")]
    pub fn api_mem_dealloc(&self, ptr: usize, size: usize, align: usize) {
        deerpunk_engine_common::mem::host_dealloc(ptr as *mut u8, size, align)
    }
}

#[methoddb::namespace(name = "v1:cvar", on_host, ctx = "server", scope = ["server", "client"])]
impl ServerThreadCtx {
    #[methoddb::bind(name = "set")]
    pub fn api_cvar_set(&self, name: &str, value: &str) -> i32 {
        if name.is_empty() || !crate::cvar::set_cvar(&self.cvar, name, value) {
            return -1;
        }
        0
    }

    /// Gamelib cvar declaration (`api.cvar.register`); mirrors the main-host
    /// bind — both resolver tables must offer the same `v1:cvar` methods.
    #[methoddb::bind(name = "register")]
    pub fn api_cvar_register(&self, name: &str, default: &str, flags: u32) -> i32 {
        if name.is_empty() {
            return -1;
        }
        if self.cvar.register(name, default, flags) {
            0
        } else {
            -1
        }
    }

    /// Like the host getter, but `maxplayers` reports the active map's slots.
    ///
    /// # Safety
    /// A non-null `out` must be writable for `capacity` bytes and not alias this context or `name`.
    #[methoddb::bind(name = "get_string")]
    pub unsafe fn api_cvar_get_string(&self, name: &[u8], out: *mut u8, capacity: usize) -> i32 {
        let Ok(name) = std::str::from_utf8(name) else {
            return -1;
        };
        if name == crate::cvar::MAX_PLAYERS && self.map_started {
            use std::io::Write;

            let mut bytes = [0; 10];
            let mut remaining = bytes.as_mut_slice();
            write!(remaining, "{}", self.engine.max_players()).expect("u32 fits in ten bytes");
            let len = 10 - remaining.len();
            let value = std::str::from_utf8(&bytes[..len]).expect("decimal digits are UTF-8");
            // SAFETY: The output buffer cannot overlap the local stack string.
            return unsafe { crate::cvar::write_cvar_string(value, out, capacity) };
        }
        // SAFETY: The caller provides the output buffer, separate from this context.
        unsafe { crate::cvar::get_cvar_string(&self.cvar, name, out, capacity) }
    }

    #[methoddb::bind(name = "get_f32")]
    pub fn api_cvar_get_f32(&self, name: &str, out: &mut f32) -> i32 {
        if name == crate::cvar::MAX_PLAYERS && self.map_started {
            *out = self.engine.max_players() as f32;
            return 0;
        }
        if name.is_empty() {
            return -1;
        }
        match self.cvar.get_f32(name) {
            Some(v) => {
                *out = v;
                0
            }
            None => -1,
        }
    }
}

#[methoddb::namespace(name = "v1:audio", on_host, ctx = "server", scope = ["server", "client"])]
impl ServerThreadCtx {
    #[methoddb::bind(name = "play_2d")]
    pub fn api_audio_play_2d(&mut self, event: &str, volume_u8: u32) -> u32 {
        let id = self.alloc_sound_id();
        self.queue_sound_packet(
            SoundPlayRpc::play_2d(id, event, volume_u8 as f32 / 255.0, Vec::new()).to_packet(),
        );
        id
    }

    #[methoddb::bind(name = "play_3d")]
    pub fn api_audio_play_3d(
        &mut self,
        event: &str,
        x: f32,
        y: f32,
        z: f32,
        volume_u8: u32,
        params_ptr: *const deerpunk_engine_api::audio::AudioParam,
        param_count: usize,
    ) -> u32 {
        let mut params = Vec::new();
        if !params_ptr.is_null() && param_count > 0 {
            let abi_params = unsafe { std::slice::from_raw_parts(params_ptr, param_count) };
            params.reserve(abi_params.len());
            for param in abi_params {
                if param.name.is_null() || param.name_len == 0 {
                    continue;
                }
                let bytes = unsafe { std::slice::from_raw_parts(param.name, param.name_len) };
                params.push((String::from_utf8_lossy(bytes).into_owned(), param.value));
            }
        }
        let id = self.alloc_sound_id();
        let rpc = SoundPlayRpc::play_3d(id, event, [x, y, z], volume_u8 as f32 / 255.0, params);
        self.queue_sound_packet(rpc.to_packet());
        id
    }

    #[methoddb::bind(name = "start_attached")]
    pub fn api_audio_start_attached(
        &mut self,
        entity: u64,
        event: &str,
        x: f32,
        y: f32,
        z: f32,
        volume_u8: u32,
    ) -> u32 {
        let id = self.alloc_sound_id();
        let net_id = self
            .engine
            .rep
            .net_id_of(&self.engine.world, entity)
            .unwrap_or(0);
        let rpc = SoundPlayRpc::play_loop(id, event, [x, y, z], volume_u8 as f32 / 255.0, net_id);
        self.queue_sound_packet(rpc.to_packet());
        id
    }

    #[methoddb::bind(name = "stop_sound")]
    pub fn api_audio_stop_sound(&mut self, sound_id: u32) -> i32 {
        if sound_id == 0 {
            return -1;
        }
        self.queue_sound_packet(SoundStopRpc::new(sound_id).to_packet());
        0
    }
}

#[methoddb::namespace(name = "v1:particles", on_host, ctx = "server", scope = ["server", "client"])]
impl ServerThreadCtx {
    /// Emit a particle burst from the server to all play-phase clients.
    #[methoddb::bind(name = "emit")]
    pub fn api_particles_emit(
        &mut self,
        effect: &str,
        x: f32,
        y: f32,
        z: f32,
        vx: f32,
        vy: f32,
        vz: f32,
        payload_json: &str,
    ) -> u32 {
        let payload: deerpunk_engine_particles::SpawnPayload = if payload_json.trim().is_empty() {
            Default::default()
        } else {
            match serde_json::from_str(payload_json) {
                Ok(p) => p,
                Err(e) => {
                    log::error!("[particles] emit '{effect}': bad payload json: {e}");
                    return 0;
                }
            }
        };
        self.particles_emit(effect, [x, y, z], [vx, vy, vz], &payload);
        1
    }
}

/// `v1:client_world` on the sim thread. The old server-thread Host served
/// these with the client engine absent: `component_register` registered
/// "Both" components into the **server** world; every other op was a neutral
/// no-op (no client ECS on this thread). Facade behavior matches that.
#[methoddb::namespace(name = "v1:client_world", on_host, ctx = "server", scope = ["server", "client"])]
impl ServerThreadCtx {
    #[methoddb::bind(name = "get")]
    pub fn api_client_world_get(&self, _entity: u64, _comp: u64) -> *mut c_void {
        std::ptr::null_mut()
    }

    #[methoddb::bind(name = "set")]
    pub fn api_client_world_set(
        &mut self,
        _entity: u64,
        _comp: u64,
        _data: *const c_void,
        _size: usize,
    ) {
    }

    #[methoddb::bind(name = "has")]
    pub fn api_client_world_has(&self, _entity: u64, _comp: u64) -> bool {
        false
    }

    #[methoddb::bind(name = "is_alive")]
    pub fn api_client_world_is_alive(&self, _entity: u64) -> bool {
        false
    }

    #[methoddb::bind(name = "spawn")]
    pub fn api_client_world_spawn(&self) -> u64 {
        0
    }

    #[methoddb::bind(name = "destroy")]
    pub fn api_client_world_destroy(&mut self, _entity: u64) {}

    #[methoddb::bind(name = "remove")]
    pub fn api_client_world_remove(&mut self, _entity: u64, _comp: u64) {}

    #[methoddb::bind(name = "get_parent")]
    pub fn api_client_world_get_parent(&self, _entity: u64) -> u64 {
        0
    }

    #[methoddb::bind(name = "set_parent")]
    pub fn api_client_world_set_parent(&mut self, _entity: u64, _parent: u64, _has_parent: bool) {}

    /// "Both" component registration lands on the server world here.
    #[methoddb::bind(name = "component_register")]
    pub fn api_client_world_component_register(
        &self,
        desc: &deerpunk_engine_ffi::ComponentRegisterDesc,
    ) -> u64 {
        let Some(reg) = crate::engine_api::components::build_component_descriptor(desc) else {
            return 0;
        };
        self.engine.world.component_init_raw(&reg)
    }

    #[methoddb::bind(name = "query")]
    pub fn api_client_world_query(
        &mut self,
        _require: &[u64],
        _exclude: &[u64],
        _out: *mut u64,
        _max: usize,
    ) -> usize {
        0
    }

    #[methoddb::bind(name = "system_register")]
    pub fn api_client_world_system_register(
        &mut self,
        _name: &str,
        _query: &str,
        _run: crate::gamelib_abi::WorldProgressSystemFn,
        _user_data: *mut c_void,
        _interval_secs: f32,
    ) -> u64 {
        0
    }

    #[methoddb::bind(name = "system_set_stage")]
    pub fn api_client_world_system_set_stage(&mut self, _system_id: u64, _stage: &str) -> i32 {
        0
    }

    #[methoddb::bind(name = "system_set_interval")]
    pub fn api_client_world_system_set_interval(
        &mut self,
        _system_id: u64,
        _interval_secs: f32,
    ) -> i32 {
        0
    }

    #[methoddb::bind(name = "register_observer")]
    pub fn api_client_world_register_observer(
        &mut self,
        _query_ptr: *mut u8,
        _query_len: usize,
        _events: u32,
        _callback_ptr: u64,
    ) -> i32 {
        0
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use std::sync::Mutex;

    extern "C" fn capture_args(
        argc: i32,
        argv: *const *const u8,
        lens: *const usize,
        user: *mut c_void,
    ) {
        let captured = unsafe { &*(user as *const Mutex<Vec<Vec<String>>>) };
        let mut args = Vec::new();
        for i in 0..argc as usize {
            unsafe {
                let slice = std::slice::from_raw_parts(*argv.add(i), *lens.add(i));
                args.push(String::from_utf8_lossy(slice).into_owned());
            }
        }
        captured.lock().unwrap().push(args);
    }

    pub(crate) fn test_ctx() -> ServerThreadCtx {
        test_ctx_with_strings(Arc::default())
    }

    pub(crate) fn test_ctx_with_strings(
        strings: Arc<deerpunk_engine_common::string_pool::StringPool>,
    ) -> ServerThreadCtx {
        let (tx, _rx) = crossbeam_channel::unbounded();
        ServerThreadCtx {
            engine: ServerEngine::with_strings(Arc::clone(&strings)),
            loopback: Default::default(),
            cvar: Arc::new(CvarSystem::new()),
            strings: Arc::clone(&strings),
            gamedir: PathBuf::new(),
            um: Default::default(),
            um_packet_scratch: Vec::new(),
            gamelib_schedule: Schedule::new(),
            signal_bus: SignalBus::with_strings(strings),
            resources: ResourceManager::new(),
            mesh_registry: MeshRegistry::new(),
            server_to_host: tx,
            enabled_flag: Arc::new(AtomicBool::new(false)),
            inspect_share: Arc::new(crate::inspector::ServerInspectShare::new()),
            phys_stats: Arc::new(PhysStatsShare::new()),
            phys_debug: Arc::new(PhysDebugShare::new()),
            phys_debug_was_on: false,
            console_commands: Vec::new(),
            inspect_world_ready: false,
            entities_delta: crate::inspector::CollectionDelta::new(),
            players_delta: crate::inspector::CollectionDelta::new(),
            pending_start_map: None,
            map_started: false,
            last_overload_warn: None,
        }
    }

    #[test]
    fn loopback_requires_provider_acceptance_before_join_and_rejects_stale_results() {
        use deerpunk_engine_server::server_net::{auth_frame, AUTH_FRAME};
        let mut ctx = test_ctx();
        ctx.engine.set_enabled(true);
        let mut client = deerpunk_engine_server::ClientNet::default();
        assert!(client.auth.register(12));
        assert!(ctx.engine.network.auth.register(12));
        let mut buf = [0; 128];
        let mut request = |ctx: &mut ServerThreadCtx| {
            ctx.connect_local("host".into());
            let packets = ctx.loopback.receive_server_packets();
            let challenge = packets[0].strip_prefix(&[AUTH_FRAME]).unwrap();
            client.auth.cancel();
            client.handle_challenge(&ctx.gamedir, challenge).unwrap();
            let (id, n) = client.auth.poll(&mut buf).unwrap().unwrap();
            assert_eq!(n, 32);
            assert!(client.auth.submit(id, b"external credential"));
            ctx.loopback
                .send_client_packet(auth_frame(client.auth.take_proof().unwrap()));
            ctx.tick_net_server(0.01);
            ctx.drain_loopback_client_packets();
            assert!(ctx.engine.players.list().is_empty());
            let (request, len) = ctx.engine.network.auth.poll(&mut buf).unwrap().unwrap();
            assert_eq!(&buf[32..len], b"external credential");
            request
        };
        let stale = request(&mut ctx);
        ctx.detach_all_players_for_disable();
        let denied = request(&mut ctx);
        assert!(!ctx.engine.network.auth.accept(stale, &[1; 16]));
        assert!(ctx.engine.network.auth.reject(denied));
        ctx.tick_net_server(0.01);
        assert!(ctx.engine.players.list().is_empty());
        assert_eq!(ctx.loopback.receive_server_packets(), [vec![AUTH_FRAME]]);
        let accepted = request(&mut ctx);
        assert!(ctx.engine.network.auth.accept(accepted, &[3; 16]));
        ctx.tick_net_server(0.01);
        let id = ctx.engine.players.get(0).unwrap().auth_id.unwrap();
        assert_eq!(&id[..4], &12u32.to_le_bytes());
        assert_eq!(&id[4..], &[3; 16]);
        assert!(ctx.engine.slots_play.is_ready(0));
        ctx.detach_all_players_for_disable();
        assert!(ctx.engine.players.list().is_empty());
    }

    #[cfg(feature = "client")]
    #[test]
    fn restoring_cmdrate_from_one_to_thirty_drains_prediction_history() {
        use deerpunk_engine_client::usercmd_channel::UsercmdChannel;
        use deerpunk_engine_common::components::TransformComponent;

        let mut ctx = test_ctx();
        ctx.engine.set_enabled(true);
        ctx.engine.players.connect_local("local");
        ctx.engine.slots_play.mark_ready(0);
        let pawn = ctx.engine.world.spawn();
        let tid = ctx.engine.world.component_init::<TransformComponent>();
        ctx.engine.players.set_entity(0, pawn);
        let mut client = UsercmdChannel::default();
        let mut packet = [0; 1 + UserCmd::MAX_BATCH * USERCMD_SIZE];
        let mut bytes = [0; USERCMD_SIZE];
        let mut refused = false;

        // 60 input frames/s, 30 server ticks/s. Keep moving throughout:
        // recovery must not depend on idling or a missed server deadline.
        for tick in 1..=120 {
            let cmdrate = if tick <= 60 { 1 } else { 30 };
            for _ in 0..2 {
                let cmd = UserCmd {
                    duration_us: 16_667,
                    axes: [1.0, 0.0, 0.0, 0.0],
                    ..Default::default()
                };
                if client.queue_timed(cmd).is_none() {
                    assert!(tick < 90, "input still refused at tick {tick}");
                    refused = true;
                }
            }
            if tick % (30 / cmdrate) == 0 {
                let n = client.flush_packet(tick as f32 / 30.0, &mut packet);
                ctx.parse_client_message(0, &packet[..n]);
            }
            ctx.engine.players.replenish_cmd_budget(1.0 / 30.0);
            while ctx.api_players_pop_usercmd(0, bytes.as_mut_ptr(), bytes.len()) == 0 {
                let cmd = UserCmd::decode(&bytes).unwrap();
                ctx.engine.world.set(
                    pawn,
                    tid,
                    TransformComponent {
                        position: glam::Vec3::X * cmd.sequence as f32,
                        ..Default::default()
                    },
                );
            }
            ctx.finish_sim_step();
            ctx.deliver_usercmd_acks();
            for packet in ctx.loopback.receive_server_packets() {
                let ack = UserCmdAckRpc::decode_packet(&packet).unwrap();
                client.set_ack(ack.ack_sequence, ack.position);
            }
            if tick >= 90 {
                assert!(client.pending_sequences().count() <= 1, "tick {tick}");
                let seq = client.incoming_acknowledged;
                assert_eq!(client.ack_position, Some([seq as f32, 0.0, 0.0]));
            }
        }
        assert!(refused, "the low packet rate must saturate the ring");
    }

    #[cfg(feature = "client")]
    #[test]
    fn stalled_input_retires_stale_prefix_and_replays_only_newer_samples() {
        use deerpunk_engine_client::usercmd_channel::UsercmdChannel;
        use deerpunk_engine_common::components::TransformComponent;
        use deerpunk_engine_common::network::{BUTTON_ATTACK, BUTTON_DUCK};

        let mut ctx = test_ctx();
        ctx.engine.set_enabled(true);
        ctx.engine.players.connect_local("local");
        ctx.engine.slots_play.mark_ready(0);
        let pawn = ctx.engine.world.spawn();
        let tid = ctx.engine.world.component_init::<TransformComponent>();
        ctx.engine.players.set_entity(0, pawn);
        let mut client = UsercmdChannel::default();
        // Half a second of pending input. A released attack must not fire.
        for i in 1..=25 {
            client
                .queue_timed(UserCmd {
                    duration_us: 20_000,
                    buttons: if i <= 15 { BUTTON_ATTACK } else { BUTTON_DUCK },
                    yaw: i as f32,
                    axes: [-1.0, 0.0, 0.0, 0.0],
                    ..Default::default()
                })
                .unwrap();
        }
        let mut buf = [0; 1 + UserCmd::MAX_BATCH * USERCMD_SIZE];
        // Lose the first window. A tail with a gap must not reset the cursor.
        client.flush_packet(0.0, &mut buf);
        for i in 1..=3 {
            let n = client.flush_packet(i as f32, &mut buf);
            ctx.parse_client_message(0, &buf[..n]);
        }
        ctx.engine.players.trim_stale_usercmds(200);
        for seq in 16..=25 {
            ctx.engine.players.replenish_cmd_budget(0.02);
            let mut bytes = [0; USERCMD_SIZE];
            assert_eq!(
                ctx.api_players_pop_usercmd(0, bytes.as_mut_ptr(), bytes.len()),
                0
            );
            let cmd = UserCmd::decode(&bytes).unwrap();
            assert_eq!(cmd.sequence, seq);
            assert_eq!(cmd.buttons, BUTTON_DUCK);
            assert_eq!((cmd.yaw, cmd.axes[0]), (seq as f32, -1.0));
        }
        ctx.engine.world.set(
            pawn,
            tid,
            TransformComponent {
                position: glam::Vec3::X,
                ..Default::default()
            },
        );
        ctx.engine
            .players
            .set_usercmd_ack_payload(0, 25, b"state")
            .unwrap();
        ctx.finish_sim_step();
        ctx.tick_replicate();
        let next = UserCmd {
            duration_us: 20_000,
            ..Default::default()
        };
        client.queue_timed(next).unwrap();
        let packets = ctx.loopback.receive_server_packets();
        let (ack, payload) = UserCmdAckRpc::decode_packet_with_payload(&packets[0]).unwrap();
        client.set_ack_with_payload(ack.ack_sequence, ack.position, payload);
        assert_eq!(client.ack_position, Some([1.0, 0.0, 0.0]));
        let mut state = [0; 5];
        assert_eq!(client.ack_payload(25, &mut state), Some(5));
        assert_eq!(&state, b"state");
        assert!(client.pending_sequences().eq([26]));
        let n = client.flush_packet(4.0, &mut buf);
        ctx.parse_client_message(0, &buf[..n]);
        assert_eq!(
            ctx.engine.players.pop_timed_usercmd(0).unwrap().sequence,
            26
        );
    }

    #[test]
    fn catch_up_keeps_one_shots_and_pairs_ack_with_last_input_not_last_pose() {
        use deerpunk_engine_common::components::TransformComponent;

        let mut ctx = test_ctx();
        ctx.engine.set_enabled(true);
        ctx.engine.players.connect_local("local");
        ctx.engine.slots_play.mark_ready(0);
        let pawn = ctx.engine.world.spawn();
        let tid = ctx.engine.world.component_init::<TransformComponent>();
        ctx.engine.players.set_entity(0, pawn);
        ctx.um.register("fire", 1).unwrap();
        for step in 1..=3_u8 {
            let pose = TransformComponent {
                position: glam::Vec3::splat(f32::from(step)),
                ..Default::default()
            };
            ctx.engine.world.set(pawn, tid, pose);
            if step <= 2 {
                let seq = u32::from(step);
                ctx.engine.players.note_consumed_usercmd(0, seq);
                ctx.engine
                    .players
                    .set_usercmd_ack_payload(0, seq, &[step])
                    .unwrap();
                ctx.um_send("fire", &[step], None).unwrap();
            }
            ctx.finish_sim_step();
        }
        ctx.tick_replicate();
        let packets = ctx.loopback.receive_server_packets();
        let [first, second, packet] = packets.as_slice() else {
            panic!("expected two shots and one ACK: {packets:?}");
        };
        assert_eq!(first[0], SVC::UserMessage as u8);
        assert_eq!(second[0], SVC::UserMessage as u8);
        assert_eq!((first.last(), second.last()), (Some(&1), Some(&2)));
        let (ack, payload) = UserCmdAckRpc::decode_packet_with_payload(packet).unwrap();
        assert_eq!((ack.ack_sequence, ack.server_tick), (2, 2));
        assert_eq!(ack.position, Some([2.0; 3]));
        assert_eq!(payload, &[2]);
    }

    /// The structured proxy path must deliver `Big World` and `42` as two
    /// arguments — no re-splitting on whitespace.
    #[test]
    fn exec_console_args_keeps_quoted_argument_intact() {
        let captured: Arc<Mutex<Vec<Vec<String>>>> = Arc::new(Mutex::new(Vec::new()));
        let mut ctx = test_ctx();
        ctx.console_commands.push(ConsoleCommand {
            name: "spawn".to_string(),
            callback: capture_args,
            user: Arc::as_ptr(&captured) as *mut c_void,
        });

        ctx.exec_console_args("spawn", &["Big World".to_string(), "42".to_string()]);

        assert_eq!(
            *captured.lock().unwrap(),
            vec![vec!["Big World".to_string(), "42".to_string()]]
        );
    }

    /// The string ABI path (`v1:cmd:execute`) still dispatches.
    #[test]
    fn exec_console_line_splits_and_dispatches() {
        let captured: Arc<Mutex<Vec<Vec<String>>>> = Arc::new(Mutex::new(Vec::new()));
        let mut ctx = test_ctx();
        ctx.console_commands.push(ConsoleCommand {
            name: "spawn".to_string(),
            callback: capture_args,
            user: Arc::as_ptr(&captured) as *mut c_void,
        });

        ctx.exec_console_line("spawn a 42");
        assert_eq!(
            *captured.lock().unwrap(),
            vec![vec!["a".to_string(), "42".to_string()]]
        );
    }
}
