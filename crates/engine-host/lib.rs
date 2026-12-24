#[cfg(feature = "client")]
use deerpunk_engine_client::client_engine::ClientEngine;
use deerpunk_engine_common::mem::{domain_scope, Domain as MemDomain};
use deerpunk_engine_common::physics::{NullPhysics, PhysicsBackend};
pub type Entity = u64;

pub mod gamelib_abi;
pub mod gamelib_system;
pub use gamelib_abi::{ScheduleSystemFn, WorldQueryCallback};

mod auth_api;
pub mod binds;
mod client_physics;
mod client_sync;
pub mod cmd;
pub mod cmd_completion;
pub mod config_io;
pub mod console;
pub mod cvar;
#[cfg(feature = "client")]
mod demo_console;
mod engine_methoddb;
#[cfg(feature = "client")]
mod fastpanel;
pub mod fs;
pub mod gameinfo;
mod hooks;
pub mod inspector;
#[cfg(feature = "client")]
mod lightgrid_api;
#[cfg(feature = "client")]
mod mem_report;
mod mesh_components;
mod mesh_upload;
pub mod move_state;
mod net_console;
mod net_tick;
mod particles_net;
mod particles_spawn;
mod physics_trace;
mod profile;
pub mod schedule;
#[cfg(feature = "client")]
mod screenshot;
mod server_ctx;
mod server_frame;
mod server_systems;
mod server_thread;
mod signal_bus;
pub mod stdin_cmd;
mod strings_api;
pub mod system_profiler;
mod voice_api;
mod world_host_api;
pub use schedule::Schedule;

#[cfg(feature = "client")]
use deerpunk_engine_ffi::audio_provider::AudioProvider;

#[cfg(feature = "client")]
pub use deerpunk_engine_client::{ClientDll, ClientInitData};
pub use deerpunk_engine_common::network::{ClientSessionPhase, SlotPlayGate};
pub use deerpunk_engine_server::{
    PlayerConnection, PlayerConnections, ServerDll, ServerEngine, ServerInitData,
};

pub mod api;
pub use api::{ComponentId, EntityId};

pub mod engine_api;
pub use deerpunk_engine_common::world;

pub use crate::cmd::CmdCallback;
use deerpunk_engine_common::network::decode_client_command_payload;
use deerpunk_engine_common::network::protocol::{CLC, SVC};
use deerpunk_engine_common::network::sound_event::{SoundPlayRpc, SoundStopRpc};
use deerpunk_engine_common::network::user_message::UserMessageRpc;
use deerpunk_engine_common::network::{UserCmd, UserCmdAckRpc};
#[cfg(feature = "client")]
pub use engine_api::ui::*;

mod net_packet_log;

pub mod net {
    pub use deerpunk_engine_server::net::*;
}
pub mod connect_auth {
    pub use deerpunk_engine_server::connect_auth::*;
}
pub mod lan {
    #[cfg(feature = "client")]
    pub use deerpunk_engine_client::lan_browser::*;
    pub use deerpunk_engine_common::network::lan::*;
}

pub mod user_messages;
pub use deerpunk_engine_common::network::{HostCommand, NetLoopback};
pub use deerpunk_engine_ffi::ResolverFn;
use std::sync::Arc;
use std::time::Duration;

#[cfg(feature = "client")]
pub mod entity_debug {
    pub use deerpunk_engine_client::entity_debug::*;
}
#[cfg(feature = "client")]
pub mod phys_debug {
    pub use deerpunk_engine_client::phys_debug::*;
}
#[cfg(feature = "client")]
pub mod demo {
    pub use deerpunk_engine_client::demo::*;
}
pub mod players {
    pub use deerpunk_engine_server::players::*;
}
pub mod server_engine {
    pub use deerpunk_engine_server::server_engine::*;
}
pub mod server_dll {
    pub use deerpunk_engine_server::server_dll::*;
}
#[cfg(feature = "client")]
pub mod client_dll {
    pub use deerpunk_engine_client::client_dll::*;
}
pub mod connection {
    pub use deerpunk_engine_common::network::{ClientSessionPhase, SlotPlayGate};
}

pub mod common {
    pub use deerpunk_engine_common::*;
}

#[cfg(feature = "dedicated-server")]
pub mod server {
    pub use deerpunk_engine_server::*;
}

#[cfg(feature = "client")]
pub mod client {
    pub use deerpunk_engine_client::*;
}

#[cfg(feature = "client")]
extern "C" fn host_frame_ui_trampoline(ctx: *mut std::ffi::c_void) {
    let host = unsafe { &mut *(ctx as *mut Host) };
    host.frame_ui();
    // Sprite binds pushed by the gamelib UI build must reach the renderer
    // before this frame's encode (same-frame draw, not one frame late).
    host.flush_screen_sprites();
}

// wgpu instance switches, applied once when the client engine is built. They
// are declared here (not by the renderer) because the renderer is constructed
// after the startup configs, when they must already be readable.
deerpunk_engine_common::cvar_def!(
    "r_wgpu_hal_labels",
    "1",
    "wgpu HAL pass labels (0 = DISCARD_HAL_LABELS: no Metal/Vulkan pass labels; saves a per-pass allocation but loses names in GPU debuggers). Startup only — the wgpu instance is created once.",
    deerpunk_engine_common::cvar_def::RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_wgpu_validation",
    "0",
    "Enable graphics API validation layers. Startup only; WGPU_VALIDATION overrides it.",
    deerpunk_engine_common::cvar_def::RENDERINFO
);
deerpunk_engine_common::cvar_def!(
    "r_wgpu_indirect_validation",
    "0",
    "Validate indirect draws and dispatches. Enable on D3D12 for correct indirect first_instance. Startup only; WGPU_VALIDATION_INDIRECT_CALL overrides it.",
    deerpunk_engine_common::cvar_def::RENDERINFO
);

/// Smoothed CPU→GPU upload rate for the `r_speeds` HUD. Fed once per rendered
/// frame (from `render_frame`), so re-drawing the panel never re-counts a
/// frame's stale profile; `mib_per_sec` uses the wall-clock time between
/// render frames (the frame's real duration, not the sim `dt`).
#[cfg(feature = "client")]
#[derive(Default)]
struct UploadRate {
    bytes_per_frame: f32,
    calls_per_frame: f32,
    mib_per_sec: f32,
    seeded: bool,
    last: Option<std::time::Instant>,
    /// Last `RenderFrameProfile::frame_seq` folded in. A surface acquire
    /// failure or GPU-skipped frame leaves the profile in place, so the
    /// sequence is unchanged and the stale frame is not averaged twice.
    last_seq: Option<u64>,
}

#[cfg(feature = "client")]
impl UploadRate {
    /// Fold one *fresh* rendered frame's payload totals in (α = 0.1). The
    /// wall-clock gap between samples is the frame's real duration.
    fn sample(&mut self, seq: u64, bytes: u64, calls: u64, now: std::time::Instant) {
        if self.last_seq == Some(seq) {
            return;
        }
        self.last_seq = Some(seq);
        let dt = self
            .last
            .replace(now)
            .map(|t| now.duration_since(t).as_secs_f32())
            .unwrap_or(0.0);
        let (bytes, calls) = (bytes as f32, calls as f32);
        let mib = if dt > 0.0 {
            bytes / (1024.0 * 1024.0) / dt
        } else {
            0.0
        };
        if !self.seeded {
            self.bytes_per_frame = bytes;
            self.calls_per_frame = calls;
            self.mib_per_sec = mib;
            self.seeded = true;
            return;
        }
        const A: f32 = 0.1;
        self.bytes_per_frame += (bytes - self.bytes_per_frame) * A;
        self.calls_per_frame += (calls - self.calls_per_frame) * A;
        self.mib_per_sec += (mib - self.mib_per_sec) * A;
    }
}

// ── Host ─────────────────────────────────────────────────────
//
// Foundation: cvar/cmd/fs/resources/mesh_registry/inspector/time — all on
//             this main-thread instance (there is NO second Host).
// Server:     [`ServerEngine`] lives on the sim thread behind the
//             [`server_ctx::ServerThreadCtx`] facade (Arcs + channels only);
//             reached from here via [`Self::server_thread`] commands and the
//             enabled mirror.
// Client:     [`client_engine`] — render/input + session (DLL, console, rep, demo).
// Glue:       `loopback` (in-process CLC/SVC queues), `net` (UDP net socket + renet), `um`.

pub struct Host {
    /// The ONE Host lives on the main thread; the server simulation
    /// ([`ServerEngine`]) runs on the sim thread through the
    /// [`server_ctx::ServerThreadCtx`] facade. No second Host exists.
    #[cfg(feature = "client")]
    pub client_engine: Option<ClientEngine>,
    /// Resolved client gamelib path, loaded by [`Self::start_client`] once the
    /// client engine exists (after the startup configs).
    client_dll_path: Option<String>,
    /// Client-side physics backend (query-only: static map colliders +
    /// capsule/ray casts for client prediction). Null until
    /// [`client_physics::attach_client_physics`] runs in `Self::start_client`.
    pub(crate) client_physics: Box<dyn PhysicsBackend>,
    /// Set once the client backend is attached; its world observers hold a
    /// raw `ctx` into the backend, so attaching twice would dangle them.
    client_physics_attached: bool,
    /// Shared listen-server wire queues (in-memory transport).
    pub loopback: Arc<NetLoopback>,
    /// Simulation thread handle (owns the server engine via the facade).
    pub(crate) server_thread: Option<server_thread::ServerThread>,
    /// Internally locked table, shared by value clones (main + sim thread).
    pub cvar: Arc<cvar::CvarSystem>,
    /// Names shared across maps, the client and the simulation thread.
    pub strings: Arc<deerpunk_engine_common::string_pool::StringPool>,
    pub cmd: cmd::CmdSystem,
    pub fs: fs::FileSystem,
    pub gameinfo: gameinfo::GameInfo,
    pub resources: deerpunk_engine_common::resource::ResourceManager,
    /// Shared mesh handles for client draw (server spawn uses the facade's).
    pub mesh_registry: deerpunk_engine_common::resource::MeshRegistry,
    /// Name → id map for custom mesh allocators registered via
    /// `v1:mesh:register_allocator`. Id `0` is reserved for the built-in
    /// slab allocator and is never stored here.
    pub mesh_allocator_names: std::collections::HashMap<String, u32>,
    /// Main-side user-message registry (client hooks; ids match the sim
    /// thread's registry by registration order).
    pub um: user_messages::UserMessageRegistry,
    pub inspector: inspector::Inspector,
    /// Gamelib / host load UI (`v1:host:loader_queue_set`).
    pub loader_queue: deerpunk_engine_common::loader_queue::LoaderQueue,
    /// Client-role blob transport (single server peer): paced send queue,
    /// reassembly, and completed blobs awaiting the gamelib.
    #[cfg(feature = "client")]
    blob_sender: deerpunk_engine_common::network::blob::BlobSender,
    #[cfg(feature = "client")]
    blob_asm: deerpunk_engine_common::network::blob::BlobAssembler,
    #[cfg(feature = "client")]
    blob_ready: deerpunk_engine_common::network::blob::BlobReadyQueue,
    pub(crate) time_secs: f32,
    /// Sound ids when no server engine is reachable (client-only host).
    next_client_sound_id: u32,
    /// Mirrored `enabled` state of the sim-thread engine (written by the
    /// facade each tick; read from the main thread without crossing over).
    server_enabled_flag: Arc<std::sync::atomic::AtomicBool>,
    /// Map-start slot count, not the cvar being edited for the next map.
    #[cfg(feature = "client")]
    solo_map: Arc<std::sync::atomic::AtomicBool>,
    #[cfg(feature = "client")]
    simulation_scale: f32,
    /// Server-world inspector snapshots (published by the sim thread).
    server_inspector_share: Arc<inspector::ServerInspectShare>,
    /// `phys_speeds` infobox feed, published by the sim thread each tick.
    server_phys_stats: Arc<server_ctx::PhysStatsShare>,
    /// `r_phys_debug` server collider wireframe, published by the sim thread.
    server_phys_debug: Arc<server_ctx::PhysDebugShare>,
    /// `--headless` (`DEERPUNK_HEADLESS=1`): hidden window; frames render only
    /// through the inspector's `frame.step`, and paused state survives a
    /// vanished tool (no auto-resume).
    headless: bool,
    audio_enabled: bool,
    /// `--inspector-port` / `--inspector-host`: bind the inspector here for
    /// this run, ahead of the `sv_inspector_*` cvars. The cvars are left as
    /// the config files set them, so a one-off flag never lands in the
    /// saved config.
    cli_inspector_port: Option<u16>,
    cli_inspector_host: Option<String>,
    /// Set by `frame.step`, cleared by `frame.resume`: the loop renders only
    /// inspector-stepped frames.
    frames_paused: bool,
    /// Set by `frame.step`, cleared by `frame.resume` (and auto-resume): the
    /// pause is held by a tool, so console work must not lift it —
    /// `frame.step { frames: 10 }` keeps meaning exactly ten frames.
    frames_stepped_by_tool: bool,
    #[cfg(feature = "client")]
    last_client_frame_start: Option<std::time::Instant>,
    /// Centralized startup state (issues #8/#15): readiness, config
    /// execution and shutdown's config-save eligibility all derive from it,
    /// so a failed/late/interrupted handshake can never reach a state where
    /// unread settings get saved over the user's configs.
    startup: StartupState,
    /// `r_speeds` HUD smoothing state; one per Host (no global storage).
    #[cfg(feature = "client")]
    upload_rate: UploadRate,
}

/// The engine's built-in backend: kira under `audio-kira`, `NullAudio`
/// otherwise. A gamelib replaces it at runtime through `v1:audio:set_provider`.
#[cfg(feature = "client")]
fn default_audio_backend(
    _locale: &deerpunk_engine_common::resource::locale::LocaleMount,
) -> Box<dyn deerpunk_engine_client::AudioBackend> {
    #[cfg(feature = "audio-kira")]
    {
        Box::new(deerpunk_engine_client_kira::KiraBackend::with_locale(
            _locale.clone(),
        ))
    }
    #[cfg(not(feature = "audio-kira"))]
    {
        Box::new(deerpunk_engine_client::NullAudio)
    }
}

#[cfg(feature = "client")]
impl Host {
    pub fn client_engine(&mut self) -> Option<&mut ClientEngine> {
        self.client_engine.as_mut()
    }

    pub fn client_engine_ref(&self) -> Option<&ClientEngine> {
        self.client_engine.as_ref()
    }

    /// Borrow the client engine and the mesh registry as disjoint mutable
    /// references (they are separate fields), so the engine can `sweep` the
    /// registry during `extract_scene_view`.
    fn split_client_registry(
        &mut self,
    ) -> (
        &mut ClientEngine,
        &mut deerpunk_engine_common::resource::MeshRegistry,
    ) {
        let ce = self.client_engine.as_mut().expect("client engine");
        (ce, &mut self.mesh_registry)
    }
}

impl Host {
    /// Exit code stored by the console `quit [code]` command; the binary
    /// applies it after [`Self::run`] when it is non-zero (every other exit
    /// path — window closed, plain `quit` — stays 0).
    pub fn quit_exit_code(&self) -> u8 {
        self.cmd.quit_exit_code()
    }

    /// Console work that keeps `--headless` iterating frames: queued command
    /// lines, a running `wait`, or at least one armed hook.
    fn console_has_work(&self) -> bool {
        self.cmd.has_pending_work() || hooks::global().has_armed_hooks()
    }

    /// `--headless` frames driven by console work instead of a tool: full
    /// frames at fixed dt = 1/60, rendered offscreen (manual stepping), GPU
    /// never skipped so `shot` captures a rendered frame. A pause held by a
    /// tool (`frame.step`) wins over console work.
    fn headless_console_stepping(&self) -> bool {
        self.headless
            && self.frames_paused
            && !self.frames_stepped_by_tool
            && self.console_has_work()
    }

    fn client_net_active(&self) -> bool {
        #[cfg(feature = "client")]
        {
            return self
                .client_engine
                .as_ref()
                .is_some_and(|c| c.network.is_active());
        }
        #[cfg(not(feature = "client"))]
        {
            false
        }
    }

    fn disconnect_all_net(&mut self) {
        if let Some(st) = &self.server_thread {
            st.send(server_thread::ServerThreadCmd::SetEnabled(false));
        }
        #[cfg(feature = "client")]
        if let Some(client) = self.client_engine.as_mut() {
            client.network.disconnect();
        }
        self.blob_net_reset();
    }

    pub fn new() -> Self {
        // Do not set_refs here: returning Self moves cvar/fs and would leave
        // dangling pointers inside cmd. Rebind in `rebind_cmd_refs` after place is stable.
        let mut resources = deerpunk_engine_common::resource::ResourceManager::new();
        // FileLoader must exist before client loads WGSL through the asset manager.
        let shader_root = std::env::var("SHADER_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|_| std::path::PathBuf::from("shaders"));
        resources.register_loader(Box::new(deerpunk_engine_common::resource::FileLoader {
            root: shader_root.clone(),
        }));
        resources.register_loader(Box::new(deerpunk_engine_common::resource::TexgenLoader));
        resources.register_loader(Box::new(deerpunk_engine_common::resource::ShaderLoader {
            root: shader_root,
        }));
        // Unconditional: release builds without `--features puffin` log
        // their absent recorder here; the gate lives in the renderer.
        deerpunk_engine_renderer::profile_ensure_started();
        // Set by the `--headless` CLI flag (see `main.rs`): hidden window,
        // frames only via the inspector's `frame.step`.
        let headless = std::env::var_os("DEERPUNK_HEADLESS").is_some();
        let loopback = Arc::new(NetLoopback::new());
        Self {
            #[cfg(feature = "client")]
            client_engine: None,
            client_dll_path: None,
            client_physics: Box::new(NullPhysics),
            client_physics_attached: false,
            loopback,
            server_thread: None,
            cvar: Arc::new(cvar::CvarSystem::new()),
            strings: Arc::default(),
            cmd: cmd::CmdSystem::new(),
            fs: fs::FileSystem::new(),
            gameinfo: gameinfo::GameInfo::from_gamedir(std::path::Path::new(".")),
            resources,
            mesh_registry: deerpunk_engine_common::resource::MeshRegistry::new(),
            mesh_allocator_names: std::collections::HashMap::new(),
            um: user_messages::UserMessageRegistry::default(),
            inspector: inspector::Inspector::new(),
            loader_queue: deerpunk_engine_common::loader_queue::LoaderQueue::default(),
            #[cfg(feature = "client")]
            blob_sender: Default::default(),
            #[cfg(feature = "client")]
            blob_asm: Default::default(),
            #[cfg(feature = "client")]
            blob_ready: Default::default(),
            time_secs: 0.0,
            next_client_sound_id: 1,
            server_enabled_flag: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            #[cfg(feature = "client")]
            solo_map: Arc::default(),
            #[cfg(feature = "client")]
            simulation_scale: 1.0,
            server_inspector_share: Arc::new(inspector::ServerInspectShare::new()),
            server_phys_stats: Arc::new(server_ctx::PhysStatsShare::new()),
            server_phys_debug: Arc::new(server_ctx::PhysDebugShare::new()),
            headless,
            audio_enabled: std::env::var_os("DEERPUNK_NOSOUND").is_none(),
            frames_paused: headless,
            frames_stepped_by_tool: false,
            #[cfg(feature = "client")]
            last_client_frame_start: None,
            cli_inspector_port: None,
            cli_inspector_host: None,
            startup: StartupState::AwaitingServerDll,
            #[cfg(feature = "client")]
            upload_rate: UploadRate::default(),
        }
    }

    /// Mirrored sim-thread `engine.enabled` (written by the facade each tick;
    /// the main thread reads it without touching the engine).
    fn listen_server_enabled(&self) -> bool {
        self.server_enabled_flag
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Forward the gamelib path to the sim thread (load + `init` happen there,
    /// against the facade ctx). Configs + inspector start on this thread once
    /// [`ServerToMain::ServerDllStarted`] arrives.
    pub fn load_server_dll(&mut self, path: &str) {
        if let Some(st) = &self.server_thread {
            st.load_dll(path.to_string());
            return;
        }
        let _ = path;
        log::error!("[host] load_server_dll: no server thread");
    }

    /// Main-thread half of the server gamelib startup: exec `{gamename}.rc`,
    /// build the client engine, run the deferred `stuffcmds`, then start the
    /// inspector WS (after `server_init` registered cvars/ums).
    pub(crate) fn finish_server_dll_startup(&mut self) {
        // A late start (after the timeout already built the client) must not
        // re-arm config saving: the client was built against defaults, not
        // the configs exec'd here (issue #8).
        self.startup.on_server_dll_started();
        // Configs run first so the client engine's `r_wgpu_*` startup cvars are
        // final; `stuffcmds` (`+map …`) needs the client gamelib's commands, so
        // it is held until the client engine has loaded it.
        #[cfg(feature = "client")]
        self.cmd.set_defer_stuffcmds(true);
        // On listen servers `map` belongs to the client gamelib. A dedicated
        // host has no client to translate the console command to StartMap.
        #[cfg(not(feature = "client"))]
        if let Some(st) = &self.server_thread {
            let tx = st.cmd_sender().clone();
            self.cmd
                .register(cmd::CommandRegistration::new("map").execute(move |ctx| {
                    let [world] = ctx.args[..] else {
                        log::warn!("usage: map <world>");
                        return;
                    };
                    let Some(start) = server_thread::MapStart::new(ctx.cmd.cvar_sys(), world, -1)
                    else {
                        log::error!("[host] invalid maxplayers");
                        return;
                    };
                    if let Err(e) = tx.send(server_thread::ServerThreadCmd::StartMap(start)) {
                        log::error!("[host] map request failed: {e}");
                    }
                }));
        }
        self.exec_game_rc();
        #[cfg(feature = "client")]
        {
            self.cmd.set_defer_stuffcmds(false);
            self.start_client();
        }
        // Dedicated: no client engine — the sim thread alone owns the game,
        // so the held `+map …` line just runs here.
        self.cmd.exec_stuffcmds();
        self.start_inspector();
    }

    /// Listen host: queue a world load on the sim thread (thread defers it
    /// until the gamelib is loaded).
    pub(crate) fn request_listen_map(&self, world: &str, seed: i64) -> i32 {
        let world = world.trim();
        if world.is_empty() {
            log::warn!("[host] start_listen_map: empty world name");
            return -1;
        }
        let Some(st) = &self.server_thread else {
            log::error!("[host] start_listen_map: no server thread");
            return -1;
        };
        let Some(start) = server_thread::MapStart::new(&self.cvar, world, seed) else {
            log::error!(
                "[host] start_listen_map '{world}': maxplayers must be an integer from 1 to 16"
            );
            return -1;
        };
        #[cfg(feature = "client")]
        {
            cvar::resume(&self.cvar);
            self.solo_map
                .store(start.max_players == 1, std::sync::atomic::Ordering::Relaxed);
        }
        log::info!("[host] start_listen_map '{world}' (main → server thread)");
        if let Err(e) = st
            .cmd_sender()
            .send(server_thread::ServerThreadCmd::StartMap(start))
        {
            log::error!("[host] start_listen_map send failed: {e}");
            return -1;
        }
        0
    }

    /// Main-thread inspector poll: one poll serves the client world
    /// synchronously and the server world via the sim-thread share.
    fn poll_server_inspector(&mut self) {
        if !self.inspector.is_running() {
            return;
        }
        let time_secs = self.time_secs;
        let resources = &self.resources;
        let ctx = inspector::InspectorRpcCtx {
            resources,
            time_secs,
            cvar: self.cvar.as_ref(),
            #[cfg(feature = "client")]
            client_engine: self.client_engine.as_ref(),
            server: &self.server_inspector_share,
        };
        self.inspector.poll(Some(ctx));
    }

    /// CmdSystem holds raw pointers into Host fields — refresh after any move.
    fn rebind_cmd_refs(&mut self) {
        let cmd = &mut self.cmd;
        let cvar = self.cvar.as_ref();
        let fs = &self.fs;
        cmd.set_refs(cvar, fs);
        #[cfg(feature = "client")]
        cmd.set_client_ref(self.client_engine.as_mut());
        #[cfg(feature = "client")]
        cmd.set_resources_ref(Some(&self.resources));
    }

    pub fn initialize(&mut self, gamedir: impl AsRef<std::path::Path>) {
        self.rebind_cmd_refs();
        self.fs.initialize();
        self.fs.set_gamedir(&gamedir);
        #[cfg(feature = "client")]
        deerpunk_ui::set_content_root(gamedir.as_ref());
        deerpunk_engine_common::resource::register_default_loaders(
            &self.resources,
            gamedir.as_ref(),
        );
        self.cvar.ensure_initialized();
        // Dedicated command lines have historically allowed WAN when UDP
        // was explicitly enabled. Configs and startup commands may override it.
        #[cfg(not(feature = "client"))]
        self.cvar.set_or_create("sv_lan", "0");
        self.cmd.initialize();
        binds::Binds::register_commands(&mut self.cmd);
        hooks::register_commands(&mut self.cmd);
        move_state::register_commands(&mut self.cmd);
        net_console::register_commands(&mut self.cmd);
        #[cfg(feature = "client")]
        cvar::register_pause(&mut self.cmd, self.solo_map.clone());
        crate::particles_net::register_commands(&mut self.cmd);
        profile::register_commands(&mut self.cmd);
        #[cfg(feature = "client")]
        demo_console::register_commands(&mut self.cmd);
        #[cfg(feature = "client")]
        mem_report::register_commands(&mut self.cmd, self.server_inspector_share.clone());
        #[cfg(feature = "client")]
        screenshot::register_commands(&mut self.cmd);
        #[cfg(feature = "client")]
        fastpanel::register_commands(&mut self.cmd);
        self.cmd.set_cmdline(std::env::args().collect());
        self.gameinfo = gameinfo::GameInfo::from_gamedir(gamedir.as_ref());
        self.cvar
            .set_or_create("gamename", &self.gameinfo.gamefolder);
        self.cvar
            .set_or_create("gamedir", &gamedir.as_ref().to_string_lossy());
        // The client engine (window + wgpu instance + renderer) and the
        // client-side runtime that needs it (window identity, UI, audio,
        // particles, physics, the client gamelib) are built by
        // [`Self::start_client`] after the startup configs run, so the
        // `r_wgpu_*` startup cvars are final.

        // Sim thread owns the server engine behind the facade; this Host
        // shares loopback/cvar and mirrors enabled state + inspector data.
        // Spawned in every build: the dedicated runtime has no client engine,
        // but the server simulation must still run.
        {
            let services = server_thread::SharedServices {
                loopback: self.loopback.clone(),
                cvar: self.cvar.clone(),
                strings: self.strings.clone(),
                enabled_flag: self.server_enabled_flag.clone(),
                inspect_share: self.server_inspector_share.clone(),
                phys_stats: self.server_phys_stats.clone(),
                phys_debug: self.server_phys_debug.clone(),
            };
            self.server_thread = Some(server_thread::ServerThread::spawn(
                gamedir.as_ref().to_path_buf(),
                services,
            ));
        }

        stdin_cmd::start();
    }

    /// Resolved client gamelib path; `Self::start_client` loads it.
    pub fn set_client_dll_path(&mut self, path: String) {
        self.client_dll_path = Some(path);
    }

    /// Build the client engine and its runtime. Runs after the startup configs
    /// (the `r_wgpu_*` startup cvars must be final) and before `stuffcmds`, so
    /// `+map` finds the client gamelib's commands.
    #[cfg(feature = "client")]
    fn start_client(&mut self) {
        if self.client_engine.is_some() {
            return;
        }
        // +map and the rest of stuffcmds need a running client. The language
        // must be known earlier, before the first font, texture or DLL loads.
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            if arg == "+ui_language" {
                if let Some(value) = args.next() {
                    self.cvar.set("ui_language", &value);
                }
            }
        }
        if self.cvar.get_bool_or("fs_mount_l10n", true) {
            let language = self.cvar.get_string("ui_language").unwrap_or_default();
            self.fs.locale = deerpunk_engine_common::resource::locale::LocaleMount::for_game(
                self.fs.gamedir(),
                &language,
            );
        }
        self.resources.set_locale(self.fs.locale.clone());
        deerpunk_ui::set_locale(self.fs.locale.clone());

        let startup = deerpunk_engine_client::client_engine::RendererStartup {
            hal_labels: self.cvar.get_bool_or("r_wgpu_hal_labels", true),
            validation: self.cvar.get_bool_or("r_wgpu_validation", false),
            indirect_validation: self.cvar.get_bool_or("r_wgpu_indirect_validation", false),
        };
        let mut client = ClientEngine::with_strings(
            &self.resources,
            startup,
            self.audio_enabled,
            Arc::clone(&self.strings),
        );
        client.fastpanel = std::mem::take(self.cmd.pending_fastpanel.get_mut());
        self.client_engine = Some(client);

        // Geometry/storage cvars are structural: apply once at init and on
        // scene reset, never per frame.
        {
            let cvar = self.cvar.clone();
            if let Some(client) = self.client_engine.as_mut() {
                client.lightgrid.apply_config(&cvar);
            }
        }

        let gamedir = self.fs.gamedir().to_path_buf();
        let title = self.gameinfo.window_title().to_string();
        let icon = self.gameinfo.icon_path(&gamedir);
        {
            let client = self.client_engine.as_mut().unwrap();
            client.apply_window_identity(&title, icon.as_deref());
        }
        self.register_internal_components();

        // UI runtime before gamelib so `v1:ui:*` works from server_init.
        let gamedir_ui = self.fs.resolve_ui_dir();
        {
            let client = self.client_engine.as_mut().unwrap();
            client.init_ui(gamedir_ui);
            if self.audio_enabled {
                client.set_audio_backend(
                    default_audio_backend(&self.fs.locale),
                    &gamedir,
                    &self.resources,
                );
            }
        }
        self.rebind_cmd_refs();

        // Client physics backend before any gamelib DLL loads: the DLL's
        // first `v1:physics:*` calls and its `PhysCollider` component
        // registration need the observers attached to the client world.
        client_physics::attach_client_physics(self);

        if let Some(path) = self.client_dll_path.take() {
            self.load_client_dll(&path);
        }

        // Engine particle effects load AFTER the client gamelib inits: a
        // `collide_world` effect is a hard load error without a registered
        // `WorldCollider`, and the gamelib registers it in `client_init`
        // (`v1:particles:set_world_collider`).
        if let Some(client) = self.client_engine.as_mut() {
            client.init_particles_catalog(&gamedir);
        }
    }

    /// The client engine is built by `Self::finish_server_dll_startup` once
    /// the server gamelib has started and the startup configs have run, so the
    /// frame loop cannot begin before that handshake. A server gamelib that
    /// never starts still leaves the client built here (as the old eager
    /// construction did), minus the configs it could not read.
    pub fn wait_client_ready(&mut self) {
        #[cfg(feature = "client")]
        {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while self.client_engine.is_none() {
                self.rebind_cmd_refs();
                self.drain_server_to_host();
                if self.client_engine.is_some() {
                    break;
                }
                if !matches!(self.startup, StartupState::AwaitingServerDll) {
                    // Load already failed (issue #8): stop waiting, build the
                    // client without configs and keep the process usable.
                    log::warn!("[host] building the client engine without configs");
                    self.start_client();
                    break;
                }
                if std::time::Instant::now() >= deadline {
                    // Delayed startup (issue #8): the client runs, but the
                    // configs it was built against were never read, so
                    // shutdown must never save them back.
                    self.startup.on_handshake_timeout();
                    self.start_client();
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        }
    }

    /// `--inspector-port` / `--inspector-host` from the command line (either
    /// may be absent). It wins over the `sv_inspector_*` cvars at start.
    pub fn set_cli_inspector(&mut self, port: Option<u16>, host: Option<String>) {
        self.cli_inspector_port = port;
        self.cli_inspector_host = host;
    }

    /// Start inspector WS using current cvars (after configs / stuffcmds).
    pub fn start_inspector(&mut self) {
        // Runtime/definition descriptors must be registered on the Host that
        // owns the listening inspector — this single Host — right before the
        // bind (one registration pass; collection ids replace by id).
        self.inspector
            .register_collection(deerpunk_inspector_protocol::CollectionDescriptor {
                id: "assets".into(),
                label: "Assets".into(),
                group: deerpunk_inspector_protocol::CollectionGroup::Runtime,
                modes: vec![
                    deerpunk_inspector_protocol::CollectionMode::List,
                    deerpunk_inspector_protocol::CollectionMode::Get,
                ],
                id_field: "index".into(),
                nested_in: None,
            });
        self.inspector
            .register_collection(deerpunk_inspector_protocol::CollectionDescriptor {
                id: "systems".into(),
                label: "Frame profile".into(),
                group: deerpunk_inspector_protocol::CollectionGroup::Runtime,
                modes: vec![deerpunk_inspector_protocol::CollectionMode::List],
                id_field: "name".into(),
                nested_in: None,
            });
        #[cfg(feature = "client")]
        self.inspector
            .register_collection(deerpunk_inspector_protocol::CollectionDescriptor {
                id: "audio_events".into(),
                label: "Audio Events".into(),
                group: deerpunk_inspector_protocol::CollectionGroup::Runtime,
                modes: vec![
                    deerpunk_inspector_protocol::CollectionMode::List,
                    deerpunk_inspector_protocol::CollectionMode::Get,
                ],
                id_field: "index".into(),
                nested_in: None,
            });
        self.inspector
            .register_collection(deerpunk_inspector_protocol::CollectionDescriptor {
                id: "players".into(),
                label: "Players".into(),
                group: deerpunk_inspector_protocol::CollectionGroup::Runtime,
                modes: vec![
                    deerpunk_inspector_protocol::CollectionMode::List,
                    deerpunk_inspector_protocol::CollectionMode::Get,
                ],
                id_field: "index".into(),
                nested_in: None,
            });
        self.inspector
            .register_collection(deerpunk_inspector_protocol::CollectionDescriptor {
                id: "methoddb".into(),
                label: "MethodDB".into(),
                group: deerpunk_inspector_protocol::CollectionGroup::Definitions,
                modes: vec![
                    deerpunk_inspector_protocol::CollectionMode::List,
                    deerpunk_inspector_protocol::CollectionMode::Get,
                ],
                id_field: "index".into(),
                nested_in: None,
            });
        // The command-line endpoint wins over whatever the configs put in the
        // `sv_inspector_*` cvars.
        let port = self
            .cli_inspector_port
            .or_else(|| {
                self.cvar
                    .get_string("sv_inspector_port")
                    .and_then(|s| s.parse::<u16>().ok())
            })
            .unwrap_or(9000);
        let host = self
            .cli_inspector_host
            .clone()
            .or_else(|| self.cvar.get_string("sv_inspector_host"))
            .unwrap_or_else(|| "127.0.0.1".into());
        self.inspector.start(&host, port);
    }

    fn register_internal_components(&mut self) {
        use deerpunk_engine_common::components::*;
        use deerpunk_engine_common::physics::Collider;
        let register = |w: &deerpunk_engine_common::world::World| {
            deerpunk_engine_common::scene::register_engine_prefab_appliers(w);
            deerpunk_engine_common::scene::register_engine_component_inspect(w);
            w.component_init::<Terrain>();
            w.component_init::<TerrainSplatMaterial>();
            w.component_init::<Collider>();
            w.component_init::<ParticleEmitter>();
        };
        // Server-world registration happens on the sim thread
        // (`ServerThreadCtx::setup`); this registers the client world.
        #[cfg(feature = "client")]
        if let Some(client) = self.client_engine.as_mut() {
            let cvar = self.cvar.clone();
            client.world.set_log_registrations(move || {
                cvar.get_bool_or(crate::cvar::ECS_LOG_REGISTRATION, false)
            });
            register(&client.world);
        }
        #[cfg(not(feature = "client"))]
        {
            let _ = &register;
        }
    }

    pub fn method_db(&self) -> engine_api::engine_api::MethodDB {
        engine_api::engine_api::MethodDB::new()
    }

    /// Exec `{gamedir}/{gamename}.rc`. Fallback: configs + stuffcmds if missing.
    pub fn exec_game_rc(&self) {
        let name = self.gameinfo.gamefolder.as_str();
        if name.is_empty() {
            log::warn!("[host] gamename empty — fallback configs + stuffcmds");
            config_io::exec_startup(&self.cmd, &self.fs);
            self.cmd.execute_command("stuffcmds");
            return;
        }
        let rel = format!("{name}.rc");
        let path = self.fs.resolve_path(&rel);
        if path.is_file() {
            log::info!("[host] exec {}", path.display());
            self.cmd.exec_script_file(&rel);
        } else {
            log::warn!(
                "[host] {} missing — fallback configs + stuffcmds",
                path.display()
            );
            config_io::exec_startup(&self.cmd, &self.fs);
            self.cmd.execute_command("stuffcmds");
        }
    }

    #[cfg(feature = "client")]
    pub fn load_client_dll(&mut self, path: &str) {
        let ctx_ptr = self as *mut Host as *mut u8;
        let db = self.method_db();
        let resolver = db.into_resolver();

        match ClientDll::load(path) {
            Ok(client) => {
                unsafe {
                    client.init(ctx_ptr, resolver);
                }
                let engine = self.client_engine.as_mut().unwrap();
                engine.dll = Some(client);
                engine.world.log_registration_summary("client");
                log::info!("client DLL loaded: {}", path);
            }
            Err(e) => {
                log::error!("client DLL load failed: {e}");
            }
        }
    }

    #[cfg(not(feature = "client"))]
    pub fn load_client_dll(&mut self, _path: &str) {}

    /// Gamelib `v1:audio:set_provider` — swap the client audio backend for
    /// the DLL's provider. A null pointer restores the engine default.
    /// Returns whether a working backend ended up installed.
    #[cfg(feature = "client")]
    pub fn install_audio_provider(&mut self, provider: *const AudioProvider) -> bool {
        if !self.audio_enabled {
            return provider.is_null();
        }
        if self.client_engine.is_none() {
            return false;
        }
        let gamedir = self.fs.gamedir().to_path_buf();
        if provider.is_null() {
            if let Some(client) = self.client_engine.as_mut() {
                client.set_audio_backend(
                    default_audio_backend(&self.fs.locale),
                    &gamedir,
                    &self.resources,
                );
            }
            return true;
        }
        // One deref here; the adapter copies the vtable and never touches the
        // caller's memory again.
        let provider_backend = Box::new(deerpunk_engine_client::GamelibAudio::new(unsafe {
            *provider
        }));
        if let Some(client) = self.client_engine.as_mut() {
            client.set_audio_backend(provider_backend, &gamedir, &self.resources);
        }
        let ready = self
            .client_engine
            .as_ref()
            .is_some_and(|client| client.audio_backend_ready());
        if !ready {
            log::warn!("[host] audio provider init failed — restoring the default backend");
            if let Some(client) = self.client_engine.as_mut() {
                client.set_audio_backend(
                    default_audio_backend(&self.fs.locale),
                    &gamedir,
                    &self.resources,
                );
            }
        }
        ready
    }

    /// Client finished **init** (`SVC::InitDone`) — listen (channel) or UDP.
    pub(crate) fn client_in_play(&self) -> bool {
        #[cfg(feature = "client")]
        return matches!(
            self.client_engine.as_ref().map(|c| c.join_phase),
            Some(ClientSessionPhase::Play)
        );
        #[cfg(not(feature = "client"))]
        false
    }

    /// Full client ECS + stream + render resource flush (disconnect / closehost / reconnect).
    #[cfg(feature = "client")]
    fn flush_client_scene(&mut self) {
        let cvar = self.cvar.clone();
        if let Some(client) = self.client_engine.as_mut() {
            client.network.auth.cancel();
            // Disconnect / map change must never leave a voice_playfile
            // running into the next session.
            if let Some(voice) = client.voice.as_mut() {
                voice.stop_file();
                voice.reset_budget();
            }
            client.lightgrid.apply_config(&cvar);
            client.flush_client_scene(&mut self.mesh_registry);
            deerpunk_engine_client::draw_material_resolve::invalidate_all_draw_material_handles(
                client,
            );
            deerpunk_engine_client::draw_material_resolve::resolve_all_draw_materials(
                client,
                &self.resources,
            );
            if let Some(ref dll) = client.dll {
                unsafe {
                    dll.scene_flushed();
                }
            }
        }
    }

    /// Сервер готов — host подключает клиента как `connect localhost`, но через Channel.
    pub fn on_server_activated(&mut self) {
        log::info!("[host] server activated");
        #[cfg(feature = "client")]
        self.connect_to_server_inprocess();
    }

    /// То же, что консольный `connect localhost`, без UDP (S2C/C2S = [`Channel`]).
    #[cfg(feature = "client")]
    pub fn connect_to_server_inprocess(&mut self) {
        if self.client_engine.is_none() {
            log::warn!("[net] connect inprocess: no client host");
            return;
        }
        if !self.listen_server_enabled() {
            log::warn!("[net] connect inprocess: server not running");
            return;
        }
        if self.client_net_active() {
            log::warn!("[net] connect inprocess: already UDP client");
            return;
        }
        self.client_engine.as_mut().unwrap().join_phase = ClientSessionPhase::Init;
        deerpunk_ui::set_client_in_game(false);
        self.flush_client_scene();
        let name = self.gameinfo.window_title().to_string();
        log::info!("[net] connect inprocess (server thread)");
        if let Some(st) = &self.server_thread {
            st.send(server_thread::ServerThreadCmd::ConnectLocal(name));
        }
        self.drain_loopback_from_server();
    }

    pub fn set_server_enabled(&mut self, on: bool) {
        #[cfg(feature = "client")]
        if self.client_engine.is_some() {
            if !on {
                self.solo_map
                    .store(false, std::sync::atomic::Ordering::Relaxed);
                cvar::resume(&self.cvar);
                if let Some(client) = self.client_engine.as_mut() {
                    client.join_phase = ClientSessionPhase::Idle;
                    client.stop_haptics();
                }
                deerpunk_ui::set_client_in_game(false);
                self.flush_client_scene();
            }
            if on {
            } else {
                if self.client_net_active() {
                    self.disconnect_all_net();
                }
            }
            if let Some(st) = &self.server_thread {
                st.send(server_thread::ServerThreadCmd::SetEnabled(on));
            }
        }
    }

    /// Local listen client joins the running server (channel hop to the sim
    /// thread, which also runs join init + catchup).
    pub fn connect_local_client(&mut self) {
        #[cfg(not(feature = "client"))]
        {
            log::info!("[players] connect_local skipped (no client feature)");
        }
        #[cfg(feature = "client")]
        {
            self.connect_to_server_inprocess();
        }
    }

    pub fn disconnect_local_client(&mut self) {
        #[cfg(feature = "client")]
        if let Some(c) = self.client_engine.as_mut() {
            c.join_phase = ClientSessionPhase::Idle;
            c.network.auth.cancel();
            if let Some(voice) = c.voice.as_mut() {
                voice.stop_file();
            }
        }
        self.blob_net_reset();
        #[cfg(feature = "client")]
        deerpunk_ui::set_client_in_game(false);
    }

    /// Drop all client-role blob transport state (disconnect / map change).
    pub fn blob_net_reset(&mut self) {
        #[cfg(feature = "client")]
        {
            self.blob_sender.cancel_all();
            self.blob_asm.cancel_all();
            self.blob_ready.clear();
        }
    }

    /// Legacy FFI — kept for ABI compatibility. The albedo atlas is now
    /// uploaded by the gamelib via `renderer.upload_texture_raw`; this just
    /// flushes lightmaps on the server world (dedicated tools) and returns
    /// the last gamelib-uploaded slot (always 0 in the new path).
    #[cfg(feature = "client")]
    fn flush_pending_albedos(&mut self) -> u32 {
        let world_ptr: *const deerpunk_engine_common::world::World =
            if let Some(client) = self.client_engine.as_ref() {
                &client.world
            } else {
                return 0;
            };
        let _ = unsafe { self.flush_pending_albedos_world(&*world_ptr) };
        self.client_engine
            .as_mut()
            .map(|c| c.last_atlas_slot)
            .unwrap_or(0)
    }

    /// Legacy hook (no-op). Albedo/lightmap upload is via material URIs in gamelib.
    #[cfg(feature = "client")]
    pub fn flush_pending_albedos_world(
        &mut self,
        _world: &deerpunk_engine_common::world::World,
    ) -> u32 {
        // Lightmaps and albedo atlases are uploaded via material `_Lightmap` / `_BaseMap` URIs
        // (`MaterialStore::attach_lightmaps_from_asset`, gamelib loader). Kept for call sites.
        0
    }

    #[cfg(not(feature = "client"))]
    fn flush_pending_albedos(&mut self) -> u32 {
        0
    }

    #[cfg(feature = "client")]
    fn drain_ui_commands(&mut self) {
        let log_cmds = self.cvar.get_bool_or("ui_log_commands", false);
        for line in deerpunk_ui::drain_commands() {
            // Hover/select SFX (`s_play`) fire on every mouse-over; never worth logging.
            if log_cmds && !line.trim_start().starts_with("s_play") {
                log::info!("[ui] cmd: {line}");
            }
            self.cmd.add_command(line);
        }
        self.cmd.tick();
    }

    #[cfg(not(feature = "client"))]
    fn drain_ui_commands(&mut self) {}

    /// Consume sim-thread → main messages: gamelib command names get a
    /// main-console PROXY that forwards the typed line back over `ExecCmd`
    /// (the real handler runs on the sim thread — old `main_cmd_proxy`
    /// semantics); the DLL-started message runs configs + starts the
    /// inspector. FIFO ordering guarantees proxies register before
    /// `finish_server_dll_startup` execs configs/stuffcmds.
    fn drain_server_to_host(&mut self) {
        let msgs = match self.server_thread.as_ref() {
            Some(st) => st.server_to_host_rx().try_iter().collect::<Vec<_>>(),
            None => return,
        };
        for msg in msgs {
            match msg {
                server_ctx::ServerToMain::RegisterProxyCommand(name) => {
                    let Some(st) = self.server_thread.as_ref() else {
                        continue;
                    };
                    let tx = st.cmd_sender().clone();
                    let cmd_name = name.clone();
                    self.cmd
                        .register(crate::cmd::CommandRegistration::new(name.clone()).execute(
                            move |ctx| {
                                // Structured args: the sim thread must see
                                // `Big World` as one argument, not re-split.
                                let line = if ctx.args.is_empty() {
                                    cmd_name.clone()
                                } else {
                                    format!("{} {}", cmd_name, ctx.args.join(" "))
                                };
                                log::info!("[host] main → server thread: {line}");
                                let _ = tx.send(server_thread::ServerThreadCmd::ExecCmd {
                                    name: cmd_name.clone(),
                                    args: ctx.args.iter().map(|s| (*s).to_string()).collect(),
                                });
                            },
                        ));
                }
                server_ctx::ServerToMain::ServerDllStarted => {
                    log::info!("[host] server gamelib started — exec configs + inspector");
                    self.finish_server_dll_startup();
                }
                server_ctx::ServerToMain::ServerDllFailed(err) => {
                    // Missing DLL / ABI mismatch (issue #8): stop waiting on
                    // the handshake now instead of silently starting after
                    // the timeout with unread configs.
                    self.startup.on_server_dll_failed(err);
                }
            }
        }
    }

    pub fn frame(&mut self, delta_time: f32) {
        // The console's frame clock, exactly once per game frame. stdin and
        // UI commands are serviced at the top of the loop, every iteration
        // (paused or not); draining them here as well ran that pass twice a
        // frame.
        self.cmd.advance_frame();
        {
            let _g = system_profiler::scope("frame.logic");
            let _g = system_profiler::scope("host.cmd");
            self.rebind_cmd_refs();
            self.drain_server_to_host();
            self.time_secs += delta_time.max(0.0);
            #[cfg(feature = "client")]
            self.drain_pending_demo_cmds();
        }

        // Console input before gamelib so open console eats keys for freecam/etc.
        // Nuklear draw runs later in [`Self::frame_ui`].
        #[cfg(feature = "client")]
        {
            let _g = system_profiler::scope("host.console");
            if let Some(client) = self.client_engine.as_mut() {
                client.console.tick_input(&self.cvar, &mut client.input);
                let cons_open = console::Console::visible(&self.cvar);
                client.set_console_open(cons_open);
                let fp_open = deerpunk_engine_client::fastpanel::Fastpanel::visible(&self.cvar);
                client.set_fastpanel_open(fp_open);
                binds::global().tick(&client.input, &self.cmd, cons_open);
                // Feed the analog move/look channels: the `bindaxis` bindings
                // are resolved here, once per frame, from the current pad state.
                client.set_joystick_enabled(self.cvar.get_bool_or("in_joystick", true));
                if cons_open {
                    // `tick` already cleared the held keys; keep the analog
                    // contribution at zero too.
                    client.input.set_joy_look(0.0, 0.0);
                } else {
                    let ax = binds::global().axis_values(&client.input);
                    move_state::set_analog_axes([ax.move_forward, ax.move_side, ax.move_up]);
                    client.input.set_joy_look(ax.look_yaw, ax.look_pitch);
                }
            }
        }

        #[cfg(feature = "client")]
        {
            let _g = system_profiler::scope("host.net");
            self.tick_net_client(delta_time);
            let solo = self.solo_map.load(std::sync::atomic::Ordering::Relaxed)
                && self.listen_server_enabled()
                && !self.client_net_active()
                && self
                    .client_engine
                    .as_ref()
                    .is_some_and(|c| c.demo_player.is_none());
            self.simulation_scale = if solo {
                cvar::simulation_scale(&self.cvar)
            } else {
                1.0
            };
        }

        {
            let _g = system_profiler::scope("host.replicate");
            #[cfg(feature = "client")]
            if self.client_engine.as_mut().unwrap().demo_player.is_some() {
                self.tick_demo_playback(delta_time);
            } else {
                self.sync_client_world();
                self.demo_record_view_frame();
            }
            #[cfg(not(feature = "client"))]
            self.sync_client_world();
        }

        #[cfg(feature = "client")]
        let simulation_dt = delta_time * self.simulation_scale;

        // Client physics: flush colliders applied by this frame's replication
        // into the query structure before the gamelib frame casts (zero-dt
        // step, no integration — the client has no dynamic bodies).
        #[cfg(feature = "client")]
        {
            let _g = system_profiler::scope("client.physics_flush_replicate");
            if let Some(client) = self.client_engine.as_ref() {
                self.client_physics.prepare(&client.world, 0.0);
            }
            client_physics::flush_client_physics(self);
        }

        #[cfg(feature = "client")]
        {
            let _g = system_profiler::scope("client.dll");
            if let Some(client) = self.client_engine.as_mut() {
                client.clear_game_debug();
                if let Some(ref dll) = client.dll {
                    unsafe {
                        dll.frame(simulation_dt);
                    }
                }
            }
        }

        // Apply PTT release and menu suppression before encoding or sending.
        #[cfg(feature = "client")]
        {
            let frames = self
                .client_engine
                .as_mut()
                .and_then(|c| {
                    let voice = c.voice.as_mut()?;
                    voice.update_budget(&mut c.network, || {
                        self.cvar.get_f32_or("voice_bitrate", 0.) as i32
                    });
                    voice.pump();
                    Some(voice.take_outbox())
                })
                .unwrap_or_default();
            for (sequence, pkt) in frames {
                if let Some(packet) =
                    deerpunk_engine_common::network::encode_clc_voice_packet(sequence, &pkt)
                {
                    self.send_clc_packet(packet);
                }
            }
            // Blob chunks AFTER voice: the token bucket caps them well below
            // the per-frame control traffic, at a wall-clock rate independent
            // of fps. Not in play → drop any leftovers (disconnect / map).
            if self.client_in_play() {
                let packets = self.blob_sender.take_packets(std::time::Instant::now());
                for packet in packets {
                    self.send_clc_packet(packet);
                }
            } else if !self.blob_sender.is_empty() || !self.blob_asm.is_empty() {
                self.blob_net_reset();
            }
        }

        #[cfg(feature = "client")]
        {
            let _g = system_profiler::scope("client.ecs");
            if let Some(client) = self.client_engine.as_mut() {
                client.tick_world(simulation_dt);
            }
        }

        // Client physics: flush colliders created during the gamelib frame
        // (and observer events flushed by the simulate above) so the next
        // frame's casts see them.
        #[cfg(feature = "client")]
        {
            let _g = system_profiler::scope("client.physics_flush_ecs");
            client_physics::flush_client_physics(self);
        }

        // Inspector WS: client world served synchronously, server world from
        // the sim-thread share.
        {
            let _g = system_profiler::scope("client.inspector");
            let _m = domain_scope(MemDomain::Inspector);
            self.poll_server_inspector();
        }

        #[cfg(feature = "client")]
        {
            let _g = system_profiler::scope("client.post_frame");
            if let Some(client) = self.client_engine.as_mut() {
                if let Some(ref dll) = client.dll {
                    unsafe {
                        dll.post_frame(simulation_dt);
                    }
                }
            }
        }

        // Once per main-thread frame: close the rate window when a second has
        // elapsed and count this frame for the per-frame averages.
        deerpunk_engine_common::mem::tick(std::time::Instant::now());
        deerpunk_engine_common::mem::mark_frame(deerpunk_engine_common::mem::Domain::Client);
    }

    /// Drain screen sprites accumulated from `v1:ui:screen_sprite` binds into
    /// the renderer. The game-frame trampoline calls this right after the
    /// gamelib UI build, before the frame's encode, so same-frame pushes draw.
    #[cfg(feature = "client")]
    pub fn flush_screen_sprites(&mut self) {
        if let Some(client) = self.client_engine.as_mut() {
            client.flush_screen_sprites();
        }
    }

    /// Nuklear overlays — call from the renderer during `host_ui_begin_frame` … `host_ui_end_frame`.
    #[cfg(feature = "client")]
    pub fn frame_ui(&mut self) {
        if let Some(client) = self.client_engine.as_ref() {
            client.gamelib_ui_build_frame(0.0);
        }
        if !deerpunk_engine_renderer::HOST_UI_ENABLED {
            return;
        }
        // Host Nuklear build/draw-data preparation is CPU UI work; the gamelib
        // UI above stays under the untagged `Client` label (DLL heap).
        let _m = domain_scope(MemDomain::Ui);
        let show_fps = self.cvar.get_usize_or("cl_showfps", 0) != 0
            || self.cvar.get_usize_or("r_showfps", 0) != 0;
        let show_pos = self.cvar.get_usize_or("cl_showpos", 0) as i32;
        let net_show = self.cvar.get_usize_or("net_show", 0) as i32;
        let view = self.local_client_entity().and_then(|pawn| {
            self.client_engine.as_ref().and_then(|c| {
                deerpunk_engine_client::camera_util::read_local_view_stamp(&c.world, pawn)
            })
        });
        let local_client_ent = self.local_client_entity();
        let net_hud = if net_show > 0 {
            Some(self.net_hud_info(net_show))
        } else {
            None
        };
        let r_speeds = self.cvar.get_usize_or("r_speeds", 0) as i32;
        let render_hud = if r_speeds > 0 {
            Some(self.render_hud_info(r_speeds))
        } else {
            None
        };
        let phys_hud = if self.cvar.get_usize_or("phys_speeds", 0) != 0 {
            Some(self.phys_hud_lines())
        } else {
            None
        };
        let lightgrid_hud = if self.cvar.get_usize_or("r_lightgridspeeds", 0) != 0 {
            let camera_eye = self
                .local_client_entity()
                .and_then(|pawn| {
                    self.client_engine.as_ref().and_then(|c| {
                        deerpunk_engine_client::camera_util::active_world_camera_pose(
                            &c.world,
                            Some(pawn),
                        )
                    })
                })
                .map(|(eye, _)| [eye.x, eye.y, eye.z]);
            Some(self.lightgrid_hud_lines(camera_eye))
        } else {
            None
        };
        // `sv_showsystems`: server ECS-systems section. The server thread
        // records only while the cvar is on; lines are None until the first
        // tick completed.
        let systems_lines = if self.cvar.get_bool_or("sv_showsystems", false) {
            let tickrate = crate::net_tick::server_tickrate(&self.cvar);
            let tps = self
                .server_inspector_share
                .perf_snapshot()
                .and_then(|(_, report)| report["tps"].as_f64());
            crate::server_systems::infobox_lines(tickrate, tps)
        } else {
            None
        };

        let Some(client) = self.client_engine.as_mut() else {
            return;
        };
        client.draw_console(&self.cvar, &self.cmd);
        client.fastpanel.tick_draw(&self.cvar, &self.cmd);
        let (view_yaw, view_pitch) = view.map(|v| (v.yaw(), v.pitch())).unwrap_or((0.0, 0.0));
        let view_pose = deerpunk_engine_client::camera_util::active_world_camera_pose(
            &client.world,
            local_client_ent,
        );
        let compass_frame = if self.cvar.get_usize_or("cl_showcompass", 0) != 0 {
            view_pose.and_then(|(_, rotation)| {
                deerpunk_engine_client::compass::prepare(rotation, client.renderer_mut())
            })
        } else {
            None
        };
        let fps_lines = client
            .fps_counter
            .lines(self.last_client_frame_start.filter(|_| show_fps));
        deerpunk_engine_client::infobox::tick(
            fps_lines,
            show_pos,
            &client.world,
            local_client_ent,
            view_yaw,
            view_pitch,
            view_pose,
            net_hud.as_ref(),
            render_hud.as_deref(),
            phys_hud.as_deref(),
            systems_lines.as_deref(),
            lightgrid_hud.as_deref(),
            compass_frame,
        );

        // Network alert renders regardless of the debug HUD cvars.
        let fp_rect = if deerpunk_engine_client::fastpanel::Fastpanel::visible(&self.cvar) {
            client.fastpanel.last_rect()
        } else {
            None
        };
        deerpunk_engine_client::infobox::connection_alert(
            client.network.connection_warning(),
            client.low_tickrate.as_deref(),
            fp_rect,
        );

        let r_showalloc = self.cvar.get_usize_or("r_showalloc", 0) as i32;
        if r_showalloc > 0 {
            deerpunk_engine_client::mesh_alloc_debug::tick(r_showalloc, client.renderer());
        }
    }

    /// Mirrored client-world entity for the local player (if any).
    #[cfg(feature = "client")]
    fn local_client_entity(&self) -> Option<u64> {
        let client = self.client_engine.as_ref()?;
        client.rep.view_entity()
    }

    #[cfg(feature = "client")]
    pub fn client_set_view_net_id(&mut self, net_id: u16) {
        self.client_engine
            .as_mut()
            .unwrap()
            .rep
            .set_view_net_id(net_id);
    }

    /// Send a registered UserMessage (`slot = None` → broadcast remotes).
    pub fn um_send(&mut self, name: &str, data: &[u8], slot: Option<u32>) -> Result<(), String> {
        let Some(msg_id) = self.um.id_of(name) else {
            return Err(format!("user message '{name}' not registered"));
        };
        let rpc = UserMessageRpc::new(msg_id, data.to_vec());
        let pkt = rpc.to_packet();
        match slot {
            None => self.deliver_s2c_broadcast(&[pkt]),
            Some(s) => self.deliver_s2c_to_slot(s, &[pkt]),
        }
        Ok(())
    }

    fn dispatch_user_message(&mut self, rpc: &UserMessageRpc) {
        self.um.invoke_hooks(rpc);
    }

    fn dispatch_user_message_packet(&mut self, packet: &[u8]) {
        let Some(payload) = packet.strip_prefix(&[SVC::UserMessage as u8]) else {
            return;
        };
        let Some(rpc) = UserMessageRpc::decode(payload) else {
            log::warn!("[um] bad UserMessage packet");
            return;
        };
        self.dispatch_user_message(&rpc);
    }

    fn local_client_in_play(&self) -> bool {
        self.client_in_play()
    }

    /// S2C to one slot: UDP or in-process [`Channel`].
    fn deliver_s2c_to_slot(&mut self, slot: u32, packets: &[Vec<u8>]) {
        if packets.is_empty() {
            return;
        }
        // Main host: local channel only; UDP delivery happens on the sim
        // thread (facade deliver path).
        let via = format!("s2c slot={slot} local");
        for p in packets {
            net_packet_log::log_s2c_out(&self.cvar, &via, p);
        }
        for p in packets {
            self.loopback.send_server_packet(p.clone());
        }
    }

    /// Play-phase replication to all clients in **play** (UDP + local channel).
    pub(crate) fn deliver_s2c_broadcast(&mut self, packets: &[Vec<u8>]) {
        if packets.is_empty() {
            return;
        }
        for p in packets {
            net_packet_log::log_s2c_out(&self.cvar, "s2c broadcast", p);
        }
        if self.local_client_in_play() {
            for p in packets {
                self.loopback.send_server_packet(p.clone());
            }
        }
    }

    /// `phys_speeds` infobox block from the sim-thread snapshot (empty until
    /// the sim thread published one — e.g. server disabled or not started).
    #[cfg(feature = "client")]
    fn phys_hud_lines(&self) -> Vec<String> {
        let stats = self.server_phys_stats.snapshot();
        // Never-published default (no server / disabled): hide the block
        // instead of showing a zeroed one.
        if stats.total_bodies == 0 && stats.total_ms == 0.0 {
            return Vec::new();
        }
        let mut lines = Vec::new();
        lines.push(format!(
            "phys: {} awake / {} bodies  step {:.2} ms (bp {:.2} np {:.2} sol {:.2})",
            stats.awake_bodies,
            stats.total_bodies,
            stats.total_ms,
            stats.broad_phase_ms,
            stats.narrow_phase_ms,
            stats.solver_ms
        ));
        for b in &stats.top_bodies {
            lines.push(format!(
                "  ent {}: |v| {:.1} u/s  |w| {:.1} rad/s  z={:.1}",
                b.entity, b.lin_speed, b.ang_speed, b.z
            ));
        }
        lines
    }

    /// `r_lightgridspeeds` infobox block; `r_lightgridinfo` adds the chunk
    /// and slots under the active camera.
    #[cfg(feature = "client")]
    fn lightgrid_hud_lines(&self, camera_eye: Option<[f32; 3]>) -> Vec<String> {
        let Some(client) = self.client_engine.as_ref() else {
            return Vec::new();
        };
        let stats = client.lightgrid.stats();
        let mut lines = vec![format!(
            "lightgrid: {} chunks  {} layers  {} probes  {} nodes ({} const/{} dense)  {:.1} KiB ({} quant / {} exact)",
            stats.chunks,
            stats.layers,
            stats.probes,
            stats.nodes,
            stats.constant_nodes,
            stats.dense_nodes,
            stats.total_bytes() as f64 / 1024.0,
            stats.quantized_layers,
            stats.layers - stats.quantized_layers,
        )];
        if self.cvar.get_usize_or("r_lightgridinfo", 0) != 0 {
            if let Some(eye) = camera_eye {
                let coord = client.lightgrid.chunk_at(eye);
                let slots = client
                    .lightgrid
                    .chunk_slots(coord)
                    .iter()
                    .map(|s| s.to_string())
                    .collect::<Vec<_>>()
                    .join(" ");
                lines.push(format!(
                    "  cam chunk {} {} {}  slots [{}]  ({:.1} {:.1} {:.1})",
                    coord.x, coord.y, coord.z, slots, eye[0], eye[1], eye[2],
                ));
            }
        }
        lines
    }

    #[cfg(feature = "client")]
    fn net_hud_info(&self, level: i32) -> deerpunk_engine_client::infobox::NetHudInfo {
        let st = if self.client_net_active() {
            self.client_engine.as_ref().unwrap().network.hud_stats()
        } else {
            deerpunk_engine_server::net::NetHudStats {
                role: "server",
                connected: self.listen_server_enabled(),
                ..Default::default()
            }
        };
        let mut lines = Vec::new();
        lines.push(format!(
            "net: {}{}  in {:.0} B/s  out {:.0} B/s",
            st.role,
            if st.connected { "" } else { " (down)" },
            st.bytes_in_per_sec,
            st.bytes_out_per_sec
        ));
        if st.role == "client" || st.remote_clients > 0 {
            lines.push(format!("rtt: {:.0} ms", st.rtt_ms));
        }
        let _ = st;
        let _ = level;
        deerpunk_engine_client::infobox::NetHudInfo { lines }
    }

    #[cfg(feature = "client")]
    fn render_hud_info(&self, level: i32) -> Vec<String> {
        let Some(client) = self.client_engine.as_ref() else {
            return Vec::new();
        };
        let renderer = client.renderer();
        let p = renderer.frame_profile();
        let registry = &client.shader_registry;
        let mut lines = Vec::new();

        // GPU + VRAM.
        lines.push(renderer.adapter_label());
        let budget_mb = self.cvar.get_f32_or("r_vram_budget_mb", 1024.0);
        lines.push(renderer.vram_progress_line((budget_mb as u64).max(1) * 1024 * 1024));

        let s = &p.speeds_hud;
        lines.push(format!(
            "dip {}  shaders {}  tris {}",
            s.dip_count, s.shader_bind, s.frame_total_tris
        ));
        lines.push(format!(
            "cmds pass {} bind {} vb {} ib {} indirect {}",
            s.render_passes, s.bind_groups, s.vertex_binds, s.index_binds, s.indirect_draws
        ));
        let t = s.texture_pages;
        lines.push(format!(
            "tex pages {}  slots {}/{}  switches {}  rebuilds {}",
            t.pages, t.used, t.capacity, t.switches, t.rebuilds
        ));
        // Post-cull truth (GPU readback, one frame late): what the indirect
        // draws actually emitted — `batches` counts multi-draws with ≥ 1
        // command (the shader bins that drew) — vs the plan-level counters
        // above. Hidden when the frame had no indirect plan (no GPU cull).
        if p.mesh_stats.indirect_commands > 0 {
            lines.push(format!(
                "drawn tris {}  batches {}  inst {}  (plan cand {}, 1 frame late)",
                s.drawn_tris, s.drawn_batches, s.drawn_commands, p.scene_candidates
            ));
        }
        lines.push(format!(
            "vis inst {}  occluders {}  lights w{} d{} s{}",
            s.visible_instances,
            s.visible_occluders,
            s.visible_world_lights,
            s.visible_dyn_lights,
            s.visible_sun_lights
        ));

        if level >= 2 {
            lines.push(renderer.vram_breakdown_line());
            lines.push(format!(
                "render {:.2} ms (extract {:.2} + encode {:.2})",
                p.extract_ms + p.total_encode_ms,
                p.extract_ms,
                p.total_encode_ms
            ));
            lines.extend(deerpunk_engine_renderer::frame::format_graph_speeds_lines(
                p,
            ));
            // CPU→GPU upload rate (tracked payload bytes only): per-frame,
            // smoothed MiB/s over rendered frames, and write calls/frame. Two
            // rows: the infobox panel is a fixed 420px (~60 columns) and
            // clips longer labels.
            let rate = &self.upload_rate;
            lines.push(format!(
                "upload {:.1} KiB/frame  {:.2} MiB/s  {:.2} calls/frame",
                rate.bytes_per_frame / 1024.0,
                rate.mib_per_sec,
                rate.calls_per_frame
            ));
            lines.push("  (CPU→GPU payload)".to_string());
            // GPU frame time from device timestamps; the percentage is
            // explicitly the 16.7 ms 60 Hz frame budget, not utilization.
            match p.gpu_ms {
                Some(ms) => lines.push(format!(
                    "gpu {:.2} ms  ({:.0}% of 16.7 ms 60 Hz budget)",
                    ms,
                    ms / 16.667 * 100.0
                )),
                None => lines.push("gpu n/a (no timestamp readback)".to_string()),
            }
        }
        if level >= 3 {
            let eg = &p.extract_gpu;
            lines.push(format!(
                "extract sync {:.2} (unchanged {}) body {:.2} post {:.2} mat {:.2}  scene ins {} upd {} del {} slots {} skinned {} terrain {}",
                eg.sync_world_ms,
                eg.sync_world_unchanged,
                eg.extractor_ms,
                eg.post_ms,
                eg.resolve_ms,
                eg.scene_inserts,
                eg.scene_updates,
                eg.scene_removes,
                eg.scene_slots,
                eg.skinned_draws,
                eg.terrain_draws,
            ));
            let up = renderer.scene_upload_stats();
            lines.push(format!(
                "scene slots: {}  upload {}+{} B",
                up.slots, up.meta_bytes, up.geo_bytes
            ));
            lines.push(format!(
                "{}x{}  mesh {} idx~{}  spr {} hud {}",
                p.width,
                p.height,
                p.mesh_draws,
                p.mesh_index_count,
                p.sprite_instances,
                p.hud_instances,
            ));
            lines.push(format!(
                "cluster CPU {:.2} ms  primary lights {} pairs {}",
                p.cluster_ms, p.cluster_lights, p.cluster_indices
            ));
            let zero_cmds = p.scene_candidates.saturating_sub(p.scene_visible);
            lines.push(format!(
                "scene total→visible {}/{} (zero cmds {zero_cmds}) hiz-occluded {} (same-frame GPU cull; counters 1 frame behind)",
                p.scene_visible, p.scene_candidates, p.scene_occluded
            ));
            lines.push(format!(
                "transparent sort {} {} geos {:.2} ms",
                p.transparent_sort_mode, p.transparent_sorted, p.transparent_sort_ms
            ));
            lines.push(format!(
                "uploads {} (cached {})  finish {:.2} submit {:.2} present {:.2}",
                p.mesh_gpu_uploads,
                p.mesh_gpu_cached,
                p.encoder_finish_ms,
                p.queue_submit_ms,
                p.after_present_ms
            ));
            let (particles, groups) = client.particle_stats();
            lines.push(format!(
                "particles {particles}  groups {groups}  upload {} B",
                p.particle_upload_bytes
            ));
            let tui = &p.tonemap_ui;
            let (exposure, target_exposure, _) = renderer.auto_exposure_stats();
            let exposure_mode = if renderer.exposure_override_active() {
                "fixed"
            } else {
                "auto"
            };
            lines.push(format!(
                "tonemap_ui: chain {:.2} cap {:.2} sync {:.2} draw {:.2} blit {:.2}  exposure {} {:.3}→{:.3}",
                tui.chain_ms,
                tui.capture_ms,
                tui.ui_sync_ms,
                tui.ui_draw_ms,
                tui.ui_blit_ms,
                exposure_mode,
                exposure,
                target_exposure
            ));
            // GPU timestamp breakdown, fixed graph order (prepass, Hi-Z, AO,
            // mesh, post); a pass the backend did not timestamp reads n/a.
            // Wrapped to ≤3 groups per row: the 5 groups don't fit the fixed
            // 420px (~60 column) infobox on one line.
            let pass_ms: Vec<String> = p
                .gpu_pass_ms
                .iter()
                .zip(system_profiler::GPU_PASSES)
                .map(|(ms, name)| match ms {
                    Some(ms) => format!("{name} {ms:.2}"),
                    None => format!("{name} n/a"),
                })
                .collect();
            for (i, row) in pass_ms.chunks(3).enumerate() {
                let head = if i == 0 {
                    "gpu passes: "
                } else {
                    "            "
                };
                lines.push(format!("{head}{}", row.join("  ")));
            }
        }
        if level >= 4 {
            let m = &p.mesh_stats;
            lines.push(format!(
                "mesh: batches={} cmds={} submitted(arena)={} casters={}",
                m.indirect_batches, m.indirect_commands, m.draws_submitted, m.caster_commands
            ));
            let textures = renderer.texture_count();
            lines.push(format!("tex pool: {textures} textures"));
            for bin in &m.shader_bins {
                let path =
                    if bin.shader_id == deerpunk_engine_renderer::gpu_scene::SHADER_TERRAIN_SPLAT {
                        "internal://terrain_splat".to_string()
                    } else {
                        registry
                            .path_for_id(bin.shader_id)
                            .unwrap_or("?")
                            .to_string()
                    };
                lines.push(format!(
                    "  id={} draws={} tris~{}  {}",
                    bin.shader_id, bin.draws, bin.tris, path
                ));
            }
        }
        lines
    }

    fn drain_loopback(&mut self) {
        // Host commands only on the main thread; client CLC packets drain on
        // the sim thread (facade tick).
        self.drain_loopback_host_commands();
    }

    fn drain_loopback_host_commands(&mut self) {
        for cmd in self.loopback.drain_host_commands() {
            match cmd {
                HostCommand::LoadMap(name) => {
                    log::info!("[loopback] LoadMap {name}");
                    let _ = self.request_listen_map(&name, -1);
                }
                HostCommand::StopServer => {
                    log::info!("[loopback] stop server");
                    if let Some(st) = &self.server_thread {
                        st.send(server_thread::ServerThreadCmd::SetEnabled(false));
                    }
                    self.set_server_enabled(false);
                    move_state::clear();
                }
                HostCommand::InprocessConnect => {
                    self.on_server_activated();
                }
            }
        }
    }

    /// Client → server CLC (UserCmd, ClientCommand, …).
    #[cfg(feature = "client")]
    pub(crate) fn send_clc_packet(&mut self, packet: Vec<u8>) {
        let via = if self.client_net_active() {
            "c2s udp"
        } else {
            "c2s local"
        };
        crate::net_packet_log::log_clc_out(&self.cvar, via, &packet);
        if self.client_net_active() {
            if !self.client_in_play() {
                return;
            }
            self.client_engine
                .as_mut()
                .unwrap()
                .network
                .send_c2s(packet);
            return;
        }
        if !self.client_in_play() || !self.listen_server_enabled() {
            return;
        }
        self.loopback.send_client_packet(packet);
    }

    pub fn alloc_sound_id(&mut self) -> u32 {
        let id = self.next_client_sound_id;
        self.next_client_sound_id = self.next_client_sound_id.wrapping_add(1);
        if self.next_client_sound_id == 0 {
            self.next_client_sound_id = 1;
        }
        id
    }

    pub fn queue_sound_packet(&mut self, packet: Vec<u8>) {
        self.loopback.send_server_packet(packet);
    }

    #[cfg(feature = "client")]
    fn sync_server_sound_origins(&mut self) {
        if !self.audio_enabled {
            return;
        }
        let Some(client) = self.client_engine.as_mut() else {
            return;
        };
        let pending = client.server_loops_with_net_id();
        let t_id = client
            .world
            .component_init::<deerpunk_engine_common::components::TransformComponent>();
        let mut updates = Vec::new();
        for (sound_id, net_id) in pending {
            let Some(ent) = client.rep.client_of_net(net_id) else {
                continue;
            };
            let ptr = client.world.get_raw(ent, t_id)
                as *const deerpunk_engine_common::components::TransformComponent;
            if ptr.is_null() {
                continue;
            }
            updates.push((sound_id, unsafe { &*ptr }.position.to_array()));
        }
        for (sound_id, origin) in updates {
            client.set_server_loop_origin(sound_id, origin);
        }
    }

    #[cfg(feature = "client")]
    fn apply_sound_play_packet(&mut self, packet: &[u8]) {
        let Some((_cmd, payload)) = packet.split_first() else {
            return;
        };
        let Some(rpc) = SoundPlayRpc::decode(payload) else {
            log::warn!("[net] SoundPlay decode failed");
            return;
        };
        let Some(client) = self.client_engine.as_mut() else {
            return;
        };
        client.audio_apply_play(&rpc);
    }

    #[cfg(feature = "client")]
    fn apply_sound_stop_packet(&mut self, packet: &[u8]) {
        let Some((_cmd, payload)) = packet.split_first() else {
            return;
        };
        let Some(rpc) = SoundStopRpc::decode(payload) else {
            log::warn!("[net] SoundStop decode failed");
            return;
        };
        let Some(client) = self.client_engine.as_mut() else {
            return;
        };
        client.audio_apply_stop(rpc.sound_id);
    }

    /// GS-style: one match for every SVC the local client can see.
    #[cfg(feature = "client")]
    fn parse_server_message(&mut self, packet: &[u8]) {
        net_packet_log::log_s2c_in(&self.cvar, "client", packet);
        let Some(&cmd) = packet.first() else {
            return;
        };
        let Some(svc) = SVC::from_u8(cmd) else {
            log::warn!("[cl] unknown SVC cmd={cmd}");
            return;
        };
        match svc {
            SVC::Nop => {}
            SVC::Bad => log::warn!("[cl] SVC::Bad"),
            SVC::SoundPlay if self.audio_enabled => self.apply_sound_play_packet(packet),
            SVC::SoundStop if self.audio_enabled => self.apply_sound_stop_packet(packet),
            SVC::SoundPlay | SVC::SoundStop => {}
            SVC::FieldTable
            | SVC::SpawnPrefab
            | SVC::StreamIn
            | SVC::NetDelta
            | SVC::StreamUpdate
            | SVC::NetDestroy
            | SVC::StreamOut
            | SVC::PrefabDef => {
                let Some(client) = self.client_engine.as_mut() else {
                    return;
                };
                let gamedir = self.fs.gamedir().to_path_buf();
                let _ = client.apply_replication_packet(
                    &mut self.mesh_registry,
                    &gamedir,
                    &self.resources,
                    packet,
                );
            }
            SVC::UserMessage => self.dispatch_user_message_packet(packet),
            SVC::UserCmdAck => {
                let Some((rpc, payload)) = UserCmdAckRpc::decode_packet_with_payload(packet) else {
                    log::warn!("[cl] bad UserCmdAck");
                    return;
                };
                let Some(client) = self.client_engine.as_mut() else {
                    return;
                };
                client.usercmd_channel.set_ack_with_payload(
                    rpc.ack_sequence,
                    rpc.position,
                    payload,
                );
            }
            SVC::ServerPerf => {
                let Some(stats) =
                    deerpunk_engine_common::network::ServerPerfRpc::decode(&packet[1..])
                else {
                    log::warn!("[cl] bad SVC::ServerPerf");
                    return;
                };
                if let Some(client) = self.client_engine.as_mut() {
                    if client.join_phase == ClientSessionPhase::Play {
                        client.low_tickrate = (stats.target > 0.0).then(|| {
                            format!(
                                "{:.0}/{:.0} TPS  {:.2} ms/tick",
                                stats.tps, stats.target, stats.tick_ms
                            )
                        });
                    }
                }
            }
            SVC::InitDone => {
                let client = self.client_engine.as_mut().unwrap();
                if !client.rep.has_field_table() {
                    log::error!("[net] join rejected: missing or invalid replication dictionary");
                    client.network.disconnect();
                    self.disconnect_local_client();
                    return;
                }
                client.low_tickrate = None;
                client.join_phase = ClientSessionPhase::Play;
                deerpunk_ui::set_client_in_game(true);
                log::info!("[net] init done → play");
            }
            SVC::ParticlesEmit => self.apply_particles_emit_packet(packet),
            SVC::BlobChunk => {
                let Some(body) = packet.get(1..) else {
                    return;
                };
                let now = std::time::Instant::now();
                let Some((id, index, total, total_len, payload)) =
                    deerpunk_engine_common::network::blob::decode_blob_chunk_body(body)
                else {
                    log::warn!("[cl] bad SVC::BlobChunk");
                    return;
                };
                match self
                    .blob_asm
                    .feed(now, id, index, total, total_len, payload)
                {
                    Some(deerpunk_engine_common::network::blob::BlobFeed::Completed(blob)) => {
                        self.blob_ready.push(0, id, blob);
                    }
                    Some(_) => {}
                    None => log::warn!("[cl] blob chunk rejected id={id}"),
                }
            }
            SVC::Voice => {
                let Some(voice) = self.client_engine.as_mut().and_then(|c| c.voice.as_mut()) else {
                    return;
                };
                let Some(body) = deerpunk_engine_client::voice::svc_voice_body(packet) else {
                    log::warn!("[cl] bad SVC::Voice len={}", packet.len());
                    return;
                };
                voice.push_svc_voice_body(body);
            }
        }
    }

    /// Client post-net-apply dispatch: spawn the burst in the local sim.
    #[cfg(feature = "client")]
    fn apply_particles_emit_packet(&mut self, packet: &[u8]) {
        let Some((_cmd, payload)) = packet.split_first() else {
            return;
        };
        let Some(rpc) = particles_net::ParticlesEmitRpc::decode(payload) else {
            log::warn!("[net] ParticlesEmit decode failed");
            return;
        };
        let Some(client) = self.client_engine.as_mut() else {
            return;
        };
        client.spawn_particles_burst(&rpc.effect, rpc.pos, rpc.vel, &rpc.payload);
    }

    /// Record (if active) then [`Self::parse_server_message`].
    #[cfg(feature = "client")]
    fn apply_local_s2c(&mut self, packet: &[u8]) {
        if packet.is_empty() {
            return;
        }
        // Transport control never reaches game parsers, packet logs or recordings.
        if let Some(body) = packet.strip_prefix(&[deerpunk_engine_server::server_net::AUTH_FRAME]) {
            let client = self.client_engine.as_mut().unwrap();
            if client.join_phase == ClientSessionPhase::Init {
                let result = if body.is_empty() {
                    Err("server rejected the connection".to_owned())
                } else {
                    client.network.handle_challenge(self.fs.gamedir(), body)
                };
                if let Err(e) = result {
                    log::warn!("[net] authentication failed: {e}");
                    client.network.disconnect();
                    self.disconnect_local_client();
                } else {
                    // Loopback is pumped even while headless rendering is paused.
                    // The local provider must reply without waiting for a game frame.
                    self.send_auth_proof();
                }
            }
            return;
        }
        // Demo play feeds parse directly — never re-record.
        if self.client_engine.as_mut().unwrap().demo_player.is_none() {
            let t = self.time_secs;
            if let Some(w) = self.client_engine.as_mut().unwrap().demo_writer.as_mut() {
                if let Err(e) = w.write_svc(t, packet) {
                    log::warn!("[demo] write: {e}");
                }
            }
        }
        self.parse_server_message(packet);
    }

    #[cfg(feature = "client")]
    fn demo_record_view_frame(&mut self) {
        let Some(pawn) = self.local_client_entity() else {
            return;
        };
        let client = self.client_engine.as_ref().unwrap();
        let Some(view) =
            deerpunk_engine_client::camera_util::read_local_view_stamp(&client.world, pawn)
        else {
            return;
        };
        let t = self.time_secs;
        let dv = demo::DemoView {
            yaw: view.yaw(),
            pitch: view.pitch(),
            roll: view.roll(),
            eye_height: view.eye_height,
            fov_y: view.fov_y,
        };
        let Some(w) = self.client_engine.as_mut().unwrap().demo_writer.as_mut() else {
            return;
        };
        if let Err(e) = w.write_view(t, dv) {
            log::warn!("[demo] view write: {e}");
        }
    }

    #[cfg(feature = "client")]
    fn tick_demo_playback(&mut self, dt: f32) {
        let packets = {
            let Some(player) = self.client_engine.as_mut().unwrap().demo_player.as_mut() else {
                return;
            };
            player.tick(dt)
        };
        for packet in &packets {
            self.parse_server_message(packet);
        }
        if let Some(client) = self.client_engine.as_ref() {
            let world = &client.world as *const deerpunk_engine_common::world::World;
            let s = unsafe { self.flush_pending_albedos_world(&*world) };
            if s != 0 {
                self.client_engine.as_mut().unwrap().last_atlas_slot = s;
            }
        }
        let pawn = self.local_client_entity();
        if let Some(client) = self.client_engine.as_mut() {
            if let (Some(v), Some(pawn)) =
                (client.demo_player.as_ref().and_then(|p| p.last_view), pawn)
            {
                deerpunk_engine_client::local_view::stamp_view_on_entity(
                    &client.world,
                    pawn,
                    deerpunk_engine_client::client_engine::LocalViewStamp::from_demo_view(v),
                );
            }
        }
        let finished = self
            .client_engine
            .as_ref()
            .and_then(|c| c.demo_player.as_ref())
            .map(|p| p.finished())
            .unwrap_or(false);
        if finished {
            println!("[demo] finished");
            self.demo_stop();
        }
    }

    /// Wait only for the remainder of the frame interval. Sharing the previous
    /// start keeps separate step requests and transitions to live play capped.
    #[cfg(feature = "client")]
    fn pace_client_frame(&mut self) -> std::time::Instant {
        let fps = self.cvar.get_usize_or(cvar::CLIENT_MAX_FPS, 0) as u64;
        if let Some(last_start) = self.last_client_frame_start.filter(|_| fps != 0) {
            let interval = Duration::from_nanos(1_000_000_000_u64.div_ceil(fps));
            deerpunk_engine_common::deadline::sleep_until(last_start + interval);
        }
        let start = std::time::Instant::now();
        self.last_client_frame_start = Some(start);
        start
    }

    /// Dedicated runtime frame loop: no window, GPU or audio device. The sim
    /// thread ticks the server engine at its own fixed rate; this loop only
    /// services console input, sim→host messages and the inspector until
    /// `quit` (or a fatal sim-thread exit) ends the process.
    #[cfg(not(feature = "client"))]
    pub fn run(&mut self) {
        let mut last_time = std::time::Instant::now();
        loop {
            if self.cmd.quit_requested() {
                break;
            }
            if let Some(st) = &self.server_thread {
                if !st.is_running() {
                    log::error!("[host] server thread died; shutting down");
                    self.cmd.request_quit_with_code(1);
                    break;
                }
            }
            stdin_cmd::drain(&self.cmd);
            self.drain_loopback();
            let now = std::time::Instant::now();
            let dt = now.duration_since(last_time).as_secs_f32();
            last_time = now;
            self.frame(dt);
            // A failed initial load (missing DLL / ABI mismatch) leaves
            // nothing to simulate: exit instead of idling forever.
            if matches!(self.startup, StartupState::Failed(_)) {
                log::error!("[host] server gamelib startup failed; exiting");
                self.cmd.request_quit_with_code(1);
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(4));
        }
        self.shutdown();
    }

    #[cfg(feature = "client")]
    pub fn run(&mut self) {
        if self.client_engine.is_none() {
            return;
        }

        deerpunk_engine_common::world::install_panic_hook(
            &self.client_engine.as_ref().unwrap().world,
        );

        self.client_engine.as_mut().unwrap().init_extractor();

        let mut last_time = std::time::Instant::now();
        loop {
            system_profiler::begin_frame();
            let iteration_start = std::time::Instant::now();

            {
                let _g = system_profiler::scope("frame.bootstrap");
                stdin_cmd::drain(&self.cmd);
                // A pending capture (`shot` readback, `profile <frames>` capture
                // window) keeps the command stream frozen
                // (`CmdSystem::hold_for_capture`) until the frame loop has
                // written the file or dropped the capture.
                #[cfg(feature = "client")]
                let pending_capture =
                    crate::screenshot::has_pending_capture() || profile::has_pending();
                #[cfg(not(feature = "client"))]
                let pending_capture = profile::has_pending();
                self.cmd.set_capture_hold(pending_capture);
                self.drain_ui_commands();
                self.drain_loopback();

                let cons_open = self.cvar.get_bool_or("cl_console_show", false);
                if let Some(ce) = self.client_engine.as_mut() {
                    let ui_open = ce.ui_controller.any_visible();
                    ce.set_text_input_active(cons_open || ui_open);
                }

                self.client_engine
                    .as_mut()
                    .unwrap()
                    .set_audio_volume(self.cvar.get_f32_or("s_volume", 1.0));

                let packets = self.loopback.receive_server_packets();
                for packet in packets {
                    self.apply_local_s2c(&packet);
                }
            }

            if self.cmd.quit_requested() {
                // `shot <file>; quit` must still write the file: the console
                // `shot` captures the NEXT rendered frame, so keep rendering
                // until the pending readback lands (or is dropped by its
                // timeout) before exiting.
                self.flush_pending_capture();
                system_profiler::end_frame();
                break;
            }

            // Sample SDL input only after both the presentation queue and the FPS
            // cap let us start. Inspector steps own their own clock and never present.
            let client = self.client_engine.as_mut().unwrap();
            let paced_start = if !self.headless
                && !self.frames_paused
                && client.renderer().low_latency_enabled()
                && !client.should_skip_gpu()
            {
                let _g = system_profiler::scope("frame.low_latency_wait");
                client.prepare_low_latency_frame();
                Some(self.pace_client_frame())
            } else {
                None
            };

            {
                let _g = system_profiler::scope("frame.poll");
                let client = self.client_engine.as_mut().unwrap();
                if !client.poll_events() {
                    client.discard_pending_present();
                    system_profiler::end_frame();
                    break;
                }
            }

            // Control requests (`cmd.execute` / `frame.step` / `frame.resume`)
            // need the whole `Host` mutable — executed between frames here.
            self.run_inspector_jobs();

            if self.frames_paused {
                // A vanished tool no longer holds the pause (`--headless`
                // itself stays paused, but console work may drive frames).
                if self.headless && !self.inspector.has_clients() {
                    self.frames_stepped_by_tool = false;
                }
                // Console work keeps `--headless` iterating full frames.
                if !self.headless_console_stepping() {
                    // Paused iterations do not run `frame()`: keep what it
                    // does between frames going — sim-thread messages (the
                    // DLL-started handshake that starts the inspector,
                    // console proxies) and the inspector poll for replies
                    // and snapshots.
                    if !self.headless && !self.inspector.has_clients() {
                        // The tool that stepped has vanished — do not leave
                        // the game frozen (`--headless` stays paused on
                        // purpose).
                        self.resume_frames();
                    } else {
                        self.rebind_cmd_refs();
                        self.drain_server_to_host();
                        self.poll_server_inspector();
                        // The admission deadline runs on the server's wall clock.
                        if self.client_net_active() && !self.client_in_play() {
                            self.tick_net_client(
                                iteration_start.duration_since(last_time).as_secs_f32(),
                            );
                        }
                        last_time = iteration_start;
                        std::thread::sleep(std::time::Duration::from_millis(2));
                        system_profiler::end_frame();
                        continue;
                    }
                }
            }

            let console_stepping = self.headless_console_stepping();
            let render_pipeline = self.cvar.get_usize_or("cl_render_thread", 0);
            if let Some(client) = self.client_engine.as_mut() {
                client.set_render_pipeline(render_pipeline);
                // Console-driven `--headless` frames render offscreen like
                // inspector-stepped frames.
                if console_stepping {
                    client.renderer_mut().set_manual_stepping(true);
                }
            }
            // Console-driven `--headless` frames render offscreen like
            // inspector-stepped frames — the hidden window must not skip GPU
            // there (screenshots ride on the captures).
            let skip_gpu = !console_stepping
                && self
                    .client_engine
                    .as_ref()
                    .is_some_and(|client| client.should_skip_gpu());
            if skip_gpu {
                let _g = system_profiler::scope("frame.occluded");
                if let Some(client) = self.client_engine.as_mut() {
                    client.discard_pending_present();
                }
            }

            let now = paced_start.unwrap_or_else(|| self.pace_client_frame());
            // Headless console frames keep the same fixed dt as inspector steps.
            let dt = if console_stepping {
                1.0 / 60.0
            } else {
                now.duration_since(last_time).as_secs_f32()
            };
            last_time = now;
            self.frame(dt);

            if skip_gpu {
                std::thread::sleep(std::time::Duration::from_millis(16));
                system_profiler::end_frame();
                continue;
            }

            let rendered = self.render_frame(dt, render_pipeline);

            if !rendered || self.cmd.quit_requested() {
                if self.cmd.quit_requested() {
                    self.flush_pending_capture();
                }
                break;
            }
        }

        self.shutdown();
        #[cfg(feature = "tracy")]
        deerpunk_engine_renderer::tracy_shutdown();
    }

    /// Render frames until a pending one-shot screenshot readback lands
    /// (`shot <file>; quit` must still write the file — the capture rides
    /// the next rendered frame). Frames run at the fixed stepped dt, offscreen
    /// in `--headless`. `false` = no pending capture (nothing rendered).
    #[cfg(feature = "client")]
    fn flush_pending_capture(&mut self) -> bool {
        let mut flushed = false;
        while crate::screenshot::has_pending_capture() {
            system_profiler::begin_frame();
            if let Some(client) = self.client_engine.as_mut() {
                // The hidden `--headless` window must not present; a windowed
                // run renders to its (still alive) window.
                client.renderer_mut().set_manual_stepping(self.headless);
            }
            // Fixed dt: a slow encode must not fast-forward the sim.
            let _ = self.pace_client_frame();
            self.frame(1.0 / 60.0);
            let render_pipeline = self.cvar.get_usize_or("cl_render_thread", 0);
            let rendered = self.render_frame(1.0 / 60.0, render_pipeline);
            if !rendered {
                // The window/render loop is gone; frame_tick drops the
                // capture with a warning instead.
                break;
            }
            flushed = true;
        }
        flushed
    }

    /// Render half of one loop iteration, from the pipelined-submit wait down
    /// to `system_profiler::end_frame` (the game frame itself ran in
    /// [`Self::frame`]). Returns whether the frame rendered (`tick_inner`
    /// reports the window going away).
    ///
    /// Manual stepping ([`Self::run_step_job`]) calls this directly: with
    /// `set_manual_stepping` the renderer never acquires or presents the
    /// swapchain, so the same path renders offscreen.
    #[cfg(feature = "client")]
    fn render_frame(&mut self, real_dt: f32, render_pipeline: usize) -> bool {
        let dt = real_dt * self.simulation_scale;
        // Throughput mode overlaps submit with the game frame. Low-latency
        // mode normally drained it before input; both paths need the profile.
        if render_pipeline >= 1 {
            {
                let _g = system_profiler::scope("frame.render_wait");
                let _m = domain_scope(MemDomain::Render);
                if let Some(client) = self.client_engine.as_mut() {
                    client.pipelined_submit_wait();
                }
            }
            if let Some(client) = self.client_engine.as_mut() {
                let _g = system_profiler::scope("frame.render_profile");
                let _m = domain_scope(MemDomain::Render);
                let profile = client.renderer().frame_profile();
                deerpunk_engine_client::render_gpu_log::log_frame(&self.cvar, profile);
                system_profiler::ingest_render_profile(profile);
            }
        }

        {
            let _g = system_profiler::scope("frame.render_setup");
            let _m = domain_scope(MemDomain::Render);
            let client = self.client_engine.as_mut().unwrap();
            deerpunk_engine_client::render_sync::apply_renderer_cvars(&self.cvar, client);
            // Cvar-driven shader permutations: refresh the values the
            // registry's `define=NAME:cvar` bindings read; the client's
            // extract compiles newly active variants before the next draw.
            client.shader_registry.sync_cvars(&self.cvar);
            client.advance_time(dt);
            // `r_speeds` level gates GPU timestamp queries for this frame's
            // encode (only ≥ 2 timestamps; the HUD reads the readback).
            client
                .renderer_mut()
                .set_gpu_timing_level(self.cvar.get_usize_or("r_speeds", 0));
        }
        {
            let _g = system_profiler::scope("host.sound_origins");
            self.sync_server_sound_origins();
        }
        {
            let _g = system_profiler::scope("client.pre_render");
            if let Some(ref dll) = self.client_engine.as_mut().unwrap().dll {
                unsafe {
                    dll.pre_render(dt);
                }
            }
        }
        // Pending timed usercmds retry even with no further send_usercmd
        // calls (last input lost); rate-gated, no-op when nothing pending.
        #[cfg(feature = "client")]
        self.flush_usercmd_packet();
        if self.cvar.get_usize_or("cl_predict", 1) != 0 {
            let smooth = self.cvar.get_f32_or("cl_smoothtime", 0.12);
            let nosmooth = self.cvar.get_usize_or("cl_nosmooth", 0) != 0;
            let view_smooth = self.cvar.get_f32_or("cl_viewsmooth", 18.0);
            {
                let _g = system_profiler::scope("client.local_sim");
                if let Some(client) = self.client_engine.as_mut() {
                    client
                        .local_sim
                        .tick_display(dt, smooth, nosmooth, view_smooth);
                }
            }
            if let Some(ent) = self.local_client_entity() {
                let _g = system_profiler::scope("client.stamp_simorg");
                self.client_engine
                    .as_mut()
                    .unwrap()
                    .stamp_simorg_on_entity(ent);
            }
            // Jank diagnosis: simorg feet vs camera-display position
            // (matches the game's `[mvdbg]` line; toggle `cl_move_debug 1`).
            if self.cvar.get_usize_or("cl_move_debug", 0) != 0 {
                if let Some(client) = self.client_engine.as_ref() {
                    let sim = &client.local_sim;
                    println!(
                        "[mvdbg-cam] dt {dt:.4} feet {:.3} {:.3} {:.3} display {:.3} {:.3} {:.3}",
                        sim.feet.x,
                        sim.feet.y,
                        sim.feet.z,
                        sim.display.x,
                        sim.display.y,
                        sim.display.z,
                    );
                }
            }
        }

        let view_ent = self.client_engine.as_mut().unwrap().rep.view_entity();
        let draw_world = self.cvar.get_usize_or("r_drawworld", 1) != 0;
        // Particle pass local ambient gate (`r_lightgrid`), read live each frame.
        self.client_engine
            .as_mut()
            .unwrap()
            .set_lightgrid_enabled(self.cvar.get_bool_or("r_lightgrid", true));
        let scene = {
            let _g = system_profiler::scope("frame.extract");
            let _m = domain_scope(MemDomain::Render);
            let extract_start = std::time::Instant::now();
            let client = self.client_engine.as_mut().unwrap();
            let registry = &mut self.mesh_registry;
            let scene = client.extract_scene_view(registry, &self.resources, view_ent, draw_world);
            let extract_ms = extract_start.elapsed().as_secs_f32() * 1000.0;
            self.client_engine
                .as_mut()
                .unwrap()
                .renderer_mut()
                .note_extract_ms(extract_ms);
            scene
        };
        if let Some(client) = self.client_engine.as_mut() {
            let _g = system_profiler::scope("frame.prepare");
            let _m = domain_scope(MemDomain::Render);
            client.world.run_stage("renderer.prepare", dt);
        }

        {
            let _g = system_profiler::scope("frame.debug_draw");
            let _m = domain_scope(MemDomain::Render);
            if let Some(client) = self.client_engine.as_ref() {
                // The client's own (query-only) physics backend holds the map
                // collider arena the client world's `PhysCollider`s index into;
                // `null_phys` here left `r_phys_debug` with nothing to resolve.
                let mut draw = deerpunk_engine_client::render_sync::build_debug_draw(
                    &self.cvar,
                    &client.world,
                    &client.world,
                    &*self.client_physics,
                    &self.mesh_registry,
                );
                // Light grid probe overlay (`r_lightgridshow`) is appended in
                // the mutable client borrow below, once the debug lines exist.
                // Server-side prop/capsule wireframe, built by the sim thread
                // from the real server backend (the client world has no props).
                if self.cvar.get_usize_or("r_phys_debug", 0)
                    & deerpunk_engine_client::phys_debug::SHOW_PROPS
                    != 0
                {
                    self.server_phys_debug.append_to(&mut draw.primitives);
                }
                if let Some(client) = self.client_engine.as_mut() {
                    // Light grid probe overlay (`r_lightgridshow`): drawn through
                    // the same debug pass, culled against the primary surface
                    // camera. Disjoint field borrows (lightgrid shared,
                    // overlay_scratch mutable).
                    let cull = client.camera_cull();
                    deerpunk_engine_client::lightgrid_show::tick(
                        &self.cvar,
                        &client.lightgrid,
                        cull,
                        &mut client.overlay_scratch,
                        &mut draw,
                    );
                    draw.primitives.extend(client.take_game_debug().primitives);
                    *client.debug_draw() = draw;
                }
            }
        }

        let host_ptr = self as *mut Self as *mut std::ffi::c_void;
        let rendered = {
            let _g = system_profiler::scope("frame.render");
            let _m = domain_scope(MemDomain::Render);
            let ui_fps = self.cvar.get_f32_or("r_ui_fps", 30.0) as i32;
            self.client_engine.as_mut().unwrap().set_ui_fps(ui_fps);
            self.client_engine.as_mut().unwrap().tick_inner(
                Some(&scene),
                Some(host_frame_ui_trampoline),
                host_ptr,
                real_dt,
                false,
            )
        };
        if render_pipeline == 0 {
            if let Some(client) = self.client_engine.as_ref() {
                let _g = system_profiler::scope("frame.render_profile");
                let _m = domain_scope(MemDomain::Render);
                let profile = client.renderer().frame_profile();
                deerpunk_engine_client::render_gpu_log::log_frame(&self.cvar, profile);
                system_profiler::ingest_render_profile(profile);
            }
        }
        // `r_speeds` upload rate: sampled at most once per *committed* frame.
        // `frame_seq` only advances when the renderer produced a new profile,
        // so a surface acquire failure (profile left in place) or a skipped
        // frame is never averaged as fresh. The HUD reads the smoothed value,
        // so a panel redraw cannot re-count either.
        if self.cvar.get_usize_or("r_speeds", 0) >= 2 {
            if let Some(client) = self.client_engine.as_ref() {
                let p = client.renderer().frame_profile();
                let (seq, bytes, calls) = (p.frame_seq, p.upload_bytes, p.upload_calls);
                self.upload_rate
                    .sample(seq, bytes, calls, std::time::Instant::now());
            }
        }
        // One-shot `screenshot` capture: take + write when the readback lands.
        #[cfg(feature = "client")]
        if let Some(client) = self.client_engine.as_mut() {
            crate::screenshot::frame_tick(client.renderer_mut(), &self.fs);
        }
        {
            let _g = system_profiler::scope("host.input_reset");
            self.client_engine
                .as_mut()
                .unwrap()
                .input
                .reset_mouse_delta();
        }
        system_profiler::end_frame();

        rendered
    }

    /// Drain queued inspector control jobs to the end (a job may queue more:
    /// a step's `frame()` polls the inspector).
    #[cfg(feature = "client")]
    fn run_inspector_jobs(&mut self) {
        while let Some(job) = self.inspector.take_job() {
            match &job.kind {
                inspector::InspectorJobKind::Cmd { line } => {
                    self.run_cmd_job(&job, line.clone());
                }
                inspector::InspectorJobKind::Step { frames, capture } => {
                    self.run_step_job(&job, *frames, capture.clone());
                }
                inspector::InspectorJobKind::Resume => self.run_resume_job(&job),
            }
        }
    }

    /// `cmd.execute { line }`: run one console command line; the reply's
    /// `output` holds every log line it appended (newest 256 when more).
    #[cfg(feature = "client")]
    fn run_cmd_job(&mut self, job: &inspector::InspectorJob, line: String) {
        // Commands reach the host through raw pointers into `Host` fields
        // (same rebind as the top of `frame`).
        self.rebind_cmd_refs();
        let mark = deerpunk_engine_common::logger::mark();
        self.cmd.execute_command(&line);
        const CMD_JOB_OUTPUT_LINES: usize = 256;
        let mut output: std::collections::VecDeque<String> = std::collections::VecDeque::new();
        deerpunk_engine_common::logger::lines_since(mark, |raw| {
            if output.len() == CMD_JOB_OUTPUT_LINES {
                output.pop_front();
            }
            output.push_back(String::from_utf8_lossy(raw).into_owned());
        });
        self.inspector.reply(
            job,
            serde_json::json!({
                "line": line,
                "output": output.into_iter().collect::<Vec<_>>(),
            }),
        );
    }

    /// `frame.step { frames, capture }`: pause the loop, render `frames`
    /// offscreen frames at a fixed dt = 1/60 (stepped frames render even when
    /// the window would skip GPU — that is the point), optionally capture the
    /// last one as `screenshots/<name>.png`. The loop stays paused until
    /// `frame.resume` (or auto-resume once the tool disconnects).
    #[cfg(feature = "client")]
    fn run_step_job(
        &mut self,
        job: &inspector::InspectorJob,
        frames: u32,
        capture: Option<inspector::CaptureParams>,
    ) {
        if self.client_engine.is_none() {
            self.inspector.reply_err(
                job,
                deerpunk_inspector_protocol::ERR_INTERNAL,
                "no client engine",
            );
            return;
        }
        self.frames_paused = true;
        // The pause now belongs to the tool: console work must not lift it
        // (in `--headless` or anywhere else) until `frame.resume`.
        self.frames_stepped_by_tool = true;
        let render_pipeline = self.cvar.get_usize_or("cl_render_thread", 0);
        if let Some(client) = self.client_engine.as_mut() {
            client.set_render_pipeline(render_pipeline);
            client.renderer_mut().set_manual_stepping(true);
        }

        // Fixed dt: a slow encode must not fast-forward the sim.
        let dt = 1.0 / 60.0;
        // The capture rides the last stepped frame: queue it before that
        // frame renders. `capture_request` refuses when a capture is already
        // in flight or there is no surface — drain + retry once.
        let mut capture_error: Option<String> = None;
        let capture_requested = capture.is_some() && frames > 0;
        for step in 0..frames {
            if capture_requested && step + 1 == frames {
                let cap = capture.as_ref().expect("capture requested above");
                let mut queued = self.queue_step_capture(cap);
                if !queued {
                    self.drain_step_capture();
                    queued = self.queue_step_capture(cap);
                }
                if !queued {
                    capture_error = Some("capture refused (renderer busy or no surface)".into());
                }
            }
            let _ = self.pace_client_frame();
            self.frame(dt);
            self.render_frame(dt, render_pipeline);
        }

        // With the pipelined submit the capture copy rides the deferred
        // submit; flush it before settling the readback.
        if capture_requested && render_pipeline >= 1 {
            if let Some(client) = self.client_engine.as_mut() {
                client.pipelined_submit_wait();
            }
        }

        let mut result = serde_json::json!({
            "frames": frames,
            "paused": true,
            "capture": serde_json::Value::Null,
        });
        if capture_requested {
            let cap = capture.as_ref().expect("capture requested above");
            match self.settle_step_capture() {
                Some((rgba, width, height)) => {
                    // Same naming as the console `screenshot` command.
                    let name = crate::screenshot::screenshot_name(
                        cap.name.as_deref(),
                        crate::screenshot::unix_now(),
                    );
                    match crate::screenshot::capture_png(
                        &self.fs,
                        &name,
                        &rgba,
                        width,
                        height,
                        cap.max_width,
                    ) {
                        Ok((png, path)) => {
                            let path = std::path::absolute(&path).unwrap_or(path);
                            let mut value = serde_json::json!({
                                "width": png.width,
                                "height": png.height,
                                "path": path.display().to_string(),
                            });
                            if cap.inline {
                                use base64::{engine::general_purpose::STANDARD, Engine as _};
                                value["png"] =
                                    serde_json::Value::String(STANDARD.encode(png.bytes));
                            }
                            result["capture"] = value;
                        }
                        Err(e) => {
                            result["error"] = serde_json::Value::String(e);
                        }
                    }
                }
                None => {
                    result["error"] = serde_json::Value::String(
                        capture_error.unwrap_or_else(|| "capture did not land".to_string()),
                    );
                }
            }
        }
        self.inspector.reply(job, result);
    }

    /// Queue the `frame.step` capture (`ui` → post-UI copy, menu + HUD in).
    #[cfg(feature = "client")]
    fn queue_step_capture(&mut self, cap: &inspector::CaptureParams) -> bool {
        let Some(client) = self.client_engine.as_mut() else {
            return false;
        };
        crate::screenshot::queue_frame_capture(client.renderer_mut(), cap.ui)
    }

    /// Settle + consume a stale in-flight capture so a fresh request can be
    /// queued.
    #[cfg(feature = "client")]
    fn drain_step_capture(&mut self) {
        let Some(client) = self.client_engine.as_mut() else {
            return;
        };
        crate::screenshot::drain_frame_capture(client.renderer_mut());
    }

    /// Settle the readback and hand out the captured frame (tightly packed
    /// RGBA8 + dims); `None` when the readback did not land.
    #[cfg(feature = "client")]
    fn settle_step_capture(&mut self) -> Option<(Vec<u8>, u32, u32)> {
        let client = self.client_engine.as_mut()?;
        crate::screenshot::settle_frame_capture(client.renderer_mut())
    }

    /// `frame.resume { }`: back to the normal frame loop.
    #[cfg(feature = "client")]
    fn run_resume_job(&mut self, job: &inspector::InspectorJob) {
        if self.client_engine.is_none() {
            self.inspector.reply_err(
                job,
                deerpunk_inspector_protocol::ERR_INTERNAL,
                "no client engine",
            );
            return;
        }
        self.resume_frames();
        self.inspector
            .reply(job, serde_json::json!({ "paused": false }));
    }

    /// Clear the paused state (`frame.resume` job, or auto-resume after the
    /// stepping tool vanished).
    #[cfg(feature = "client")]
    fn resume_frames(&mut self) {
        self.frames_paused = false;
        self.frames_stepped_by_tool = false;
        if let Some(client) = self.client_engine.as_mut() {
            client.renderer_mut().set_manual_stepping(false);
        }
    }

    /// Persist configs and tear down DLLs. Safe to call once at exit.
    pub fn shutdown(&mut self) {
        // Only save settings the engine actually read this run (issue #8):
        // a failed, late or interrupted startup leaves the user's configs
        // untouched on disk.
        if self.startup.can_save_configs() {
            config_io::write_all(&self.cvar, &self.fs);
        } else {
            log::warn!("[cfg] skipping config save — startup did not complete");
        }

        if let Some(mut st) = self.server_thread.take() {
            log::info!("[host] stopping server thread…");
            st.shutdown();
            log::info!("[host] server thread stopped");
        }

        #[cfg(feature = "client")]
        {
            if let Some(dll) = self.client_engine.as_mut().unwrap().dll.as_ref() {
                unsafe {
                    dll.shutdown();
                }
            }
            // The audio backend may be the DLL's provider: detach it while the
            // library is still loaded — no callback may run after `dll = None`.
            self.client_engine.as_mut().unwrap().clear_audio_backend();
            self.client_engine.as_mut().unwrap().dll = None;
            // Documents → context → Rml::Shutdown before window/renderer die.
            if let Some(client) = self.client_engine.as_mut() {
                client.stop_haptics();
                client.shutdown_render_pipeline();
                client.shutdown_ui();
            }
        }
        client_physics::shutdown_client_physics(self);
        self.cmd.shutdown();
        self.cvar.shutdown();
        self.fs.shutdown();
        log::info!("[host] shutdown OK");
    }
}

/// Centralized startup state for the server gamelib handshake (issues
/// #8/#15). `can_save_configs` is the single shutdown-eligibility gate:
/// settings are saved only when the handshake completed and the configs it
/// read were the ones the engine ran with.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StartupState {
    /// Server gamelib load/init in flight on the sim thread.
    AwaitingServerDll,
    /// `ServerDllStarted` handled: configs exec'd, client + inspector up.
    Started,
    /// Load failed (missing DLL, ABI mismatch) or the handshake timed out;
    /// the client (if any) runs without the startup configs and shutdown
    /// must never save them back.
    Failed(String),
}

impl StartupState {
    pub fn can_save_configs(&self) -> bool {
        matches!(self, StartupState::Started)
    }

    /// `ServerDllStarted` handled by the host. A late start after a
    /// timeout/failure keeps the failed state: the running client was built
    /// against defaults, not the configs exec'd here (issue #8).
    pub fn on_server_dll_started(&mut self) {
        if matches!(self, StartupState::AwaitingServerDll) {
            *self = StartupState::Started;
        } else {
            log::warn!(
                "[host] late server gamelib start after failed/timeout handshake — configs will not be saved"
            );
        }
    }

    /// Load failure (missing DLL / ABI mismatch). Only an in-flight
    /// handshake becomes a failure; a failure after a completed handshake
    /// (e.g. a failed reload) must not revoke save eligibility — the
    /// configs were read and ran.
    pub fn on_server_dll_failed(&mut self, err: String) {
        log::error!("[host] server gamelib failed to load: {err}");
        if matches!(self, StartupState::AwaitingServerDll) {
            *self = StartupState::Failed(err);
        }
    }

    /// The 5s client-start deadline passed without a handshake: the client
    /// runs without the startup configs, so shutdown must never save them.
    pub fn on_handshake_timeout(&mut self) {
        if matches!(self, StartupState::AwaitingServerDll) {
            *self = StartupState::Failed(
                "server gamelib start timed out; client built without configs".into(),
            );
        }
    }
}

#[cfg(test)]
mod startup_state_tests {
    use super::StartupState;

    // Issue #8: unread settings must never be saved. Each test drives the
    // same transitions the host applies in `drain_server_to_host`,
    // `wait_client_ready` and `finish_server_dll_startup`, then checks the
    // shutdown gate `Host::shutdown` consults.

    /// Missing DLL / ABI mismatch before the handshake: never save, and a
    /// handshake arriving afterwards stays failed (late start ran against
    /// defaults).
    #[test]
    fn failed_initial_load_never_saves_even_if_started_late() {
        let mut st = StartupState::AwaitingServerDll;
        st.on_server_dll_failed("no such file".into());
        assert!(!st.can_save_configs());
        st.on_server_dll_started();
        assert!(!st.can_save_configs(), "late start must not re-arm saving");
    }

    /// Interrupted startup (quit while the handshake is in flight): never
    /// save.
    #[test]
    fn interrupted_handshake_never_saves() {
        let mut st = StartupState::AwaitingServerDll;
        st.on_server_dll_failed("dll vanished mid-load".into());
        assert!(!st.can_save_configs());
    }

    /// Delayed startup: the 5s timeout fails the handshake; a late
    /// `ServerDllStarted` after the client was built must not re-arm saving.
    #[test]
    fn timeout_then_late_start_never_saves() {
        let mut st = StartupState::AwaitingServerDll;
        st.on_handshake_timeout();
        assert!(!st.can_save_configs());
        st.on_server_dll_started();
        assert!(!st.can_save_configs());
    }

    /// Successful startup: saving armed; a subsequent failed reload does
    /// not revoke it (the configs were read and ran).
    #[test]
    fn successful_startup_survives_later_reload_failure() {
        let mut st = StartupState::AwaitingServerDll;
        st.on_server_dll_started();
        assert!(st.can_save_configs());
        st.on_server_dll_failed("reload ABI mismatch".into());
        assert!(st.can_save_configs());
    }

    /// A spurious duplicate handshake before anything else keeps awaiting.
    #[test]
    fn only_in_flight_handshake_becomes_started() {
        let mut st = StartupState::AwaitingServerDll;
        st.on_server_dll_started();
        assert!(st.can_save_configs());
    }
}

impl Default for Host {
    fn default() -> Self {
        Self::new()
    }
}
