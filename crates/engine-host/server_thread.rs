//! Dedicated listen/dedicated server simulation thread (fixed tick rate).
//!
//! The per-frame stages (commands → wait → fixed tick) live in
//! [`crate::server_frame`]; this module only spawns the thread and routes
//! messages.
//!
//! Owns the [`ServerThreadCtx`] facade — NOT a second Host: shared services
//! (loopback, cvar table, inspector share, enabled mirror) come from the
//! single main-thread Host as `Arc`s/handles, and console lines / command
//! registrations route back over [`ServerToMain`].

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

use deerpunk_engine_common::cvar::CvarSystem;
use deerpunk_engine_common::network::NetLoopback;
use deerpunk_engine_common::resource::{MeshRegistry, ResourceManager};
use parking_lot::Mutex;

use crate::inspector::ServerInspectShare;
use crate::schedule::Schedule;
use crate::server_ctx::{PhysDebugShare, PhysStatsShare, ServerThreadCtx, ServerToMain};
use crate::server_frame::ServerFrame;
use crate::ServerEngine;

pub struct ServerThread {
    running: Arc<AtomicBool>,
    join: Mutex<Option<JoinHandle<()>>>,
    cmd_tx: crossbeam_channel::Sender<ServerThreadCmd>,
    server_to_host_rx: crossbeam_channel::Receiver<ServerToMain>,
}

pub enum ServerThreadCmd {
    LoadDll(String),
    SetEnabled(bool),
    /// `connect_local` + join init/catchup on the sim thread.
    ConnectLocal(String),
    /// Run a console command — forwarded to the thread-side registry with
    /// structured arguments, so quoting survives the hop (no re-splitting
    /// on whitespace).
    ExecCmd {
        name: String,
        args: Vec<String>,
    },
    /// Main thread chose a world; gamelib loads it on this thread.
    StartMap(MapStart),
    Shutdown,
}

pub struct MapStart {
    pub world: String,
    pub seed: i64,
    pub max_players: u32,
}

impl MapStart {
    pub(crate) fn new(cvar: &CvarSystem, world: &str, seed: i64) -> Option<Self> {
        Some(Self {
            max_players: crate::cvar::configured_max_players(cvar)?,
            world: world.to_owned(),
            seed,
        })
    }
}

impl ServerThread {
    pub fn spawn(
        shared_loopback: Arc<NetLoopback>,
        gamedir: PathBuf,
        shared_cvar: Arc<CvarSystem>,
        enabled_flag: Arc<AtomicBool>,
        inspect_share: Arc<ServerInspectShare>,
        phys_stats: Arc<PhysStatsShare>,
        phys_debug: Arc<PhysDebugShare>,
    ) -> Self {
        let running = Arc::new(AtomicBool::new(true));
        let (cmd_tx, cmd_rx) = crossbeam_channel::unbounded();
        let (to_main_tx, to_main_rx) = crossbeam_channel::unbounded();

        let running_t = running.clone();
        let join = thread::Builder::new()
            .name("deerpunk-server".into())
            .spawn(move || {
                server_main(
                    shared_loopback,
                    gamedir,
                    shared_cvar,
                    enabled_flag,
                    inspect_share,
                    phys_stats,
                    phys_debug,
                    running_t,
                    cmd_rx,
                    to_main_tx,
                );
            })
            .expect("spawn server thread");

        Self {
            running,
            join: Mutex::new(Some(join)),
            cmd_tx,
            server_to_host_rx: to_main_rx,
        }
    }

    pub fn send(&self, cmd: ServerThreadCmd) {
        if let Err(e) = self.cmd_tx.send(cmd) {
            log::error!("[server-thread] cmd send failed: {e}");
        }
    }

    /// False once the sim thread has exited (fatal error) or been shut down.
    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::Relaxed)
    }

    pub fn cmd_sender(&self) -> &crossbeam_channel::Sender<ServerThreadCmd> {
        &self.cmd_tx
    }

    /// Main-thread receiver for [`ServerToMain`] messages (drained per frame).
    pub fn server_to_host_rx(&self) -> &crossbeam_channel::Receiver<ServerToMain> {
        &self.server_to_host_rx
    }

    pub fn load_dll(&self, path: String) {
        self.send(ServerThreadCmd::LoadDll(path));
    }

    pub fn shutdown(&mut self) {
        self.running.store(false, Ordering::Relaxed);
        let _ = self.cmd_tx.send(ServerThreadCmd::Shutdown);
        if let Some(j) = self.join.lock().take() {
            let _ = j.join();
        }
    }
}

fn server_main(
    loopback: Arc<NetLoopback>,
    gamedir: PathBuf,
    shared_cvar: Arc<CvarSystem>,
    enabled_flag: Arc<AtomicBool>,
    inspect_share: Arc<ServerInspectShare>,
    phys_stats: Arc<PhysStatsShare>,
    phys_debug: Arc<PhysDebugShare>,
    running: Arc<AtomicBool>,
    cmd_rx: crossbeam_channel::Receiver<ServerThreadCmd>,
    server_to_host: crossbeam_channel::Sender<ServerToMain>,
) {
    deerpunk_engine_common::mem::set_thread_domain(deerpunk_engine_common::mem::Domain::Server);
    log::info!("[server-thread] simulation thread running");
    // Enable `server_systems` (`sv_showsystems`) recording on this thread.
    crate::server_systems::mark_server_thread();
    // Per-side registries (um ids match the client side by register order;
    // resources/mesh registry are RefCell-based, so the thread keeps its own).
    let mut resources = ResourceManager::new();
    let shader_root = std::env::var("SHADER_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("shaders"));
    resources.register_loader(Box::new(deerpunk_engine_common::resource::FileLoader {
        root: shader_root.clone(),
    }));
    resources.register_loader(Box::new(deerpunk_engine_common::resource::TexgenLoader));
    resources.register_loader(Box::new(deerpunk_engine_common::resource::ShaderLoader {
        root: shader_root,
    }));

    let mut ctx = ServerThreadCtx {
        engine: ServerEngine::new(),
        loopback,
        cvar: shared_cvar,
        gamedir: gamedir.clone(),
        um: Default::default(),
        um_packet_scratch: Vec::new(),
        gamelib_schedule: Schedule::new(),
        signal_bus: crate::signal_bus::SignalBus::new(),
        resources,
        mesh_registry: MeshRegistry::new(),
        server_to_host,
        enabled_flag,
        inspect_share,
        phys_stats,
        phys_debug,
        phys_debug_was_on: false,
        console_commands: Vec::new(),
        inspect_world_ready: false,
        entities_delta: crate::inspector::CollectionDelta::new(),
        players_delta: crate::inspector::CollectionDelta::new(),
        pending_start_map: None,
        map_started: false,
        last_overload_warn: None,
    };
    ctx.setup();

    // The loop is the staged frame ([`crate::server_frame`]): commands →
    // wait → fixed tick, nothing else inline.
    let mut frame = ServerFrame::new(ctx, cmd_rx, running);
    while frame.running() {
        frame.tick();
    }

    log::info!("[server-thread] shutting down");
    frame.shutdown();
    log::info!("[server-thread] exit");
}
