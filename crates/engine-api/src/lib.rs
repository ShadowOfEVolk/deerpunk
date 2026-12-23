pub mod anim;
pub mod app;
pub mod audio;
pub mod auth;
pub mod bone_buffer;
pub mod client;
pub mod client_world;
pub mod cmd;
pub mod components;
pub mod cvar;
pub mod dynamic_load;
pub mod host_access;
pub mod input;
pub mod lightgrid;
pub mod log;
pub mod materials;
pub mod mesh;
pub mod methoddb;
pub mod net;
pub mod particles;
pub mod physics;
pub mod postfx;
pub mod profile;
pub mod renderer;
pub mod resources;
pub mod scene;
pub mod schedule;
pub mod server;
pub mod signal;
pub mod strings;
pub mod textures;
pub mod ui;
pub mod version;
pub mod visibility;
pub mod voice;
pub mod world;

pub use deerpunk_engine_ffi::{
    ClientInitData, ComponentId, EntityId, GamelibInitData, ResolverFn, ServerInitData,
    GAMELIB_API_VERSION,
};
pub use dynamic_load::{drop_dynamic, pack as pack_dynamic_load, DynamicLoad};
pub use strings::StringId;

/// Alias for [`ResolverFn`] (methoddb resolver).
pub type Resolver = ResolverFn;

/// MethodDB hands back `*const ()`. `T` is the field's `extern "C" fn` type.
///
/// # Safety
///
/// `ptr` must be a function pointer with ABI and signature `T`.
pub(crate) unsafe fn fn_from_erased<T: Copy>(ptr: *const ()) -> T {
    debug_assert_eq!(std::mem::size_of::<T>(), std::mem::size_of::<*const ()>());
    std::mem::transmute_copy(&ptr)
}

/// Unwrap one optional client-only API fn. Client-only namespaces are absent
/// from a dedicated host's method table, so the SDK resolves them to `None`
/// and `[Self::new]` never fails; an actual call from a gamelib that touches
/// the namespace panics here with the method name (loud, never a silent stub).
pub(crate) fn optional_fn<T: Copy>(f: &Option<T>, name: &'static str) -> T {
    f.unwrap_or_else(|| panic!("[engine-api] {name} unavailable on this host (client-only method, absent in dedicated builds)"))
}

// ── EngineApi (top-level) ──────────────────────────────────────

pub struct EngineApi {
    pub ctx: *mut u8,
    pub world: world::WorldApiResolved,
    pub client: client::ClientApi,
    pub client_world: client_world::ClientWorldApi,
    pub schedule: schedule::ScheduleApi,
    pub server: server::ServerApi,
    /// Server-only SignalBus; resolves nothing on clients and older hosts
    /// (all methods report [`signal::SignalError::Unsupported`] there).
    pub signal: signal::SignalApi,
    pub input: input::InputApi,
    pub haptic: input::HapticApi,
    pub particles: particles::ParticlesApi,
    pub physics: physics::PhysicsApiResolved,
    pub renderer: renderer::RendererApiResolved,
    pub ui: ui::UiApi,
    pub cmd: cmd::CmdApi,
    pub cvar: cvar::CvarApi,
    /// One host-lifetime name dictionary, shared with the simulation.
    pub strings: strings::StringsApi,
    pub net: net::NetApi,
    pub host: host_access::HostAccessApi,
    pub resources: resources::ResourcesApi,
    pub scene: scene::SceneApi,
    pub audio: audio::AudioApi,
    /// Context-specific connection authentication provider methods.
    pub auth: auth::AuthApi,
    pub materials: materials::MaterialsApi,
    pub textures: textures::TexturesApi,
    pub lightgrid: lightgrid::LightGridApi,
    pub bone_buffer: bone_buffer::BoneBufferApi,
    pub anim: anim::AnimApi,
    pub mesh: mesh::MeshApi,
    pub log: log::LogApi,
    pub profile: profile::ProfileApi,
    pub postfx: postfx::PostFxApi,
    /// Voice capture/relay primitives (context-dependent: client-only or
    /// server-only methods report [`voice::VoiceError::Unsupported`]).
    pub voice: voice::VoiceApi,
    /// Server-only PVS zone/mask configuration; resolves nothing on clients
    /// and older hosts (all methods report
    /// [`visibility::VisibilityError::Unsupported`] there).
    pub visibility: visibility::VisibilityApi,

    pub frame: extern "C" fn(*mut u8, f32) -> i32,
    pub shutdown: extern "C" fn(*mut u8),
}

pub(crate) fn resolve_fn_opt(r: Resolver, name: &str) -> Option<*const ()> {
    let bytes = name.as_bytes();
    let ptr = r(bytes.as_ptr(), bytes.len());
    if ptr.is_null() {
        None
    } else {
        Some(ptr)
    }
}

fn resolve_fn(r: Resolver, name: &str) -> *const () {
    resolve_fn_opt(r, name).unwrap_or_else(|| panic!("[engine-api] unresolved method: {}", name))
}

unsafe impl Send for EngineApi {}
unsafe impl Sync for EngineApi {}

impl EngineApi {
    pub fn new(ctx: *mut u8, resolver: Resolver) -> Self {
        Self {
            ctx,
            world: world::WorldApiResolved::new(ctx, resolver),
            client: client::ClientApi::new(ctx, resolver),
            client_world: client_world::ClientWorldApi::new(ctx, resolver),
            schedule: schedule::ScheduleApi::new(ctx, resolver),
            server: server::ServerApi::new(ctx, resolver),
            signal: signal::SignalApi::new(ctx, resolver),
            input: input::InputApi::new(ctx, resolver),
            haptic: input::HapticApi::new(ctx, resolver),
            particles: particles::ParticlesApi::new(ctx, resolver),
            physics: physics::PhysicsApiResolved::new(ctx, resolver),
            renderer: renderer::RendererApiResolved::new(ctx, resolver),
            ui: ui::UiApi::new(ctx, resolver),
            cmd: cmd::CmdApi::new(ctx, resolver),
            cvar: cvar::CvarApi::new(ctx, resolver),
            strings: strings::StringsApi::new(ctx, resolver),
            net: net::NetApi::new(ctx, resolver),
            host: host_access::HostAccessApi::new(ctx, resolver),
            resources: resources::ResourcesApi::new(ctx, resolver),
            scene: scene::SceneApi::new(ctx, resolver),
            audio: audio::AudioApi::new(ctx, resolver),
            auth: auth::AuthApi::new(ctx, resolver),
            materials: materials::MaterialsApi::new(ctx, resolver),
            textures: textures::TexturesApi::new(ctx, resolver),
            lightgrid: lightgrid::LightGridApi::new(ctx, resolver),
            bone_buffer: bone_buffer::BoneBufferApi::new(ctx, resolver),
            anim: anim::AnimApi::new(ctx, resolver),
            mesh: mesh::MeshApi::new(ctx, resolver),
            log: log::LogApi::new(ctx, resolver),
            profile: profile::ProfileApi::new(ctx, resolver),
            postfx: postfx::PostFxApi::new(ctx, resolver),
            voice: voice::VoiceApi::new(ctx, resolver),
            visibility: visibility::VisibilityApi::new(ctx, resolver),

            frame: unsafe { fn_from_erased(resolve_fn(resolver, "v1:engine:frame")) },
            shutdown: unsafe { fn_from_erased(resolve_fn(resolver, "v1:engine:shutdown")) },
        }
    }

    pub fn frame_api(&self, delta_time: f32) -> Result<(), String> {
        if (self.frame)(self.ctx, delta_time) == 0 {
            Ok(())
        } else {
            Err("frame failed".to_string())
        }
    }

    pub fn shutdown_api(&self) {
        (self.shutdown)(self.ctx);
    }
}
