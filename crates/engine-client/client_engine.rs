use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use deerpunk_engine_common::components::{
    MultiMesh3D, NetworkEntity, SoundEmitter, TransformComponent,
};
use deerpunk_engine_common::input::{
    Input, KEY_BACKSPACE, KEY_DELETE, KEY_LCTRL, KEY_LEFT, KEY_LSHIFT, KEY_RCTRL, KEY_RETURN,
    KEY_RIGHT, KEY_RSHIFT,
};
use deerpunk_engine_common::material::{MaterialHandle, ShaderPreprocessor};
use deerpunk_engine_common::network::sound_event::SoundPlayRpc;
use deerpunk_engine_common::network::ClientSessionPhase;
use deerpunk_engine_common::resource::mesh::Mesh;
use deerpunk_engine_common::resource::{path_to_file_uri, ResourceManager, ShaderSource};
use deerpunk_engine_common::world::{ComponentId, QueryId, World};
use deerpunk_engine_renderer::debug_draw::DebugDraw;
use deerpunk_engine_renderer::material_store::{MaterialReleaseOutcome, MaterialStore};
use deerpunk_engine_renderer::renderer::{Renderer, ShaderSources};
use deerpunk_engine_renderer::shader_registry::ShaderRegistry;
use deerpunk_engine_renderer::snapshot::{
    BonePaletteUpload, RenderScene, RenderSnapshot, RenderTarget,
};
use deerpunk_engine_renderer::ScreenSprite;
use deerpunk_engine_renderer::{COLOR_TEX_FORMAT, DATA_TEX_FORMAT};

use crate::camera_compose::pack_surface_camera;
use glam::{EulerRot, Quat};

/// Per-frame sky colors from gamelib (Hosek on CPU).
#[derive(Clone, Copy, Debug)]
pub struct GamelibSkyPayload {
    pub params: [f32; 32],
    pub horizon: [f32; 3],
    pub zenith: [f32; 3],
    pub sun_glow: f32,
}
use deerpunk_ui::{UiDirAssets, UiRuntime};
use std::collections::HashMap;

pub use deerpunk_engine_renderer::{DebugColor, DebugDraw as DebugDrawBuf, DebugPrimitive};

use crate::app::App;
use crate::audio::{AudioBackend, AudioEventInfo, AudioListener};
use crate::audio_output::AudioOutput;
use crate::bone_buffer_pool::{BoneBufferHandle, BoneBufferPool};
use crate::client_dll::ClientDll;
use crate::console::Console;
use crate::demo;
use crate::lan_browser::LanBrowser;
use crate::mesh_lifecycle::MeshGpuLifecycle;
use crate::network::ClientPrefabReplication;
use crate::render_extractor::RenderExtractor;
use crate::render_thread::PipelinedSubmit;
use crate::ui_controller::UiController;
use deerpunk_engine_server::ClientNet;

/// Client-owned camera stamp (reapplied after world replicate).
///
/// Carries the camera rotations as quaternions end to end. Euler angles
/// exist only at the edges that need them: the debug HUD and the demo file
/// format ([`Self::yaw`] / [`Self::pitch`] / [`Self::roll`] read them back
/// from the rotations; [`Self::from_demo_view`] composes the rotations
/// once at playback).
#[derive(Clone, Copy, Debug)]
pub struct LocalViewStamp {
    /// Pawn body world rotation (pure Z yaw in practice).
    pub body_rotation: Quat,
    /// View camera rotation relative to the pawn body.
    pub local_rotation: Quat,
    pub eye_height: f32,
    pub fov_y: f32,
}

impl LocalViewStamp {
    /// Body yaw, clockwise-positive (mlook convention). Display/demo edge
    /// only. glam returns the euler tuple in variant order: `ZYX` →
    /// (z, y, x), so the body's pure-Z yaw is the FIRST element.
    pub fn yaw(&self) -> f32 {
        -self.body_rotation.to_euler(EulerRot::ZYX).0
    }

    /// View pitch from the camera local rotation. Display/demo edge only.
    /// The camera composes Rz·Rx·Ry, exactly glam's `ZXY` order: (z, x, y).
    pub fn pitch(&self) -> f32 {
        self.local_rotation.to_euler(EulerRot::ZXY).1
    }

    /// View roll from the camera local rotation. Display/demo edge only.
    pub fn roll(&self) -> f32 {
        self.local_rotation.to_euler(EulerRot::ZXY).2
    }

    /// Playback edge: convert a demo file view (angles are the stored
    /// format) into a stamp. The only place demo angles become rotations.
    pub fn from_demo_view(view: crate::demo::DemoView) -> Self {
        Self {
            body_rotation: Quat::from_rotation_z(-view.yaw),
            // Playback has always clamped stored pitch; keep the sanitation
            // for old / hand-edited demo files.
            local_rotation: Quat::from_rotation_x(view.pitch.clamp(-1.5, 1.5))
                * Quat::from_rotation_y(view.roll),
            eye_height: view.eye_height,
            fov_y: view.fov_y,
        }
    }
}

#[derive(Clone, Copy)]
struct ServerLoopSound {
    net_id: u16,
    origin: [f32; 3],
}

/// Materialized state of one `Sprite3D` entity (see [`ClientEngine::sync_sprites`]).
struct SpriteMatState {
    uri_hash: u64,
    tint: [f32; 4],
    uv_rect: [f32; 4],
    size_screen: bool,
    no_depth: bool,
    additive: bool,
    material: MaterialHandle,
}

#[derive(Default)]
struct UiLatch {
    wheel: f32,
    text: String,
    keys: Vec<(i32, bool)>,
    clicks: Vec<bool>,
}

/// Startup-only wgpu instance switches, read from the host's startup cvars
/// before the client engine exists. The instance is created once, so a cvar
/// change after startup never reaches it.
#[derive(Clone, Copy, Debug)]
pub struct RendererStartup {
    /// `false` sets `DISCARD_HAL_LABELS`: no Metal/Vulkan pass labels (saves
    /// the per-pass allocations, loses names in GPU debuggers).
    pub hal_labels: bool,
    /// Enable the graphics backend's validation layers, independent of build profile.
    pub validation: bool,
    /// `false` clears `VALIDATION_INDIRECT_CALL` (the CPU-built validation
    /// compute pass wgpu rebuilds for every indirect draw).
    pub indirect_validation: bool,
}

pub struct ClientEngine {
    pub(crate) app: App,
    renderer: Renderer,
    /// Client ECS mirror (replicated entities, render hooks). One [`World::simulate`] per frame in host update.
    pub world: World,
    extractor: Option<RenderExtractor>,
    /// `cl_xf_audit` (debug): run [`transform_hierarchy::audit_world_transforms`]
    /// each frame and log stale rows. Off → zero cost.
    transform_audit: bool,
    /// `cl_xf_fullwalk` (debug): sync walks every table every frame.
    transform_fullwalk: bool,
    /// Entities the audit already reported (one line per stale entity).
    transform_audit_reported: HashSet<u64>,
    /// Frames elapsed since client start, for audit log lines.
    audit_frames: u64,
    pub input: Input,
    /// Must be declared before [`Self::ui`]: Drop closes documents first,
    /// then RmlUi shuts down (declaration order).
    pub ui_controller: UiController,
    ui: Option<UiRuntime>,
    ui_fps: i32,
    ui_accum: f32,
    ui_screen: (u32, u32),
    /// Last `SetDensityIndependentPixelRatio` (framebuffer px per window point).
    ui_dp: f32,
    ui_mouse: Option<(i32, i32)>,
    ui_has_frame: bool,
    draw_ui: bool,
    ui_latch: UiLatch,
    /// Offscreen surface ids created via `v1:ui` binds — the renderer pump list.
    ui_surfaces: Vec<u32>,
    /// Screen sprites pushed by `v1:ui:screen_sprite` this frame; drained by
    /// [`ClientEngine::flush_screen_sprites`].
    ui_screen_sprites: Vec<ScreenSprite>,
    /// SDL audio output shared by whoever renders the mix (kira source,
    /// gamelib provider mixer). Declared before [`Self::audio`]: the backend
    /// drops first and detaches from a live output.
    audio_output: Option<AudioOutput>,
    /// Plugged audio backend (`None` → disabled).
    audio: Option<Box<dyn AudioBackend>>,
    /// [`Host::resources`], set in [`set_audio_backend`]. Client tick thread only.
    audio_assets: *const ResourceManager,
    /// Client entity ids with a started attached (looping) event.
    audio_started: HashSet<u64>,
    /// Server `sound_id` → loop instance (provider key = sound_id).
    server_sound_loops: HashMap<u32, ServerLoopSound>,
    /// Voice capture/encode/playback; absent when audio is disabled.
    pub voice: Option<crate::voice::VoiceState>,
    audio_query: Option<QueryId>,
    /// Prepared `NetworkEntity + TransformComponent` query for the
    /// snapshot-interpolation sampling pass (see `network::interp`).
    net_interp_query: Option<QueryId>,
    /// Master volume (from `s_volume`), applied in the per-frame update.
    audio_volume: f32,
    /// Accumulated client time (seconds) for postfx / animated shaders.
    time: f32,
    /// Host/game fills each frame; copied into [`RenderSnapshot::debug_draw`].
    pending_debug_draw: DebugDraw,
    /// Shader registry — loaded .wgsl variants, cached by (path, defines).
    pub shader_registry: ShaderRegistry,
    /// Material store — loaded .mat assets, dedup by path/hash, GPU SSBO.
    pub material_store: MaterialStore,
    /// Handles acquired by resolving an entity's URI/asset; explicit handles are borrowed.
    pub(crate) resolved_draw_materials: HashMap<u64, MaterialHandle>,
    /// Owns the material handle for each materialized `Sprite3D`.
    sprite_sync_cache: HashMap<u64, SpriteMatState>,
    mesh_lifecycle: MeshGpuLifecycle,
    pub bone_buffers: BoneBufferPool,
    /// Skeletal animation resources (skeletons / clips / bind poses) and the
    /// playback system's bookkeeping; loaded through `v1:anim`, advanced in
    /// [`Self::tick_world`].
    pub anim: crate::animation::AnimationResources,
    anim_state: crate::animation::AnimationSystemState,
    /// Engine particle backend (catalog, effect instances, one shared pool).
    pub particles: crate::particles::ParticleFx,
    /// Frame dt from the last `tick_world` (particles tick inside extract).
    particle_dt: f32,
    /// Shared fallback mesh (stable `content_id`, retained on GPU).
    fallback_mesh: Arc<Mesh>,
    /// In-game `~` console — keyboard routed to Nuklear before render.
    console_open: bool,
    /// fastpanel visible — pointer events inside its rect go to Nuklear.
    fastpanel_open: bool,
    /// A press the fastpanel swallowed; its release must not reach RmlUi alone.
    fastpanel_owns_press: bool,
    pub dll: Option<ClientDll>,
    pub console: Console,
    /// `fp_*` fastpanel overlay, built from configs.
    pub fastpanel: crate::fastpanel::Fastpanel,
    pub fps_counter: crate::infobox::FpsCounter,
    pub rep: ClientPrefabReplication,
    /// Until `SVC::InitDone` (listen channel or UDP).
    pub join_phase: ClientSessionPhase,
    /// Latest overload report for the active server, cleared on recovery.
    pub low_tickrate: Option<String>,
    pub lan_browser: LanBrowser,
    pub demo_writer: Option<demo::DemoWriter>,
    pub demo_player: Option<demo::DemoPlayer>,
    /// Last albedo atlas slot from gamelib `flush_pending_albedos` FFI.
    pub last_atlas_slot: u32,
    /// `cl_cmdrate` throttle for outbound `UserCmd`.
    pub last_usercmd_send_secs: f32,
    pub usercmd_channel: crate::usercmd_channel::UsercmdChannel,
    pub local_sim: crate::local_sim::LocalSimOrg,
    /// Client CPU light grid: gamelib-baked probe data (`v1:lightgrid:*`).
    pub lightgrid: crate::lightgrid::LightGrid,
    /// `r_lightgrid` gate for GPU light grid consumption (models + particles)
    /// (`false` → particles fall back to the scene ambient). Synced by the host.
    lightgrid_enabled: bool,
    pub network: ClientNet,
    /// Fullscreen sky (`gamedir/shaders/sky.wgsl`); colors from gamelib [`Self::gamelib_sky`].
    procedural_sky: bool,
    /// Latest Hosek payload from gamelib (`set_gamelib_sky` FFI).
    gamelib_sky: Option<GamelibSkyPayload>,
    dead_scene_slots: Vec<deerpunk_engine_common::scene_submit::SceneSlot>,
    /// Per-frame surface cameras (sorted by `order`) for compose.
    camera_build_scratch: Vec<deerpunk_engine_renderer::snapshot::CameraRenderSnapshot>,
    /// Primary surface camera's world view-projection for debug overlays,
    /// culled against the frame the debug pass draws into.
    camera_cull: crate::lightgrid_show::CameraCull,
    /// Reused dedup sets for the `r_lightgridshow` overlay (kept here so a steady
    /// frame never reallocates them).
    pub overlay_scratch: crate::lightgrid_show::OverlayScratch,
    camera_compose_scratch: Vec<RenderSnapshot>,
    /// Gamelib overlays merged into frame debug draw (block outline, etc.).
    game_debug: DebugDraw,
    pipelined_submit: Option<PipelinedSubmit>,
    /// After `SurfaceOccluded` / `Timeout`, do not touch the swapchain again until this instant.
    surface_retry_at: std::time::Instant,
    /// [`cl_render_thread`]: 0 = sync submit/present, 1 = async submit on `deerpunk-submit`.
    /// Present always stays on this thread.
    render_pipeline_mode: usize,
}

impl ClientEngine {
    /// The loaded client gamelib DLL's own heap counters (the engine allocator
    /// cannot see them), or `None` when no DLL is loaded / it predates the
    /// `deerpunk_gamelib_heap_stats` export.
    pub fn gamelib_heap_stats(&self) -> Option<deerpunk_engine_ffi::GamelibHeapStats> {
        self.dll.as_ref().and_then(|dll| dll.gamelib_heap_stats())
    }

    pub fn new(resources: &ResourceManager, startup: RendererStartup, audio_enabled: bool) -> Self {
        let app = App::new("Deerpunk Engine", 1280, 720);

        // Override wgpu's build-dependent validation defaults before applying WGPU_*.
        let mut instance_flags = wgpu::InstanceFlags::default();
        instance_flags.set(wgpu::InstanceFlags::VALIDATION, startup.validation);
        instance_flags.set(
            wgpu::InstanceFlags::VALIDATION_INDIRECT_CALL,
            startup.indirect_validation,
        );
        instance_flags.set(wgpu::InstanceFlags::DISCARD_HAL_LABELS, !startup.hal_labels);
        let mut instance_desc = wgpu::InstanceDescriptor::new_without_display_handle();
        instance_desc.backends = instance_desc.backends.with_env();
        instance_desc.flags = instance_flags.with_env();
        log::info!(
            "[render] wgpu instance: {:?}, hal_labels={} validation={} indirect_validation={}",
            instance_desc.flags,
            !instance_desc
                .flags
                .contains(wgpu::InstanceFlags::DISCARD_HAL_LABELS),
            instance_desc.flags.contains(wgpu::InstanceFlags::VALIDATION),
            instance_desc
                .flags
                .contains(wgpu::InstanceFlags::VALIDATION_INDIRECT_CALL),
        );
        let instance = wgpu::Instance::new(instance_desc);
        let surface = app.create_wgpu_surface(&instance);

        let mut renderer =
            Renderer::new(load_shader_sources(resources, 0), &instance, Some(&surface));

        let (w, h) = app.framebuffer_size();
        deerpunk_engine_common::frame::set_frame_size(w, h);
        renderer.set_surface(surface, w, h);

        let shader_registry = ShaderRegistry::new();
        let material_store = MaterialStore::new();
        let fallback_mesh = Arc::new(Mesh::cube());
        renderer.mesh_retain(fallback_mesh.content_id(), 0);
        let mesh_lifecycle = MeshGpuLifecycle::new();
        let bone_buffers = BoneBufferPool::new();

        let engine = Self {
            app,
            renderer,
            world: World::new(),
            extractor: None,
            transform_audit: false,
            transform_fullwalk: false,
            transform_audit_reported: HashSet::new(),
            audit_frames: 0,
            input: Input::new(),
            ui_controller: UiController::new(),
            ui: None,
            ui_fps: 30,
            ui_accum: 0.0,
            ui_screen: (0, 0),
            ui_dp: 0.0,
            ui_mouse: None,
            ui_has_frame: false,
            draw_ui: true,
            ui_latch: UiLatch::default(),
            ui_surfaces: Vec::new(),
            ui_screen_sprites: Vec::new(),
            audio_output: None,
            audio: None,
            audio_assets: std::ptr::null(),
            audio_started: HashSet::new(),
            server_sound_loops: HashMap::new(),
            voice: audio_enabled.then(crate::voice::VoiceState::default),
            audio_query: None,
            net_interp_query: None,
            audio_volume: 1.0,
            time: 0.0,
            pending_debug_draw: DebugDraw::new(),
            shader_registry,
            material_store,
            resolved_draw_materials: HashMap::new(),
            sprite_sync_cache: HashMap::new(),
            mesh_lifecycle: MeshGpuLifecycle::new(),
            bone_buffers,
            anim: crate::animation::AnimationResources::new(),
            anim_state: crate::animation::AnimationSystemState::default(),
            particles: crate::particles::ParticleFx::new(),
            particle_dt: 0.0,
            fallback_mesh,
            console_open: false,
            fastpanel_open: false,
            fastpanel_owns_press: false,
            dll: None,
            console: Console::new(),
            fastpanel: crate::fastpanel::Fastpanel::default(),
            fps_counter: crate::infobox::FpsCounter::default(),
            rep: ClientPrefabReplication::new(),
            join_phase: ClientSessionPhase::Idle,
            low_tickrate: None,
            lan_browser: LanBrowser::default(),
            demo_writer: None,
            demo_player: None,
            last_atlas_slot: 0,
            last_usercmd_send_secs: -1.0,
            usercmd_channel: crate::usercmd_channel::UsercmdChannel::default(),
            local_sim: crate::local_sim::LocalSimOrg::default(),
            lightgrid: crate::lightgrid::LightGrid::new(),
            lightgrid_enabled: true,
            network: ClientNet::default(),
            procedural_sky: false,
            gamelib_sky: None,
            dead_scene_slots: Vec::new(),
            camera_build_scratch: Vec::new(),
            camera_cull: crate::lightgrid_show::CameraCull::default(),
            overlay_scratch: crate::lightgrid_show::OverlayScratch::default(),
            camera_compose_scratch: Vec::new(),
            game_debug: DebugDraw::new(),
            pipelined_submit: None,
            surface_retry_at: std::time::Instant::now(),
            render_pipeline_mode: 0,
        };
        crate::network::interp::register_network_interp_inspect(&engine.world);
        engine
    }

    /// Gamelib Nuklear widgets (host GPU). Skipped for legacy client DLLs that rasterize in-process.
    pub fn gamelib_ui_build_frame(&self, _delta_time: f32) {
        let Some(ref dll) = self.dll else {
            return;
        };
        let Some((w, h, format)) = self.renderer.swapchain_layout() else {
            return;
        };
        let args = deerpunk_engine_ffi::GamelibUiBuildArgs {
            version: deerpunk_engine_ffi::GAMELIB_UI_API_VERSION,
            device: (&self.renderer.gpu.device as *const _ as *mut std::ffi::c_void),
            queue: (&self.renderer.gpu.queue as *const _ as *mut std::ffi::c_void),
            surface_format: crate::gamelib_ui::gamelib_ui_format_token(format),
            width: w as f32,
            height: h as f32,
            nk: crate::gamelib_ui::nuklear_draw_host(),
        };
        unsafe {
            let _ = dll.gamelib_ui_build(&args);
        }
    }

    fn render_surface_frame(
        &mut self,
        cameras: &[RenderSnapshot],
        post: &RenderSnapshot,
        game_frame_fn: Option<extern "C" fn(*mut std::ffi::c_void)>,
        game_frame_ctx: *mut std::ffi::c_void,
        delta_time: f32,
    ) {
        deerpunk_engine_renderer::gamelib_profile::zone_begin("client.tick.present.frame");
        let _ = delta_time;
        let gamelib_ui_render = self.dll.as_ref().and_then(|d| d.gamelib_ui_render_fn());

        if game_frame_fn.is_some() {
            if let Err(e) = self.renderer.render_to_surface_compose_with_game_frame(
                cameras,
                post,
                game_frame_fn,
                game_frame_ctx,
                gamelib_ui_render,
                &self.shader_registry,
            ) {
                self.handle_surface_frame_error(e);
            }
        } else if let Err(e) =
            self.renderer
                .render_to_surface_compose(cameras, post, &self.shader_registry)
        {
            self.handle_surface_frame_error(e);
        }
        deerpunk_engine_renderer::gamelib_profile::zone_end();
    }

    pub fn clear_game_debug(&mut self) {
        self.game_debug.clear();
    }

    pub fn game_debug_mut(&mut self) -> &mut DebugDraw {
        &mut self.game_debug
    }

    pub fn take_game_debug(&mut self) -> DebugDraw {
        std::mem::take(&mut self.game_debug)
    }

    pub fn set_procedural_sky(&mut self, on: bool) {
        self.procedural_sky = on;
    }

    /// Gamelib Hosek payload for the next scene extract (`fill_procedural_sky`).
    pub fn set_gamelib_sky(&mut self, payload: Option<GamelibSkyPayload>) {
        self.gamelib_sky = payload;
    }

    /// Same eye position the extractor already put on [`RenderScene::cameras`].
    fn sky_camera_pos(scene: &RenderScene) -> Option<[f32; 3]> {
        scene
            .cameras
            .iter()
            .find(|c| matches!(c.target, RenderTarget::Surface))
            .map(|c| c.position)
    }

    /// Fullscreen sky: sun + horizon from [`Renderer::scene_sun_dir`] /
    /// [`Renderer::scene_ambient`] (gamelib `set_scene_lighting`), zenith from
    /// [`Renderer::scene_sky_zenith`] (`set_sky_palette`). Optional Hosek params
    /// from `set_gamelib_sky` (exposure / day_fade in `params[30..32]`).
    fn fill_procedural_sky(&mut self, scene: &mut RenderScene) {
        if !self.procedural_sky {
            return;
        }
        let Some(camera_pos) = Self::sky_camera_pos(scene) else {
            return;
        };
        let sd = self.renderer.scene_sun_dir();
        let amb = self.renderer.scene_ambient();
        let zenith_default = self.renderer.scene_sky_zenith();
        let g = self.gamelib_sky;
        let mut io = crate::scene::SkySceneCompose {
            camera_pos,
            scene_sun: sd,
            ambient: amb,
            zenith_default,
            wrote: 0,
            clear: [0.0; 4],
            sun_dir: [0.0; 3],
            params: [0.0; 32],
            sky_color: [0.0; 3],
            zenith: [0.0; 3],
        };
        if let Some(ref dll) = self.dll {
            if let Some(compose) = dll.compose_sky_fn() {
                io.wrote = 0;
                unsafe {
                    compose(self as *mut Self as *mut u8, &mut io);
                }
                if io.wrote != 0 {
                    crate::scene::apply_compose(scene, &io);
                    return;
                }
            }
        }
        crate::scene::fill_procedural_sky_default(
            scene,
            camera_pos,
            sd,
            amb,
            zenith_default,
            g.map(|s| s.params),
            g.map(|s| s.horizon),
            g.map(|s| s.zenith),
            self.renderer.sky_debug_log(),
        );
    }

    pub fn set_console_open(&mut self, open: bool) {
        self.console_open = open;
    }

    pub fn set_fastpanel_open(&mut self, open: bool) {
        self.fastpanel_open = open;
    }

    /// Game-owned mesh (not `Mesh3D`): keep the registry slot and the GPU upload.
    pub fn mesh_pin_handle(
        &mut self,
        meshes: &mut deerpunk_engine_common::resource::MeshRegistry,
        handle: deerpunk_engine_common::resource::mesh_handle::MeshHandle,
    ) {
        let Some(mesh) = meshes.get(handle) else {
            return;
        };
        let content = mesh.content_id();
        let alloc = mesh.allocator_id;
        meshes.attach(handle);
        if content != 0 {
            self.renderer.mesh_retain(content, alloc);
        }
    }

    /// Drop one game-owned mesh pin. Reads `content_id` before the slot can be freed.
    pub fn mesh_unpin_handle(
        &mut self,
        meshes: &mut deerpunk_engine_common::resource::MeshRegistry,
        handle: deerpunk_engine_common::resource::mesh_handle::MeshHandle,
    ) {
        if let Some(mesh) = meshes.get(handle) {
            let content = mesh.content_id();
            if content != 0 {
                self.renderer.mesh_release(content);
            }
        }
        meshes.detach(handle);
    }

    pub fn mesh_adopt_entity(
        &mut self,
        meshes: &mut deerpunk_engine_common::resource::MeshRegistry,
        entity: u64,
    ) {
        self.mesh_lifecycle
            .adopt_entity(meshes, &self.world, &mut self.renderer, entity);
    }

    pub fn mesh_release_entity(
        &mut self,
        meshes: &mut deerpunk_engine_common::resource::MeshRegistry,
        entity: u64,
    ) {
        self.mesh_lifecycle
            .release_entity(meshes, &self.world, &mut self.renderer, entity);
    }

    /// Release host mesh handles before Flecs deletes the entity (POD components, no `Drop`).
    pub fn drop_heap_mesh_components(
        &mut self,
        meshes: &mut deerpunk_engine_common::resource::MeshRegistry,
        entity: u64,
    ) {
        use deerpunk_engine_common::scene::{release_mesh3d_at, release_skinned_at};
        let mesh3d = self
            .world
            .component_init::<deerpunk_engine_common::components::mesh3d::Mesh3D>();
        let skinned = self
            .world
            .component_init::<deerpunk_engine_common::components::SkinnedMesh3D>();
        if self.world.has(entity, skinned) {
            release_skinned_at(&self.world, meshes, entity, skinned);
            self.world.remove(entity, skinned);
        }
        if self.world.has(entity, mesh3d) {
            release_mesh3d_at(&self.world, meshes, entity, mesh3d);
            self.world.remove(entity, mesh3d);
        }
    }

    pub fn mesh_lifecycle_reset(&mut self) {
        self.mesh_lifecycle.reset(&mut self.renderer);
        self.renderer
            .mesh_retain(self.fallback_mesh.content_id(), 0);
    }

    /// Client-side prediction/render state (materials, mesh GPU refs). ECS cleared separately.
    pub fn reset_render_resources(&mut self) {
        self.sprite_sync_cache.clear();
        self.resolved_draw_materials.clear();
        let reclaim = self.material_store.reset_reclaim();
        self.renderer.scene.clear();
        self.mesh_lifecycle_reset();
        // GPU resources the emptied store no longer owns.
        for row in reclaim.rows {
            self.renderer.material_allocator.free_row(row);
        }
        for slot in reclaim.textures {
            self.renderer.release_texture_slot(slot);
        }
    }

    /// Release an entity's URI-resolved material, not a gamelib-owned handle.
    pub fn release_resolved_draw_material(&mut self, entity: u64) {
        if let Some(handle) = self.resolved_draw_materials.remove(&entity) {
            self.release_material(handle);
        }
    }

    /// Flecs destroys `ChildOf` descendants with their parent.
    pub fn release_resolved_draw_material_tree(&mut self, entity: u64) {
        self.release_resolved_draw_material(entity);
        if self.resolved_draw_materials.is_empty() {
            return;
        }
        let mut pending = Vec::new();
        self.world
            .for_each_child(entity, |child| pending.push(child));
        while let Some(child) = pending.pop() {
            self.release_resolved_draw_material(child);
            self.world
                .for_each_child(child, |descendant| pending.push(descendant));
        }
    }

    /// Drop one owner of a material handle (scene unload). When this was the
    /// last owner, the store entry, its GPU SSBO row and its texture slots
    /// are freed for reuse. Unknown / white handles are a no-op.
    pub fn release_material(&mut self, handle: MaterialHandle) -> MaterialReleaseOutcome {
        let outcome = self.material_store.release(handle);
        if let MaterialReleaseOutcome::Freed(release) = &outcome {
            if release.gpu_index != 0 {
                self.renderer.material_allocator.free_row(release.gpu_index);
            }
            for slot in &release.textures {
                self.renderer.release_texture_slot(*slot);
            }
        }
        outcome
    }

    /// Full client scene teardown: all ECS entities, stream state, mesh/material GPU caches.
    /// Apply one SVC replication packet (`StreamIn`, `NetDelta`, …).
    pub fn apply_replication_packet(
        &mut self,
        meshes: &mut deerpunk_engine_common::resource::MeshRegistry,
        gamedir: &Path,
        resources: &ResourceManager,
        packet: &[u8],
    ) -> bool {
        let rep = &mut self.rep as *mut ClientPrefabReplication;
        let engine = self as *mut ClientEngine;
        // SAFETY: `apply_packet` only uses disjoint fields of `ClientEngine` vs `rep`.
        unsafe { (*rep).apply_packet(&mut *engine, meshes, gamedir, resources, packet) }
    }

    /// Single client [`ecs_progress`] for this frame (after net apply, before gamelib `pre_render`).
    pub fn tick_world(&mut self, dt: f32) {
        self.particle_dt = dt.max(0.0);
        // Flecs treats zero as a request to measure wall time, not as a pause.
        if dt <= 0.0 {
            return;
        }
        deerpunk_engine_renderer::gamelib_profile::zone_begin("client.ecs.simulate");
        self.sample_net_interp();
        self.world.simulate(dt);
        // Skeletal animation after the gamelib tick + ECS simulate: players
        // set this frame are current, and the palettes are in place before
        // the render extract uploads them.
        crate::animation::run_animation_system(
            &mut self.world,
            &mut self.anim,
            &mut self.bone_buffers,
            &mut self.anim_state,
            dt.max(0.0),
        );
        deerpunk_engine_renderer::gamelib_profile::zone_end();
    }

    /// Snapshot-interpolation pass: blend captured net poses at
    /// `now - cl_interp` into `TransformComponent` (local pawn excluded —
    /// prediction owns it).
    fn sample_net_interp(&mut self) {
        // The local pawn is excluded only while prediction owns it
        // (`cl_predict` + pawn bound); with prediction off it interpolates
        // like any entity — smooth server-follow without a client sim.
        let exclude = self
            .rep
            .view_entity()
            .filter(|_| self.local_sim.skip_repl_transform);
        if self.net_interp_query.is_none() {
            let ne_id = self.world.component_init::<NetworkEntity>();
            let ni_id = self
                .world
                .component_init::<crate::network::interp::NetworkInterp>();
            let tc_id = self.world.component_init::<TransformComponent>();
            self.net_interp_query = Some(self.world.query_prepare_ids(&[ne_id, ni_id, tc_id]));
        }
        let query = self.net_interp_query.unwrap();
        crate::network::interp::sample_world(&self.world, query, exclude);
    }

    // --- Engine particles ---

    /// Load `<gamedir>/particles/*.json` into the client catalog (host init).
    pub fn init_particles_catalog(&mut self, gamedir: &std::path::Path) {
        self.particles.load_catalog(gamedir);
    }

    /// Register a game custom affector (before catalog load).
    pub fn register_particles_custom_affector(
        &mut self,
        type_name: impl Into<String>,
        f: std::sync::Arc<dyn deerpunk_engine_particles::CustomAffector>,
    ) {
        self.particles.register_custom_affector(type_name, f);
    }

    /// Register the world query hook used by `collide_world` affectors.
    pub fn set_particles_world_collider(
        &mut self,
        collider: std::sync::Arc<dyn deerpunk_engine_particles::WorldCollider>,
    ) {
        self.particles.set_world_collider(collider);
    }

    /// Spawn a burst. Plain-data payload; safe to call from a wire/svc handler.
    pub fn spawn_particles_burst(
        &mut self,
        effect: &str,
        pos: [f32; 3],
        base_vel: [f32; 3],
        payload: &deerpunk_engine_particles::SpawnPayload,
    ) {
        self.particles.spawn_burst(effect, pos, base_vel, payload);
    }

    /// Live particle count + distinct textures in the last packed frame
    /// (`r_speeds` overlay).
    pub fn particle_stats(&self) -> (usize, usize) {
        self.particles.stats()
    }

    /// Camera position for billboard orientation + `particles_test`. Mirrors
    /// the extractor's camera pick (view-entity filtered, world transform,
    /// lowest `order` first) so billboards face the camera that actually
    /// renders. A raw `TransformComponent` read is wrong for parented
    /// cameras (local offset, not world pose).
    pub fn particle_camera_pos(&mut self, view_entity: Option<u64>) -> glam::Vec3 {
        use deerpunk_engine_common::components::CameraComponent;
        let t_id = self.world.component_init::<TransformComponent>();
        let c_id = self.world.component_init::<CameraComponent>();
        let wt_id = self
            .world
            .component_init::<deerpunk_engine_common::components::WorldTransformComponent>();
        let mut best: Option<(u8, u64, glam::Vec3)> = None;
        // Transient query: collect candidates inside the scoped call, resolve
        // world poses after it (the closure cannot borrow `self.world`).
        let mut candidates: Vec<(u8, u64, TransformComponent)> = Vec::new();
        self.world
            .query_scoped_filtered(&[t_id, c_id], &[], |batches| {
                if let Some(batches) = batches {
                    for batch in batches {
                        let entities =
                            unsafe { std::slice::from_raw_parts(batch.entities, batch.count) };
                        let ts = unsafe {
                            std::slice::from_raw_parts(
                                batch.columns[0] as *const TransformComponent,
                                batch.count,
                            )
                        };
                        let cs = unsafe {
                            std::slice::from_raw_parts(
                                batch.columns[1] as *const CameraComponent,
                                batch.count,
                            )
                        };
                        for i in 0..batch.count {
                            candidates.push((cs[i].order, entities[i], ts[i]));
                        }
                    }
                }
            });
        for (order, ent, t) in candidates {
            if !crate::camera_util::camera_entity_in_view(&self.world, view_entity, ent) {
                continue;
            }
            let pos = self
                .world
                .get::<deerpunk_engine_common::components::WorldTransformComponent>(ent, wt_id)
                .map(|w| w.position)
                .unwrap_or_else(|| {
                    // Same fallback as the extractor: parent-chain
                    // world pose, not the raw local transform.
                    deerpunk_engine_common::transform_hierarchy::camera_world_pose(
                        &self.world,
                        ent,
                        &t,
                    )
                    .0
                });
            let better = match &best {
                None => true,
                Some((best_order, e, _)) => (order, ent) < (*best_order, *e),
            };
            if better {
                best = Some((order, ent, pos));
            }
        }
        best.map(|(_, _, pos)| pos).unwrap_or(glam::Vec3::ZERO)
    }

    /// Simulate + pack the particle frame. Called from `extract_scene_view`.
    fn tick_particles(&mut self, resources: &ResourceManager, dt: f32) {
        // `r_lightgrid` off → no reservations; particles fall back to the
        // scene ambient in the shader. No production CPU grid sample.
        let grid = if self.lightgrid_enabled {
            Some(self.renderer.lightgrid_mut())
        } else {
            None
        };
        crate::particles::tick(&mut self.particles, &mut self.world, dt, grid);
        // First-use texture upload + particle-pass registration (no materials).
        self.particles
            .ensure_textures_registered(resources, &mut self.renderer);
    }

    /// `r_lightgrid`: gate the particle pass's per-emitter light grid ambient.
    /// The host syncs this from the cvar each frame.
    pub fn set_lightgrid_enabled(&mut self, enabled: bool) {
        self.lightgrid_enabled = enabled;
    }

    pub fn refresh_stream_meshes(
        &mut self,
        meshes: &mut deerpunk_engine_common::resource::MeshRegistry,
        gamedir: &Path,
        resources: &ResourceManager,
    ) {
        let entities = self.rep.replicated_entities();
        for entity in entities {
            let _ = deerpunk_engine_common::scene::resolve_mesh3d_uri(
                &self.world,
                meshes,
                gamedir,
                resources,
                entity,
            );
            let _ = crate::draw_material_resolve::resolve_draw_material_uri(
                self, resources, entity, false,
            );
            self.mesh_adopt_entity(meshes, entity);
        }
    }

    pub fn flush_client_scene(
        &mut self,
        meshes: &mut deerpunk_engine_common::resource::MeshRegistry,
    ) {
        let ids: Vec<u64> = self
            .world
            .inspect_entities()
            .into_iter()
            .map(|e| e.id)
            .collect();
        log::info!("[client] flush scene — destroying {} entities", ids.len());
        for &id in &ids {
            self.mesh_release_entity(meshes, id);
            self.drop_heap_mesh_components(meshes, id);
        }
        for id in ids {
            self.world.destroy(id);
        }
        meshes.clear();
        self.renderer.scene.clear();
        self.world.simulate(0.0);
        self.rep.reset_stream_state();
        self.mesh_lifecycle.reset_tracking();
        self.reset_render_resources();
        self.pending_debug_draw = DebugDraw::new();
        self.audio_started.clear();
        self.server_sound_loops.clear();
        self.usercmd_channel.reset();
        self.low_tickrate = None;
        self.local_sim.clear();
        self.lightgrid.clear();
        self.audio_query = None;
        if self.extractor.is_some() {
            self.init_extractor();
        }
    }

    pub fn fallback_mesh(&self) -> &Arc<Mesh> {
        &self.fallback_mesh
    }

    /// Mutable debug line buffer for the next surface render.
    pub fn debug_draw(&mut self) -> &mut DebugDraw {
        &mut self.pending_debug_draw
    }

    /// Primary surface camera's world view-projection + eye, for debug overlays
    /// that cull against the frame the debug pass draws into.
    pub fn camera_cull(&self) -> crate::lightgrid_show::CameraCull {
        self.camera_cull
    }

    pub fn advance_time(&mut self, dt: f32) {
        self.time += dt.max(0.0);
    }

    pub fn time(&self) -> f32 {
        self.time
    }

    pub fn set_relative_mouse(&mut self, on: bool) {
        self.app.set_relative_mouse(on);
    }

    /// `in_joystick`: enable/disable the native game controller.
    pub fn set_joystick_enabled(&mut self, on: bool) {
        self.app.set_joystick_enabled(on);
    }

    /// Motor support of the open pad (bit 0 body, bit 1 triggers); 0 = none.
    pub fn haptic_caps(&self) -> u8 {
        self.app.haptic_caps()
    }

    /// Forward a haptic request to the open pad (see [`App::rumble`]).
    pub fn rumble(
        &mut self,
        low: f32,
        high: f32,
        left_trigger: f32,
        right_trigger: f32,
        duration_ms: u32,
    ) -> Result<(), String> {
        self.app
            .rumble(low, high, left_trigger, right_trigger, duration_ms)
    }

    /// Stop the pad's motors (level shutdown / disconnect).
    pub fn stop_haptics(&mut self) {
        self.app.stop_rumble();
    }

    /// Focus as of the last OS event poll, also used by voice capture.
    pub fn window_focused(&self) -> bool {
        self.app.window_focused()
    }

    /// Poll OS events into [`Self::input`]. Returns `false` on quit.
    pub fn poll_events(&mut self) -> bool {
        if !self.app.poll_events(&mut self.input) {
            return false;
        }
        if let Some((w, h)) = self.app.take_pending_resize() {
            self.resize_window(w, h);
        }
        // Focus loss must never leave the microphone open — and an explicit
        // reopen stays refused until focus returns.
        let focus_lost = self.app.take_pending_focus_lost();
        if let Some(voice) = self.voice.as_mut() {
            if focus_lost {
                voice.capture_stop();
            }
            voice.set_window_focused(self.app.window_focused());
        }
        true
    }

    /// Swapchain + HDR/depth/postfx + logical frame size (see [`Renderer::resize_framebuffer`]).
    pub fn resize_window(&mut self, width: u32, height: u32) {
        let w = width.max(1);
        let h = height.max(1);
        deerpunk_engine_common::frame::set_frame_size(w, h);
        self.renderer.resize_framebuffer(w, h);
        self.apply_ui_viewport(w, h);
        log::info!("[client] window resized to {w}x{h}");
    }

    fn handle_surface_frame_error(&mut self, err: deerpunk_engine_renderer::FrameError) {
        use deerpunk_engine_renderer::FrameError;
        match err {
            FrameError::SurfaceOutdated | FrameError::SurfaceLost => {
                let (w, h) = self.app.framebuffer_size();
                self.resize_window(w, h);
            }
            FrameError::SurfaceOccluded | FrameError::SurfaceTimeout => {
                self.surface_retry_at =
                    std::time::Instant::now() + std::time::Duration::from_millis(100);
            }
            FrameError::SurfaceValidation => {
                log::warn!("[client] surface validation error — reconfiguring");
                let (w, h) = self.app.framebuffer_size();
                self.resize_window(w, h);
            }
        }
    }

    /// Apply gameinfo window title + icon (call after gamedir / gameinfo are known).
    pub fn apply_window_identity(&mut self, title: &str, icon_path: Option<&Path>) {
        self.app.set_title(title);
        if let Some(path) = icon_path {
            self.app.set_icon_from_path(path);
        }
    }

    /// Install an audio backend and init it against `gamedir` (banks in `{gamedir}/sound`).
    pub fn set_audio_backend(
        &mut self,
        mut backend: Box<dyn AudioBackend>,
        gamedir: &std::path::Path,
        assets: &ResourceManager,
    ) {
        // Swap one at a time: the old backend detaches its renderer/mixer
        // before the new one inits against the output.
        if let Some(mut old) = self.audio.take() {
            old.shutdown();
        }
        if self.audio_output.is_none() {
            match AudioOutput::open() {
                Ok(output) => self.audio_output = Some(output),
                Err(e) => {
                    log::warn!("[client] audio output open failed: {e} — audio disabled");
                    return;
                }
            }
        }
        self.audio_assets = assets;
        let ctx = crate::audio::AudioInitContext {
            gamedir,
            output: self.audio_output.as_ref().unwrap().handle(),
        };
        let ok = backend.init(&ctx);
        if !ok {
            log::warn!("[client] audio backend init failed; audio disabled");
        }
        self.audio = if ok { Some(backend) } else { None };
    }

    /// Whether a backend is installed and running (`s_play` etc. reach it).
    pub fn audio_backend_ready(&self) -> bool {
        self.audio.is_some()
    }

    /// Shut down and drop the backend, keeping the SDL output for the next one.
    pub fn clear_audio_backend(&mut self) {
        if let Some(mut backend) = self.audio.take() {
            backend.shutdown();
        }
        self.audio_assets = std::ptr::null();
    }

    /// Master volume for the next audio update (`s_volume`).
    pub fn set_audio_volume(&mut self, volume: f32) {
        self.audio_volume = volume.clamp(0.0, 1.0);
    }

    /// One-shot Studio event at the listener (UI / non-positional).
    pub fn audio_play_2d(
        &mut self,
        event: &str,
        volume: f32,
        params: &[(&str, f32)],
        instance_id: u32,
    ) {
        if let Some(a) = self.audio.as_mut() {
            with_audio_assets(self.audio_assets, |assets| {
                a.play_event_2d(assets, event, volume, params, instance_id);
            });
        }
    }

    /// One-shot Studio event at a world position.
    pub fn audio_play_3d(
        &mut self,
        event: &str,
        origin: [f32; 3],
        volume: f32,
        params: &[(&str, f32)],
    ) {
        if let Some(a) = self.audio.as_mut() {
            with_audio_assets(self.audio_assets, |assets| {
                a.play_event_3d(assets, event, origin, volume, params);
            });
        }
    }

    /// Start a looping event attached to a client-world entity.
    pub fn audio_start_attached(
        &mut self,
        entity: u64,
        event: &str,
        origin: [f32; 3],
        volume: f32,
    ) {
        if let Some(a) = self.audio.as_mut() {
            with_audio_assets(self.audio_assets, |assets| {
                a.start_attached(assets, entity, event, origin, volume);
            });
            self.audio_started.insert(entity);
        }
    }

    /// Stop the attached event for a client-world entity.
    pub fn audio_stop_attached(&mut self, entity: u64) {
        if let Some(a) = self.audio.as_mut() {
            a.stop_attached(entity);
        }
        self.audio_started.remove(&entity);
    }

    pub fn audio_apply_play(&mut self, rpc: &SoundPlayRpc) {
        let params: Vec<(&str, f32)> = rpc.params.iter().map(|(n, v)| (n.as_str(), *v)).collect();
        if rpc.is_2d() {
            self.audio_play_2d(&rpc.event, rpc.volume, &params, rpc.sound_id);
            return;
        }
        if rpc.is_loop() {
            let key = rpc.sound_id as u64;
            if let Some(a) = self.audio.as_mut() {
                with_audio_assets(self.audio_assets, |assets| {
                    a.start_attached(assets, key, &rpc.event, rpc.origin, rpc.volume);
                });
            }
            self.server_sound_loops.insert(
                rpc.sound_id,
                ServerLoopSound {
                    net_id: rpc.net_id,
                    origin: rpc.origin,
                },
            );
            return;
        }
        self.audio_play_3d(&rpc.event, rpc.origin, rpc.volume, &params);
    }

    pub fn audio_apply_stop(&mut self, sound_id: u32) {
        let key = sound_id as u64;
        if let Some(a) = self.audio.as_mut() {
            a.stop_instance(sound_id);
            a.stop_attached(key);
        }
        self.server_sound_loops.remove(&sound_id);
    }

    pub fn server_loops_with_net_id(&self) -> Vec<(u32, u16)> {
        self.server_sound_loops
            .iter()
            .filter(|(_, s)| s.net_id != 0)
            .map(|(&id, s)| (id, s.net_id))
            .collect()
    }

    pub fn set_server_loop_origin(&mut self, sound_id: u32, origin: [f32; 3]) {
        if let Some(s) = self.server_sound_loops.get_mut(&sound_id) {
            s.origin = origin;
        }
    }

    /// Enumerate events the backend knows about (inspector / tools).
    pub fn audio_merge_sound_events(
        &mut self,
        registry: &deerpunk_engine_common::sound_event::SoundEventRegistry,
    ) {
        if let Some(a) = self.audio.as_mut() {
            a.merge_sound_events(registry);
        }
    }

    pub fn audio_list_events(&self) -> Vec<AudioEventInfo> {
        self.audio
            .as_ref()
            .map(|a| a.list_events())
            .unwrap_or_default()
    }

    /// Listener + attached-sound positions for entities with `SoundEmitter`.
    fn audio_tick(&mut self, listener: AudioListener) {
        if self.audio.is_none() {
            return;
        }

        // Auto-start autoplaying emitters, collect fresh positions for started ones.
        let t_id = self.world.component_init::<TransformComponent>();
        let se_id = self.world.component_init::<SoundEmitter>();
        let q = match self.audio_query {
            Some(q) => q,
            None => {
                let q = self.world.query_prepare_ids(&[t_id, se_id]);
                self.audio_query = Some(q);
                q
            }
        };

        let mut attached: Vec<(u64, [f32; 3])> = Vec::new();
        let mut to_start: Vec<(u64, [f32; 3], f32, String)> = Vec::new();
        if let Some(batches) = self.world.query_batches(q) {
            for batch in batches {
                let count = batch.count;
                let ents = unsafe { std::slice::from_raw_parts(batch.entities, count) };
                let transforms = unsafe {
                    std::slice::from_raw_parts(batch.columns[0] as *const TransformComponent, count)
                };
                let emitters = unsafe {
                    std::slice::from_raw_parts(batch.columns[1] as *const SoundEmitter, count)
                };
                for (i, e) in ents.iter().enumerate() {
                    let emitter = &emitters[i];
                    let event = emitter.event_str();
                    if event.is_empty() {
                        continue;
                    }
                    let pos = transforms[i].position.to_array();
                    if self.audio_started.contains(e) {
                        attached.push((*e, pos));
                    } else if emitter.autoplay {
                        to_start.push((*e, pos, emitter.volume, event.to_string()));
                    }
                }
            }
        }

        let assets_ptr = self.audio_assets;
        let Some(backend) = self.audio.as_mut() else {
            return;
        };
        with_audio_assets(assets_ptr, |assets| {
            for (e, pos, volume, event) in to_start {
                log::info!("[client] audio: autoplay event '{event}' on entity {e:#x}");
                backend.start_attached(assets, e, &event, pos, volume);
                self.audio_started.insert(e);
                attached.push((e, pos));
            }
        });

        for (&sid, st) in &self.server_sound_loops {
            attached.push((sid as u64, st.origin));
        }

        backend.update(&listener, &attached, self.audio_volume);
    }

    /// Gamelib `v1:audio:set_world_mesh` — mesh from client world entity.
    pub fn install_audio_world_mesh(
        &mut self,
        meshes: &deerpunk_engine_common::resource::MeshRegistry,
        entity: u64,
    ) -> bool {
        let mesh_id = self
            .world
            .component_init::<deerpunk_engine_common::components::Mesh3D>();
        let ptr = self.world.get_raw(entity, mesh_id);
        if ptr.is_null() {
            return false;
        }
        let mesh3d =
            unsafe { &*(ptr as *const deerpunk_engine_common::components::mesh3d::Mesh3D) };
        let Some(mesh) = meshes.get(mesh3d.mesh) else {
            return false;
        };
        let Some(backend) = self.audio.as_mut() else {
            return false;
        };
        backend.set_world_scene(mesh.as_ref());
        true
    }

    /// Init RmlUi from `{ui_root}` (usually `{gamedir}/ui`). Widgets via [`UiController`].
    pub fn init_ui(&mut self, ui_root: impl Into<PathBuf>) {
        // Re-init: the old runtime's `Drop` tears the registry down; mirror it
        // on the renderer side and forget tracked ids/sprites.
        self.ui.take();
        self.purge_ui_surfaces();
        let ui_root = ui_root.into();
        log::info!("[client] init_ui from {}", ui_root.display());
        let (w, h) = self.app.framebuffer_size();
        let assets = Box::new(UiDirAssets::new(ui_root));
        let ui = UiRuntime::new(assets, (w, h), "main");
        if !ui.is_ready() {
            log::error!("[client] UiRuntime failed — no UI this session");
            return;
        }
        let dp = self.ui_content_scale();
        ui.set_dp_ratio(dp);
        self.ui_screen = (w, h);
        self.ui_dp = dp;
        self.ui = Some(ui);
    }

    /// Close all documents, then `Rml::Shutdown`. Idempotent.
    pub fn shutdown_ui(&mut self) {
        self.ui_controller.clear();
        if let Some(ui) = self.ui.take() {
            drop(ui);
            log::info!("[client] RmlUi shutdown OK");
        }
        self.purge_ui_surfaces();
    }

    pub fn init_extractor(&mut self) {
        self.extractor = Some(RenderExtractor::new(&mut self.world));
    }

    /// Enable the `cl_xf_audit` full-walk world-pose check (debug only).
    pub fn set_transform_audit(&mut self, on: bool) {
        if self.transform_audit != on {
            log::info!("[xf_audit] enabled={on}");
        }
        self.transform_audit = on;
    }

    /// Switch the sync to the `cl_xf_fullwalk` every-table walk (debug only).
    pub fn set_transform_fullwalk(&mut self, on: bool) {
        self.transform_fullwalk = on;
    }

    pub fn extract_scene(
        &mut self,
        meshes: &mut deerpunk_engine_common::resource::MeshRegistry,
        resources: &ResourceManager,
    ) -> RenderScene {
        self.extract_scene_view(meshes, resources, None, true)
    }

    /// Extract with optional view entity (server `SetView` net pawn).
    pub fn extract_scene_view(
        &mut self,
        meshes: &mut deerpunk_engine_common::resource::MeshRegistry,
        resources: &ResourceManager,
        view_entity: Option<u64>,
        draw_world: bool,
    ) -> RenderScene {
        let mut extract_gpu = deerpunk_engine_renderer::SceneExtractGpuStats::default();

        self.sweep_dead_scene_slots();
        let root = resources.base_dir();
        // Cvar-driven shader variants (`define=NAME:cvar`) compile first, so
        // the shadow/G-buffer ensures below see every loaded variant —
        // including ones the frame's cvar sync just activated — and compile
        // their twins in the same frame.
        self.shader_registry.ensure_cvar_variants(&root);
        // Shadow caster shader variants compile lazily: while `r_shadows` is
        // on, every loaded variant gets its `DEERPUNK_SHADOW_CASTER` twin
        // (covering shaders that loaded while it was off); off, nothing
        // compiles.
        if self.renderer.shadows_enabled() {
            self.shader_registry.ensure_shadow_variants(&root);
        }
        // Same lazy scheme for the geometry prepass's `DEERPUNK_GBUFFER`
        // twins (`r_gbuffer 1`); the two ensures skip each other's variants.
        if self.renderer.gbuffer_enabled() {
            self.shader_registry.ensure_gbuffer_variants(&root);
        }
        self.renderer.bind_mesh_registry(meshes);
        {
            // Client light grid → GPU: apply the pending sparse export and the
            // live `r_lightgrid` gate before this frame's pass graph runs.
            let export = self.lightgrid.take_gpu_export();
            self.renderer
                .lightgrid_sync(export.as_ref(), self.lightgrid_enabled);
        }
        let mut sync_visited = None;
        let mut sync_unchanged = None;
        if let Some(ext) = self.extractor.as_ref() {
            let _z = deerpunk_engine_renderer::gamelib_profile::zone_scope("extract.sync_world");
            let sync_start = std::time::Instant::now();
            let mode = if self.transform_fullwalk {
                deerpunk_engine_common::transform_hierarchy::SyncMode::FullWalk
            } else {
                deerpunk_engine_common::transform_hierarchy::SyncMode::ChangeDetected
            };
            let sync_stats = ext.sync_world_transforms(&mut self.world, mode);
            extract_gpu.sync_world_ms = sync_start.elapsed().as_secs_f32() * 1000.0;
            extract_gpu.sync_world_unchanged = sync_stats.unchanged;
            sync_visited = Some(sync_stats.visited);
            sync_unchanged = Some(sync_stats.unchanged);
            // Sprite3D materialization: Mesh3D(quad) + DrawMaterial(sprite3d).
            let sprite_start = std::time::Instant::now();
            self.sync_sprites(resources, meshes);
            extract_gpu.sync_world_ms += sprite_start.elapsed().as_secs_f32() * 1000.0;
        }
        if self.transform_audit {
            self.audit_frames += 1;
            if self.audit_frames == 1 {
                for line in
                    deerpunk_engine_common::transform_hierarchy::dump_light_chains(&self.world)
                {
                    log::warn!("{}", line);
                }
            }
            let rows =
                deerpunk_engine_common::transform_hierarchy::audit_world_transforms(&self.world);
            if !rows.is_empty() {
                let mut new_rows = 0usize;
                for row in &rows {
                    if self.transform_audit_reported.insert(row.entity) {
                        new_rows += 1;
                        log::warn!(
                            "[xf_audit] stale entity {} parent {:?} depth {} comps {:?} \
                             stored {:?} expected {:?} stale_ancestors {:?}",
                            row.entity,
                            row.parent,
                            row.depth,
                            row.components,
                            row.stored.map(|s| s.position),
                            row.expected.position,
                            row.stale_ancestors,
                        );
                    }
                }
                log::warn!(
                    "[xf_audit] frame {}: {} stale rows ({} new), sync visited {:?} unchanged {:?}",
                    self.audit_frames,
                    rows.len(),
                    new_rows,
                    sync_visited,
                    sync_unchanged,
                );
            } else if self.audit_frames % 60 == 1 {
                log::warn!(
                    "[xf_audit] frame {}: 0 stale rows, sync visited {:?} unchanged {:?}",
                    self.audit_frames,
                    sync_visited,
                    sync_unchanged,
                );
            }
        }
        {
            // Engine particles: simulate + pack the instanced frame before
            // extraction so fresh data is drawn the same frame.
            let _z = deerpunk_engine_renderer::gamelib_profile::zone_scope("extract.particles");
            self.tick_particles(resources, self.particle_dt);
        }
        let mut scene = self
            .extractor
            .as_mut()
            .map(|e| {
                e.extract(
                    &self.world,
                    meshes,
                    &mut self.renderer.scene,
                    view_entity,
                    &mut self.material_store,
                    &mut self.renderer.material_allocator,
                    &self.renderer.gpu.device,
                    &self.renderer.gpu.queue,
                    &self.shader_registry,
                    &mut extract_gpu,
                    &mut self.renderer.terrain_families,
                    draw_world,
                )
            })
            .unwrap_or_else(RenderScene::new);
        let post_start = std::time::Instant::now();
        // Decals can force the receiver prepass independently of r_gbuffer.
        if !scene.decals.is_empty() && !self.renderer.gbuffer_enabled() {
            self.shader_registry.ensure_gbuffer_variants(&root);
        }
        scene.game_time = self.time;
        {
            // One GPU light grid request per eligible model (game-provided
            // baked-light entities); the result index rides `material_data.w`
            // into this frame's scene upload. No CPU grid sample.
            let _z = deerpunk_engine_renderer::gamelib_profile::zone_scope("extract.lightgrid");
            let (scene, grid) = self.renderer.scene_and_lightgrid_mut();
            scene.sync_grid(grid);
        }
        {
            let _z = deerpunk_engine_renderer::gamelib_profile::zone_scope("extract.bones");
            self.fill_bone_palettes(&mut scene);
        }
        {
            let _z = deerpunk_engine_renderer::gamelib_profile::zone_scope("extract.sky");
            self.fill_procedural_sky(&mut scene);
        }
        extract_gpu.post_ms = post_start.elapsed().as_secs_f32() * 1000.0;
        self.renderer.note_extract_gpu_stats(extract_gpu);
        scene
    }

    /// Insert one persistent scene slot from an FFI record. The slot stays
    /// until [`Self::scene_remove`] or until its entity is destroyed
    /// ([`Self::sweep_dead_scene_slots`]). Bounds are world-space and taken
    /// as-is; `bin_count == 0` draws the whole mesh, face 0.
    pub fn scene_insert(
        &mut self,
        meshes: &deerpunk_engine_common::resource::MeshRegistry,
        desc: &deerpunk_engine_common::scene_submit::SceneSubmit,
    ) -> Option<deerpunk_engine_common::scene_submit::SceneSlot> {
        if let Err(reason) = desc.validate() {
            log::error!("[scene] insert refused: {reason}");
            return None;
        }
        let mesh = deerpunk_engine_common::resource::mesh_handle::MeshHandle(desc.mesh as usize);
        if !mesh.is_valid() || meshes.get(mesh).is_none() {
            return None;
        }
        let material = deerpunk_engine_common::material::MaterialHandle(desc.material);
        let Some(entry) = self.material_store.get(material) else {
            return None;
        };
        if entry.shader == 0 {
            return None;
        }
        let shader_id = entry.shader;
        let material_id = self.material_store.resolve_gpu(
            material,
            &mut self.renderer.material_allocator,
            &self.renderer.gpu.device,
            &self.renderer.gpu.queue,
        );
        let model = glam::Mat4::from_scale_rotation_translation(
            glam::Vec3::from_array(desc.scale),
            glam::Quat::from_xyzw(
                desc.rotation[0],
                desc.rotation[1],
                desc.rotation[2],
                desc.rotation[3],
            ),
            glam::Vec3::from_array(desc.position),
        )
        .to_cols_array_2d();
        let bounds = deerpunk_engine_renderer::Aabb::from_min_max(
            glam::Vec3::from_array(desc.bounds_min),
            glam::Vec3::from_array(desc.bounds_max),
        );
        let mut flags = 0;
        if self
            .shader_registry
            .get(shader_id)
            .is_some_and(|def| def.mesh_transparent())
        {
            flags |= deerpunk_engine_renderer::SCENE_FLAG_TRANSPARENT;
        }
        let bins: Vec<deerpunk_engine_renderer::SceneBin> = if desc.bin_count == 0 {
            Vec::new()
        } else {
            let src = unsafe { std::slice::from_raw_parts(desc.bins, desc.bin_count as usize) };
            src.iter()
                .map(|b| deerpunk_engine_renderer::SceneBin {
                    first_index: b.first_index,
                    index_count: b.index_count,
                    face: b.face,
                })
                .collect()
        };
        self.renderer
            .scene
            .insert(deerpunk_engine_renderer::SceneRecord {
                family: deerpunk_engine_renderer::gpu_scene::FAMILY_STATIC,
                mesh,
                shader_id,
                material_id,
                uniform_aux: desc.uniform_aux,
                grid_eligible: false,
                layer_mask: desc.layer_mask,
                model,
                bounds,
                entity_id: desc.entity,
                flags,
                bins: &bins,
            })
    }

    /// Rewrite `material_data.y` of one persistent slot.
    pub fn scene_update_aux(
        &mut self,
        slot: deerpunk_engine_common::scene_submit::SceneSlot,
        aux: u32,
    ) -> bool {
        self.renderer.scene.update_aux(slot, aux)
    }

    /// New material for one persistent slot: resolves the GPU row and re-keys
    /// the slot into the material's shader batch.
    pub fn scene_update_material(
        &mut self,
        slot: deerpunk_engine_common::scene_submit::SceneSlot,
        material: deerpunk_engine_common::material::MaterialHandle,
    ) -> bool {
        let Some(entry) = self.material_store.get(material) else {
            return false;
        };
        if entry.shader == 0 {
            return false;
        }
        let shader_id = entry.shader;
        let material_id = self.material_store.resolve_gpu(
            material,
            &mut self.renderer.material_allocator,
            &self.renderer.gpu.device,
            &self.renderer.gpu.queue,
        );
        let transparent = self
            .shader_registry
            .get(shader_id)
            .is_some_and(|def| def.mesh_transparent());
        self.renderer
            .scene
            .update_material(slot, material_id, shader_id, transparent)
    }

    /// Hide / show one persistent slot.
    pub fn scene_set_hidden(
        &mut self,
        slot: deerpunk_engine_common::scene_submit::SceneSlot,
        hidden: bool,
    ) -> bool {
        self.renderer.scene.set_hidden(slot, hidden)
    }

    /// Remove one persistent slot. Its id is reused by later inserts.
    pub fn scene_remove(&mut self, slot: deerpunk_engine_common::scene_submit::SceneSlot) -> bool {
        self.renderer.scene.remove(slot)
    }

    /// Scene clear epoch: changes when `clear()` dropped every persistent
    /// slot; submitters compare it to drop cached slot ids.
    pub fn scene_epoch(&self) -> u64 {
        self.renderer.scene.clear_epoch()
    }

    /// The `client_world::set` path for a `MultiMesh3D` component
    /// (host-side size match). Lands the component bytes verbatim, then —
    /// when the entity already has a live multimesh slot built from the SAME
    /// group-array identity — applies the mask words straight into the slot's
    /// `scene_masks` range: no groups touch, no allocation, and a plain
    /// no-op when the words match the slot's current mask. A first set (or a
    /// changed array identity) does nothing extra here; the scene sync
    /// builds or rebuilds the slot's GPU group table from the caller-owned
    /// arrays at the next extract.
    pub fn multi_mesh_set(
        &mut self,
        entity: u64,
        comp: ComponentId,
        data: *const std::ffi::c_void,
        size: usize,
    ) {
        let renderer = unsafe { &*(data as *const MultiMesh3D) };
        if let Err(reason) = renderer.validate() {
            log::error!("[scene] multimesh set for entity {entity:#x} rejected: {reason}");
            return;
        }
        self.world.set_raw(entity, comp, data, size);
        if let Some((slot, groups_ptr, groups_count)) = self
            .extractor
            .as_ref()
            .and_then(|e| e.multimesh_slot_info(entity))
        {
            if groups_ptr == renderer.groups && groups_count == renderer.group_count {
                // SAFETY: mask words alive per the component's pointer
                // contract (inline words or the caller-owned row the setter
                // points at).
                let words = unsafe { renderer.mask_words_slice() };
                self.renderer.scene.update_mask(slot, words);
            }
        }
    }

    /// Remove every persistent slot whose entity is gone. Runs once per frame
    /// from `extract_scene_view`; dead ids park in a reused scratch vec.
    /// Slots with `entity_id == 0` are the submitter's own responsibility.
    fn sweep_dead_scene_slots(&mut self) {
        self.dead_scene_slots.clear();
        for slot in self.renderer.scene.live_slots() {
            let entry = self.renderer.scene.entry(slot);
            // Group rows ride with their owner slot; the sweep checks the
            // owner's entity only.
            if entry.group_of.is_some() {
                continue;
            }
            let entity = entry.entity_id;
            if entity != 0 && !self.world.is_alive(entity) {
                self.dead_scene_slots.push(slot);
            }
        }
        for &slot in &self.dead_scene_slots {
            self.renderer.scene.remove(slot);
        }
    }

    pub fn bone_buffer_alloc(&mut self, bone_count: usize) -> BoneBufferHandle {
        self.bone_buffers.alloc(bone_count)
    }

    pub fn bone_buffer_free(&mut self, handle: BoneBufferHandle) {
        self.bone_buffers.free(handle);
    }

    pub fn bone_buffer_write(&mut self, handle: BoneBufferHandle, mats: &[glam::Mat4]) -> bool {
        self.bone_buffers.write(handle, mats)
    }

    // ── Skeletal animation resources (`v1:anim` binds) ──

    /// Deserializes a `.ozz` skeleton archive. `0` on failure (engine log has the cause).
    pub fn anim_skeleton_load(&mut self, bytes: &[u8]) -> u32 {
        self.anim.skeleton_load(bytes)
    }

    /// Deserializes a `.ozz` clip archive. `0` on failure (engine log has the cause).
    pub fn anim_animation_load(&mut self, bytes: &[u8]) -> u32 {
        self.anim.animation_load(bytes)
    }

    /// Builds a skeleton from raw joint data (depth-first parents + SoA rest
    /// pose). `0` on failure (engine log has the cause).
    pub fn anim_skeleton_build(
        &mut self,
        parents: &[i16],
        rest_soa: &[f32],
        names: Option<&[&str]>,
    ) -> u32 {
        self.anim.skeleton_build(parents, rest_soa, names)
    }

    /// Builds a clip from raw per-track keyframes (flat 12-f32 records).
    /// `0` on failure (engine log has the cause).
    pub fn anim_animation_build(&mut self, duration: f32, track_count: usize, keys: &[f32]) -> u32 {
        self.anim.animation_build(duration, track_count, keys)
    }

    /// Stores one skin's inverse-bind matrices (glTF joint-list order,
    /// column-major). `0` for an empty set.
    pub fn anim_bind_set(&mut self, inverse_binds: Vec<glam::Mat4>) -> u32 {
        self.anim.bind_set(inverse_binds)
    }

    pub fn anim_skeleton_free(&mut self, handle: u32) {
        self.anim.skeleton_free(handle);
    }

    pub fn anim_animation_free(&mut self, handle: u32) {
        self.anim.animation_free(handle);
    }

    pub fn anim_bind_free(&mut self, handle: u32) {
        self.anim.bind_free(handle);
    }

    /// Index of the clip in `handles` whose name matches (case-insensitive); `-1` = none.
    pub fn anim_clip_find(&self, handles: &[u32], name: &str) -> i32 {
        self.anim.clip_find(handles, name)
    }

    /// `(skeletons, clips, bind_poses)` live counts; also logged for leak diagnostics.
    pub fn anim_stats(&self) -> (usize, usize, usize) {
        let counts = self.anim.pool_counts();
        log::info!(
            "[anim] pools: skeletons={} clips={} bind_poses={}",
            counts.0,
            counts.1,
            counts.2
        );
        counts
    }

    /// Matrices of every palette a live skinned scene slot references — the
    /// per-frame part of skinned animation (slot rows themselves are diffed).
    fn fill_bone_palettes(&mut self, scene: &mut RenderScene) {
        use std::collections::HashSet;
        let mut seen = HashSet::new();
        scene.bone_palettes.clear();
        for slot in self.renderer.scene.live_slots() {
            let entry = self.renderer.scene.entry(slot);
            if entry.meta.flags & deerpunk_engine_renderer::gpu_scene::SCENE_FLAG_SKINNED == 0 {
                continue;
            }
            let palette = entry.meta.aux;
            if palette == 0 || !seen.insert(palette) {
                continue;
            }
            if let Some(mats) = self.bone_buffers.matrices(BoneBufferHandle(palette)) {
                let matrices = mats.iter().map(|m| m.to_cols_array_2d()).collect();
                scene.bone_palettes.push(BonePaletteUpload {
                    handle: palette,
                    matrices,
                });
            }
        }
    }

    pub fn set_draw_ui(&mut self, draw: bool) {
        self.draw_ui = draw;
    }

    pub fn ui_runtime(&self) -> Option<&UiRuntime> {
        self.ui.as_ref()
    }

    pub fn ui_load(&mut self, id: &str) -> Result<(), String> {
        let Some(ui) = self.ui.as_ref() else {
            return Err("ui runtime not ready".into());
        };
        // Load goes through RmlUi file interface → UiDirAssets (asset root).
        // Later: ResourceManager `ui://…` can feed the same path.
        self.ui_controller.load(ui, id)
    }

    pub fn ui_unload(&mut self, id: &str) -> Result<(), String> {
        self.ui_controller.unload(id)
    }

    pub fn ui_show(&mut self, id: &str) -> Result<(), String> {
        self.ui_controller.show(id)
    }

    pub fn ui_hide(&mut self, id: &str) -> Result<(), String> {
        self.ui_controller.hide(id)
    }

    pub fn ui_lua_eval(&mut self, code: &str) -> Result<(), String> {
        deerpunk_ui::lua_eval(code);
        Ok(())
    }

    pub fn ui_data_model_set_bool(
        &mut self,
        document: &str,
        field: &str,
        value: bool,
    ) -> Result<(), String> {
        if self.ui.is_none() {
            return Err("ui runtime not ready".into());
        }
        self.ui_controller
            .data_model_set(document, field, deerpunk_ui::DataModelValue::Bool(value))
    }

    pub fn ui_data_model_set_number(
        &mut self,
        document: &str,
        field: &str,
        value: f64,
    ) -> Result<(), String> {
        if self.ui.is_none() {
            return Err("ui runtime not ready".into());
        }
        self.ui_controller.data_model_set(
            document,
            field,
            deerpunk_ui::DataModelValue::Number(value),
        )
    }

    pub fn ui_data_model_set_string(
        &mut self,
        document: &str,
        field: &str,
        value: &str,
    ) -> Result<(), String> {
        if self.ui.is_none() {
            return Err("ui runtime not ready".into());
        }
        self.ui_controller.data_model_set(
            document,
            field,
            deerpunk_ui::DataModelValue::String(value.to_string()),
        )
    }

    pub fn ui_data_model_apply(
        &mut self,
        document: &str,
        ops: &[deerpunk_ui::DataModelOp],
    ) -> Result<(), String> {
        if self.ui.is_none() {
            return Err("ui runtime not ready".into());
        }
        self.ui_controller.data_model_apply(document, ops)
    }

    // ── Offscreen UI surfaces + screen sprites (`v1:ui` gamelib API) ──

    /// Gamelib `v1:ui:surface_create`: offscreen RmlUi context + geometry
    /// builder; tracked so [`Self::pump_ui_surfaces`] streams its frames.
    pub fn ui_surface_create(&mut self, id: u32, w: i32, h: i32) -> Result<(), String> {
        let Some(ui) = self.ui.as_mut() else {
            return Err("ui runtime not ready".into());
        };
        ui.surface_create(id, w, h)?;
        if !self.ui_surfaces.contains(&id) {
            self.ui_surfaces.push(id);
        }
        Ok(())
    }

    /// Gamelib `v1:ui:surface_destroy`: registry close + renderer-side
    /// teardown (RT, caches) so `surface_texture(id)` stops resolving.
    pub fn ui_surface_destroy(&mut self, id: u32) {
        if let Some(ui) = self.ui.as_mut() {
            ui.surface_destroy(id);
        }
        self.ui_surfaces.retain(|&x| x != id);
        self.renderer.destroy_surface(id);
    }

    /// Gamelib `v1:ui:surface_load_document`. `path` is UI-base-relative.
    pub fn ui_surface_load_document(&mut self, id: u32, path: &str) -> Result<(), String> {
        let Some(ui) = self.ui.as_ref() else {
            return Err("ui runtime not ready".into());
        };
        ui.surface_load_document(id, path)
    }

    /// Gamelib `v1:ui:surface_data_model_open`: opens `model` on the surface
    /// context. `code` is a Lua expression evaluating to the model table, or
    /// a `.lua` path (UI-base-relative) whose chunk returns it.
    pub fn ui_surface_data_model_open(
        &mut self,
        id: u32,
        model: &str,
        code: &str,
    ) -> Result<(), String> {
        let Some(ui) = self.ui.as_ref() else {
            return Err("ui runtime not ready".into());
        };
        ui.surface_data_model_open(id, model, code)
    }

    /// Gamelib `v1:ui:surface_data_model_apply`: batch-write the model named
    /// by the surface document's `data-model` attribute.
    pub fn ui_surface_data_model_apply(
        &mut self,
        id: u32,
        ops: &[deerpunk_ui::DataModelOp],
    ) -> Result<(), String> {
        let Some(ui) = self.ui.as_ref() else {
            return Err("ui runtime not ready".into());
        };
        ui.surface_data_model_apply(id, ops)
    }

    /// Gamelib `v1:ui:screen_sprite`: queue one screen-space sprite
    /// (framebuffer px, top-left origin; `texture` is a surface id) for this
    /// frame. Re-push every frame — the list is drained on each flush.
    pub fn ui_screen_sprite(&mut self, texture: u32, x: f32, y: f32, w: f32, h: f32) {
        self.ui_screen_sprites.push(ScreenSprite {
            texture,
            x,
            y,
            w,
            h,
        });
    }

    /// Gamelib `v1:ui:alloc_texture`: claim a UI texture id without uploading
    /// bytes; a camera-texture preview instead uses its own handle as the
    /// UI texture id (engine links `preview://<handle>` automatically).
    pub fn ui_alloc_texture(&mut self) -> u32 {
        deerpunk_ui::alloc_texture_id()
    }

    /// Drain the frame's accumulated screen sprites into the renderer
    /// (replaces its list; the sprite pass consumes + clears after drawing).
    /// Runs every render frame — outside the `r_ui_fps` throttle — and again
    /// right after the gamelib UI build so same-frame pushes are drawn.
    pub fn flush_screen_sprites(&mut self) {
        let sprites = std::mem::take(&mut self.ui_screen_sprites);
        self.renderer.set_screen_sprites(sprites);
    }

    /// Pump offscreen surfaces: dirty-only frames from the registry into the
    /// renderer. Every render frame — [`UiRuntime::surface_frame`] has its
    /// own RmlUi update-delay throttle, so idle surfaces cost nothing.
    fn pump_ui_surfaces(&mut self) {
        let Some(ui) = self.ui.as_ref() else {
            return;
        };
        for &id in &self.ui_surfaces {
            if let Some(frame) = ui.surface_frame(id) {
                self.renderer.set_surface_frame(id, Some(frame));
            }
        }
    }

    /// Renderer-side teardown for tracked surfaces (the registry itself is
    /// torn down by `UiRuntime`'s `Drop` → `surface::destroy_all`).
    fn purge_ui_surfaces(&mut self) {
        for id in self.ui_surfaces.drain(..) {
            self.renderer.destroy_surface(id);
        }
        self.ui_screen_sprites.clear();
    }

    pub fn set_ui_fps(&mut self, fps: i32) {
        self.ui_fps = fps;
    }

    fn ui_due(&mut self, dt: f32) -> bool {
        if !self.ui_has_frame || self.ui_fps <= 0 {
            self.ui_accum = 0.0;
            return true;
        }
        self.ui_accum += dt;
        let step = 1.0 / self.ui_fps.max(1) as f32;
        if self.ui_accum >= step {
            self.ui_accum = (self.ui_accum - step).min(step);
            true
        } else {
            false
        }
    }

    fn latch_ui_input(&mut self, wheel: f32) {
        // While the fastpanel is shown, only pointer events inside its rect
        // are swallowed; everything outside flows to RmlUi exactly as with
        // the panel closed. Keyboard stays with the game.
        let (mx, my) = self.input.mouse_position();
        let inside = crate::fastpanel::Fastpanel::swallows_pointer(
            self.fastpanel_open,
            self.fastpanel.last_rect(),
            mx,
            my,
        );
        if self.input.mouse_button_pressed(0) {
            self.fastpanel_owns_press = inside;
            if !inside {
                self.ui_latch.clicks.push(true);
            }
        }
        if self.input.mouse_button_released(0) {
            // A press the panel swallowed must not reach RmlUi later as a
            // lone release (stuck press/hover state).
            if !self.fastpanel_owns_press {
                self.ui_latch.clicks.push(false);
            }
            self.fastpanel_owns_press = false;
        }
        if self.console_open {
            return;
        }
        if !inside {
            self.ui_latch.wheel += wheel;
        }
        if self.fastpanel_open {
            return;
        }
        self.ui_latch.keys.extend(self.input.drain_ui_keys());
        let mut buf = [0u8; 128];
        let n = self.input.take_text(&mut buf);
        if n > 0 {
            if let Ok(s) = std::str::from_utf8(&buf[..n]) {
                self.ui_latch.text.push_str(s);
            }
        }
    }

    /// Framebuffer pixels per window point. RmlUi takes one ratio; use the larger axis.
    fn ui_content_scale(&self) -> f32 {
        let (sx, sy) = self.app.content_scale();
        sx.max(sy).max(1.0)
    }

    /// Keep the HUD context in framebuffer pixels and scale CSS `px` by the window DPI.
    fn apply_ui_viewport(&mut self, w: u32, h: u32) {
        let dp = self.ui_content_scale();
        let size_changed = self.ui_screen != (w, h);
        let dp_changed = self.ui_dp != dp;
        if !size_changed && !dp_changed {
            return;
        }
        self.ui_screen = (w, h);
        self.ui_dp = dp;
        if let Some(ui) = self.ui.as_ref() {
            if size_changed {
                ui.resize(w, h);
            }
            if dp_changed {
                ui.set_dp_ratio(dp);
            }
        }
    }

    fn flush_ui(&mut self, w: u32, h: u32) {
        let latch = std::mem::take(&mut self.ui_latch);
        self.apply_ui_viewport(w, h);
        // `Input` is already framebuffer pixels, the same space as the RmlUi context.
        // `dp` only scales CSS px inside that context; multiplying the cursor by it
        // pushes hits down and to the right of the drawn control.
        let (mx, my) = self.input.mouse_position();
        let mouse = (mx.round() as i32, my.round() as i32);
        let mouse_moved = self.ui_mouse != Some(mouse);
        if mouse_moved {
            self.ui_mouse = Some(mouse);
        }
        let frame = {
            let Some(ui) = self.ui.as_ref() else {
                return;
            };
            if mouse_moved {
                ui.mouse_move(mouse.0, mouse.1);
            }
            for down in latch.clicks {
                ui.mouse_button(0, down);
            }
            if latch.wheel != 0.0 {
                ui.mouse_wheel(latch.wheel);
            }
            if !latch.keys.is_empty() {
                crate::ui_rml_input::feed_rml_keys(ui, latch.keys.into_iter());
            }
            if !latch.text.is_empty() {
                crate::ui_rml_input::feed_rml_text(ui, &latch.text);
            }
            ui.frame()
        };
        if let Some(frame) = frame {
            self.ui_has_frame = true;
            self.renderer.set_ui_frame(Some(frame));
        }
    }

    pub fn tick(
        &mut self,
        scene: Option<&RenderScene>,
        game_frame_fn: Option<extern "C" fn(*mut std::ffi::c_void)>,
        game_frame_ctx: *mut std::ffi::c_void,
        delta_time: f32,
    ) -> bool {
        self.tick_inner(scene, game_frame_fn, game_frame_ctx, delta_time, true)
    }

    /// Render a frame. If `poll` is false, caller must have already called [`Self::poll_events`].
    pub fn tick_inner(
        &mut self,
        scene: Option<&RenderScene>,
        game_frame_fn: Option<extern "C" fn(*mut std::ffi::c_void)>,
        game_frame_ctx: *mut std::ffi::c_void,
        delta_time: f32,
        poll: bool,
    ) -> bool {
        if poll && !self.app.poll_events(&mut self.input) {
            return false;
        }

        if let Some(output) = &mut self.audio_output {
            output.report_faults();
        }
        deerpunk_engine_renderer::gamelib_profile::zone_begin("client.tick.input");
        let wheel = self.input.take_mouse_wheel();
        {
            let (mx, my) = self.input.mouse_position();
            let b = self.input.mouse_buttons();
            // Same decision as the RmlUi latch: the fastpanel consumes the
            // wheel only where its rect is; Nuklear gets it exclusively there.
            let panel_has_pointer = crate::fastpanel::Fastpanel::swallows_pointer(
                self.fastpanel_open,
                self.fastpanel.last_rect(),
                mx,
                my,
            );
            let mut text = String::new();
            let mut keys = Vec::new();
            if self.console_open {
                self.console.capture_keys(&self.input);
                let mut buf = [0u8; 512];
                let n = self.input.take_text(&mut buf);
                if n > 0 {
                    text = String::from_utf8_lossy(&buf[..n]).into_owned();
                }
                let map = [
                    (
                        KEY_RETURN,
                        deerpunk_engine_renderer::host_ui::UiKey::enter(),
                    ),
                    (
                        KEY_BACKSPACE,
                        deerpunk_engine_renderer::host_ui::UiKey::backspace(),
                    ),
                    (KEY_DELETE, deerpunk_engine_renderer::host_ui::UiKey::del()),
                    (KEY_LEFT, deerpunk_engine_renderer::host_ui::UiKey::left()),
                    (KEY_RIGHT, deerpunk_engine_renderer::host_ui::UiKey::right()),
                ];
                for (sc, key) in map {
                    keys.push((key, self.input.is_down(sc)));
                }
                keys.push((
                    deerpunk_engine_renderer::host_ui::UiKey::ctrl(),
                    self.input.is_down(KEY_LCTRL) || self.input.is_down(KEY_RCTRL),
                ));
                keys.push((
                    deerpunk_engine_renderer::host_ui::UiKey::shift(),
                    self.input.is_down(KEY_LSHIFT) || self.input.is_down(KEY_RSHIFT),
                ));
                self.input.clear_keys();
            }
            self.renderer
                .set_host_ui_input(deerpunk_engine_renderer::host_ui::UiFrameInput {
                    mouse: [mx, my],
                    buttons: [b & 1 != 0, b & 2 != 0, b & 4 != 0],
                    wheel: if self.console_open || panel_has_pointer {
                        wheel
                    } else {
                        0.0
                    },
                    text,
                    keys,
                });
        }
        deerpunk_engine_renderer::gamelib_profile::zone_end();

        let prep_start = std::time::Instant::now();
        let (w, h) = self.app.framebuffer_size();
        let ui_start = std::time::Instant::now();
        deerpunk_engine_renderer::gamelib_profile::zone_begin("client.tick.rmlui");
        {
            // RmlUi update/process is CPU UI work; the GPU pass later in this
            // frame stays under the host `Render` scope.
            let _ui =
                deerpunk_engine_common::mem::domain_scope(deerpunk_engine_common::mem::Domain::Ui);
            if !self.draw_ui {
                self.ui_has_frame = false;
                self.renderer.set_ui_frame(None);
            } else if self.ui.is_some() {
                if self.ui_controller.any_visible() {
                    self.latch_ui_input(wheel);
                    if self.ui_due(delta_time) {
                        self.flush_ui(w, h);
                    }
                } else {
                    self.ui_has_frame = false;
                    self.renderer.set_ui_frame(None);
                }
            } else {
                static WARN_NO_UI: std::sync::atomic::AtomicBool =
                    std::sync::atomic::AtomicBool::new(false);
                if !WARN_NO_UI.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    log::warn!("[client] ui runtime is None — init_ui failed?");
                }
            }
            // Offscreen surfaces: dirty-only frames on their own RmlUi cycle —
            // pumped every render frame, independent of the `r_ui_fps` throttle.
            self.pump_ui_surfaces();
            self.input.end_frame_input();
        }
        deerpunk_engine_renderer::gamelib_profile::zone_end();
        let ui_ms = ui_start.elapsed().as_secs_f32() * 1000.0;

        // No cameras (e.g. menu-only) still need a surface pass so the UI overlay runs.
        deerpunk_engine_renderer::gamelib_profile::zone_begin("client.tick.snapshots");
        let snap_start = std::time::Instant::now();
        let aspect = w as f32 / h as f32;
        if let Some(s) = scene.as_ref() {
            s.build_snapshots_into(aspect, &mut self.camera_build_scratch);
        } else {
            self.camera_build_scratch.clear();
        }
        let build_snap_ms = snap_start.elapsed().as_secs_f32() * 1000.0;
        deerpunk_engine_renderer::gamelib_profile::zone_end();

        let mut surface_indices: Vec<usize> = self
            .camera_build_scratch
            .iter()
            .enumerate()
            .filter(|(_, s)| matches!(s.target, RenderTarget::Surface))
            .map(|(i, _)| i)
            .collect();
        surface_indices.sort_by_key(|&i| {
            let s = &self.camera_build_scratch[i];
            (s.order, s.camera_pos[0].to_bits())
        });

        // Offscreen camera→UI targets (e.g. inventory 3D preview): rendered
        // only while a camera entity carries `CameraTextureTarget` ("only
        // when shown" — no entity, no snapshot, no pass). Submitted before the
        // surface frame so the UI pass reads the RT after it is written.
        // Pumped every frame even with no texture cameras: the empty call is
        // the reconcile that unlinks and drops the RT the frame after the
        // camera (or a one-shot capture's subject) despawns.
        {
            self.camera_compose_scratch.clear();
            for cam in self
                .camera_build_scratch
                .iter()
                .filter(|s| matches!(s.target, RenderTarget::Texture { .. }))
            {
                let mut snap = RenderSnapshot::new(cam.color_load);
                pack_surface_camera(cam, &mut snap);
                snap.particles = self.particles.packed_frame();
                self.camera_compose_scratch.push(snap);
            }
            let cameras = std::mem::take(&mut self.camera_compose_scratch);
            self.renderer
                .render_camera_textures(&cameras, &self.shader_registry);
            self.camera_compose_scratch = cameras;
        }

        // Primary surface camera's world view-projection + eye for debug
        // overlays: this is the same camera `pack_surface_camera`/the debug pass
        // use (`surface_indices.first()` = cameras[0]). `projection * view` is
        // identical to the debug shader's `projection * rot * T(-eye)`, so a
        // world-space AABB test matches what the pass draws.
        self.camera_cull = match surface_indices.first() {
            Some(&i) => {
                let s = &self.camera_build_scratch[i];
                crate::lightgrid_show::CameraCull {
                    view_proj: (s.projection * s.view).to_cols_array_2d(),
                    eye: s.camera_pos,
                }
            }
            None => crate::lightgrid_show::CameraCull::default(),
        };

        // Audio: listener from lowest-order surface camera.
        let audio_ms = if self.audio.is_some() {
            deerpunk_engine_renderer::gamelib_profile::zone_begin("client.tick.audio");
            let audio_start = std::time::Instant::now();
            let listener = surface_indices
                .first()
                .map(|&i| listener_from_view(self.camera_build_scratch[i].view))
                .unwrap_or_else(|| {
                    self.camera_build_scratch
                        .first()
                        .map(|s| listener_from_view(s.view))
                        .unwrap_or_default()
                });
            self.audio_tick(listener);
            let audio_ms = audio_start.elapsed().as_secs_f32() * 1000.0;
            deerpunk_engine_renderer::gamelib_profile::zone_end();
            audio_ms
        } else {
            0.0
        };

        self.renderer
            .note_prep_breakdown(ui_ms, build_snap_ms, audio_ms);

        // Screen sprites go out every render frame (fresh position, never
        // throttled by `r_ui_fps`); binds pushed later this frame — during the
        // gamelib UI build — are drained by the host trampoline right after it.
        self.flush_screen_sprites();

        let _ = prep_start;

        deerpunk_engine_renderer::gamelib_profile::zone_begin("client.tick.present");
        let mut rendered_surface = false;
        if !surface_indices.is_empty() {
            self.camera_compose_scratch.clear();
            deerpunk_engine_renderer::gamelib_profile::zone_begin("client.tick.present.gather");
            {
                for (i, &cam_idx) in surface_indices.iter().enumerate() {
                    let cam = &self.camera_build_scratch[cam_idx];
                    let mut snap = RenderSnapshot::new(cam.color_load);
                    pack_surface_camera(cam, &mut snap);
                    // Instanced particles: every surface camera draws the frame
                    // packed at extract time.
                    snap.particles = self.particles.packed_frame();
                    if i == 0 {
                        snap.debug_draw = std::mem::take(&mut self.pending_debug_draw.primitives);
                    }
                    self.camera_compose_scratch.push(snap);
                }
            }
            deerpunk_engine_renderer::gamelib_profile::zone_end();
            // Take the compose scratch (rebuilt from scratch next frame) instead of
            // cloning every snapshot; the post camera is just `cameras[0]`.
            let cameras = std::mem::take(&mut self.camera_compose_scratch);
            self.render_surface_frame(
                &cameras,
                &cameras[0],
                game_frame_fn,
                game_frame_ctx,
                delta_time,
            );
            // Hand the Vec back so next frame reuses its allocation.
            self.camera_compose_scratch = cameras;
            rendered_surface = true;
        }
        if !rendered_surface {
            let snapshot =
                RenderSnapshot::new(deerpunk_engine_common::components::ColorLoad::Clear);
            self.render_surface_frame(
                std::slice::from_ref(&snapshot),
                &snapshot,
                game_frame_fn,
                game_frame_ctx,
                delta_time,
            );
        }
        if self.render_pipeline_mode >= 1 {
            deerpunk_engine_renderer::gamelib_profile::zone_begin("client.tick.present.kick");
            self.pipelined_submit_kick();
            deerpunk_engine_renderer::gamelib_profile::zone_end();
        }
        deerpunk_engine_renderer::gamelib_profile::zone_end();
        true
    }

    pub fn set_render_pipeline(&mut self, mode: usize) {
        let mode = mode.min(1);
        self.render_pipeline_mode = mode;
        self.renderer.set_defer_surface_submit(mode >= 1);
        if mode >= 1 {
            if self.pipelined_submit.is_none() {
                let queue = self.renderer.gpu.queue.clone();
                self.pipelined_submit = Some(PipelinedSubmit::new(queue));
            }
        } else {
            self.shutdown_pipelined_submit();
        }
    }

    pub fn set_pipelined_submit(&mut self, enabled: bool) {
        self.set_render_pipeline(if enabled { 1 } else { 0 });
    }

    /// Window minimized or the last acquire was occluded. Do not call `present` or `get_current_texture`.
    pub fn should_skip_gpu(&self) -> bool {
        self.app.is_hidden() || std::time::Instant::now() < self.surface_retry_at
    }

    /// Complete the previous present before reserving the next swapchain image.
    pub fn prepare_low_latency_frame(&mut self) {
        self.pipelined_submit_wait();
        if let Err(err) = self.renderer.reserve_drawable() {
            self.handle_surface_frame_error(err);
        }
    }

    /// Submit may still be in flight. Drop the drawable instead of presenting it.
    pub fn discard_pending_present(&mut self) {
        self.renderer.discard_early_drawable();
        let Some(ps) = self.pipelined_submit.as_mut() else {
            return;
        };
        ps.discard_and_complete(&mut self.renderer);
    }

    pub fn pipelined_submit_wait(&mut self) {
        let Some(ps) = self.pipelined_submit.as_mut() else {
            return;
        };
        ps.wait_and_complete(&mut self.renderer);
    }

    pub fn pipelined_submit_kick(&mut self) {
        if !self.renderer.defer_surface_submit() {
            return;
        }
        let queue = self.renderer.gpu.queue.clone();
        let ps = self
            .pipelined_submit
            .get_or_insert_with(|| PipelinedSubmit::new(queue));
        ps.kick(&mut self.renderer);
    }

    pub fn shutdown_pipelined_submit(&mut self) {
        self.pipelined_submit_wait();
        if let Some(ps) = self.pipelined_submit.take() {
            ps.shutdown();
        }
        self.renderer.set_defer_surface_submit(false);
    }

    pub fn shutdown_render_pipeline(&mut self) {
        self.shutdown_pipelined_submit();
        self.render_pipeline_mode = 0;
    }

    /// Drawable size in physical pixels (render resolution).
    pub fn window_size(&self) -> (u32, u32) {
        self.app.framebuffer_size()
    }

    pub fn set_text_input_active(&mut self, active: bool) {
        self.app.set_text_input_active(active);
    }

    pub fn renderer(&self) -> &Renderer {
        &self.renderer
    }

    pub fn renderer_mut(&mut self) -> &mut Renderer {
        &mut self.renderer
    }

    pub fn material_handle_for_path(
        &self,
        path: &str,
    ) -> Option<deerpunk_engine_common::material::MaterialHandle> {
        self.material_store.handle_for_path(path)
    }

    /// Load a `.mat` file or URI-backed material into the material store.
    pub fn load_material_resolved(
        &mut self,
        path: &str,
        source: &str,
        resources: &ResourceManager,
    ) -> Result<deerpunk_engine_common::material::MaterialHandle, String> {
        let shader_registry = &mut self.shader_registry;
        let handle = self.material_store.load_with_gpu(
            path,
            source,
            resources,
            &mut self.renderer,
            shader_registry,
        )?;
        Ok(handle)
    }

    /// Create a GPU material built at runtime (no file behind it). Keyed by
    /// content, not by path — see `MaterialStore::create_runtime`.
    pub fn create_runtime_material(
        &mut self,
        asset: &deerpunk_engine_common::material::MaterialAsset,
        resources: &ResourceManager,
    ) -> Result<deerpunk_engine_common::material::MaterialHandle, String> {
        self.material_store.create_runtime_with_gpu(
            asset,
            resources,
            &mut self.renderer,
            &mut self.shader_registry,
        )
    }

    /// `Sprite3D` materialization (client render side): every entity carrying
    /// `Sprite3D` gets `Mesh3D { builtin quad }` + `DrawMaterial` (internal
    /// `sprite3d.wgsl` billboard shader, `_BaseMap` = sprite uri, tint =
    /// `_BaseColor`). Idempotent — an up-to-date pair is left alone; the
    /// material is content-deduped in the store. Entities that lose
    /// `Sprite3D` get the pair stripped. Runs before `extract`, right after
    /// the world-transform sync.
    pub fn sync_sprites(
        &mut self,
        resources: &ResourceManager,
        meshes: &mut deerpunk_engine_common::resource::MeshRegistry,
    ) {
        use deerpunk_engine_common::components::{Mesh3D, Sprite3D, SpriteDepth, SpriteSizeMode};
        use deerpunk_engine_common::material::DrawMaterial;
        let sprite_id = self.world.component_init::<Sprite3D>();
        let mesh3d_id = self.world.component_init::<Mesh3D>();
        let draw_mat_id = self.world.component_init::<DrawMaterial>();
        let q = self.world.query_prepare_ids(&[sprite_id]);
        let mut sprites: Vec<(u64, Sprite3D)> = Vec::new();
        if let Some(mut batches) = self.world.query_batches(q) {
            batches.read_only();
            for batch in batches {
                if batch.count == 0 || batch.columns.is_empty() {
                    continue;
                }
                let ents = unsafe { std::slice::from_raw_parts(batch.entities, batch.count) };
                let comps = unsafe {
                    std::slice::from_raw_parts(batch.columns[0] as *const Sprite3D, batch.count)
                };
                for (e, s) in ents.iter().copied().zip(comps.iter().copied()) {
                    sprites.push((e, s));
                }
            }
        }

        // Strip the materialized pair from entities that lost `Sprite3D`
        // (only entities we materialized ourselves). Their mesh refs are
        // tracked by the lifecycle (adopt_entity), so release them too.
        let alive: std::collections::HashSet<u64> = sprites.iter().map(|(e, _)| *e).collect();
        let stale: Vec<u64> = self
            .sprite_sync_cache
            .keys()
            .copied()
            .filter(|e| !alive.contains(e))
            .collect();
        for e in stale {
            if let Some(st) = self.sprite_sync_cache.remove(&e) {
                self.release_material(st.material);
            }
            // Dead entities were already released by the engine's destroy
            // path; `release_entity` reads their components and would assert
            // in flecs (`ecs_has_id`) — release live entities only.
            if self.world.is_alive(e) {
                self.mesh_release_entity(meshes, e);
                self.world.remove(e, mesh3d_id);
                self.world.remove(e, draw_mat_id);
            }
        }

        for (entity, sprite) in sprites {
            let uri = sprite.uri_str();
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            std::hash::Hash::hash(&uri, &mut hasher);
            let uri_hash = std::hash::Hasher::finish(&hasher);
            let size_screen = sprite.size_mode == SpriteSizeMode::Screen;
            let no_depth = sprite.depth == SpriteDepth::NoDepth;
            let additive = sprite.additive == 1;
            if let Some(st) = self.sprite_sync_cache.get(&entity) {
                if st.uri_hash == uri_hash
                    && st.tint == sprite.tint
                    && st.uv_rect == sprite.uv_rect
                    && st.size_screen == size_screen
                    && st.no_depth == no_depth
                    && st.additive == additive
                {
                    continue;
                }
            }
            // Material: builtin internal billboard shader (a separate
            // `depth=none` variant ignores the depth buffer), texture URI,
            // tint and the screen-size flag as properties.
            // `create_runtime` acquires an owner even if the handle is shared.
            let shader = match (additive, no_depth) {
                (false, false) => "internal://shaders/sprite3d.wgsl",
                (false, true) => "internal://shaders/sprite3d_nodepth.wgsl",
                (true, false) => "internal://shaders/sprite3d_additive.wgsl",
                (true, true) => "internal://shaders/sprite3d_additive_nodepth.wgsl",
            };
            let json = format!(
                r#"{{"shader":"{}","properties":{{"_BaseMap":{},"_BaseColor":[{},{},{},{}],"_SpriteScreen":{}}}}}"#,
                shader,
                serde_json::to_string(uri).unwrap_or_else(|_| "\"".into()),
                sprite.tint[0],
                sprite.tint[1],
                sprite.tint[2],
                sprite.tint[3],
                if size_screen { 1.0 } else { 0.0 },
            );
            let asset = match deerpunk_engine_common::material::MaterialAsset::from_json(&json) {
                Ok(a) => a,
                Err(e) => {
                    log::error!("[sprite3d] material json for '{uri}': {e}");
                    continue;
                }
            };
            let handle = match self.create_runtime_material(&asset, resources) {
                Ok(h) => h,
                Err(e) => {
                    log::error!("[sprite3d] material for '{uri}': {e}");
                    continue;
                }
            };
            // Quad primitive with UVs mapped into the sprite's uv_rect
            // (sprite sheets: the mesh geometry samples the piece), ±0.5 in
            // XY, scaled by the entity transform (the shader billboards it).
            // Frame URI changes only replace the material. The camera mask belongs
            // to the entity, even before its first quad or when the UVs change.
            let previous = self.sprite_sync_cache.remove(&entity);
            if previous
                .as_ref()
                .is_none_or(|s| s.uv_rect != sprite.uv_rect)
            {
                let layer = self
                    .world
                    .get::<Mesh3D>(entity, mesh3d_id)
                    .map(|m| m.layer_mask);
                if previous.is_some() {
                    self.mesh_release_entity(meshes, entity);
                }
                let quad = meshes.insert(deerpunk_engine_common::resource::mesh::Mesh::quad_uv(
                    sprite.uv_rect,
                ));
                let mut mesh = Mesh3D::with_handle(quad).set_local_bounds([-0.5; 3], [0.5; 3]);
                if let Some(layer) = layer {
                    mesh.layer_mask = layer;
                }
                self.world.set(entity, mesh3d_id, mesh);
                self.mesh_adopt_entity(meshes, entity);
            }
            if let Some(previous) = previous {
                self.release_material(previous.material);
            }
            self.world
                .set(entity, draw_mat_id, DrawMaterial::with_handle(handle));
            self.sprite_sync_cache.insert(
                entity,
                SpriteMatState {
                    uri_hash,
                    tint: sprite.tint,
                    uv_rect: sprite.uv_rect,
                    size_screen,
                    no_depth,
                    additive,
                    material: handle,
                },
            );
        }
    }

    /// Rewrite a gamelib-owned texture in place, keyed by its resource URI
    /// (see [`MaterialStore::update_texture_uri`]). A URI this call creates
    /// materializes as sRGB colour; use [`Self::update_texture_uri_fmt`] for
    /// data textures.
    pub fn update_texture_uri(
        &mut self,
        uri: &str,
        width: u32,
        height: u32,
        pixels: &[u8],
    ) -> Result<(), String> {
        self.update_texture_uri_fmt(uri, width, height, pixels, true)
    }

    /// [`Self::update_texture_uri`] with the texture's colour space declared
    /// for the creation case: `srgb` = sRGB colour ([`COLOR_TEX_FORMAT`]),
    /// `!srgb` = linear data ([`DATA_TEX_FORMAT`], e.g. a texture sampled as
    /// `_NormalMap` / `_ORMMap`). A URI already uploaded keeps its format —
    /// the rewrite is in place.
    pub fn update_texture_uri_fmt(
        &mut self,
        uri: &str,
        width: u32,
        height: u32,
        pixels: &[u8],
        srgb: bool,
    ) -> Result<(), String> {
        let format = if srgb {
            COLOR_TEX_FORMAT
        } else {
            DATA_TEX_FORMAT
        };
        self.material_store.update_texture_uri(
            uri,
            width,
            height,
            pixels,
            format,
            &mut self.renderer,
        )
    }

    // ── LDR post-fx compositor (gamelib-registered effects) ─────────────

    /// Register one named vec4 post-fx variable slot (see
    /// [`deerpunk_engine_renderer::postfx::PostFxChain::register_var`]).
    pub fn postfx_register_var(&mut self, name: &str) -> Result<(), String> {
        self.renderer.postfx_register_var(name)
    }

    /// Stage one post-fx variable's vec4 value for the next frame.
    pub fn postfx_set_var(&mut self, name: &str, value: [f32; 4]) -> Result<(), String> {
        self.renderer.postfx_set_var(name, value)
    }

    /// Register a post-fx effect from a WGSL file at `uri` (see
    /// [`load_post_fx_effect`] for the URI rules). `gate` names a registered
    /// variable whose `.x` gates the effect (empty string = no gate).
    pub fn postfx_register_effect(
        &mut self,
        resources: &ResourceManager,
        name: &str,
        uri: &str,
        gate: &str,
    ) -> Result<(), String> {
        let wgsl = load_post_fx_effect(resources, uri)?;
        let gate = if gate.is_empty() { None } else { Some(gate) };
        self.renderer.postfx_register_effect(name, wgsl, gate)
    }

    /// Unregister a post-fx effect by name.
    pub fn postfx_unregister_effect(&mut self, name: &str) -> Result<(), String> {
        self.renderer.postfx_unregister_effect(name)
    }

    /// Enable/disable a registered post-fx effect.
    pub fn postfx_set_effect_enabled(&mut self, name: &str, on: bool) -> Result<(), String> {
        self.renderer.postfx_set_effect_enabled(name, on)
    }

    /// Enable/disable the previous-frame LDR history buffer (`t_history`).
    pub fn postfx_set_history(&mut self, on: bool) {
        self.renderer.postfx_set_history(on);
    }

    /// Fraction of the previous accumulated history kept each frame; `0`
    /// restores the plain previous-frame copy (clamped to `[0, 1]`).
    pub fn postfx_set_history_decay(&mut self, decay: f32) {
        self.renderer.postfx_set_history_decay(decay);
    }

    /// Load the 16³ color-grading LUT for the post-fx compositor: `uri` is a
    /// `.cube` table or a Godot-style PNG strip (`width = size²`), no scheme
    /// resolves against the content root; an empty URI unloads. A file that
    /// fails to parse is an error — never a synthetic stand-in.
    pub fn postfx_set_lut_uri(
        &mut self,
        resources: &ResourceManager,
        uri: &str,
    ) -> Result<(), String> {
        if uri.is_empty() {
            return self.renderer.postfx_set_lut(None);
        }
        // `file://` is the resource scheme's absolute form; a bare path
        // resolves against the content root like other gamelib URIs.
        let path = uri.strip_prefix("file://").unwrap_or(uri);
        let path =
            deerpunk_engine_common::resource::resolve_content_path(&resources.base_dir(), path);
        let data = std::fs::read(&path).map_err(|e| format!("lut '{}': {e}", path.display()))?;
        let lut = crate::lut::parse_lut(&data)?;
        self.renderer.postfx_set_lut(Some(&lut.rgba))
    }

    /// Create a GPU material from a loaded [`MaterialAsset`] that came from
    /// `path` (a resource URI): keyed by that path first.
    pub fn load_material_from_file(
        &mut self,
        path: &str,
        asset: &deerpunk_engine_common::material::MaterialAsset,
        resources: &ResourceManager,
    ) -> Result<deerpunk_engine_common::material::MaterialHandle, String> {
        self.material_store.create_from_file_with_gpu(
            path,
            asset,
            resources,
            &mut self.renderer,
            &mut self.shader_registry,
        )
    }

    /// Re-read WGSL from gamedir: built-in passes (sky, postfx, …) + all [`ShaderRegistry`] variants.
    pub fn reload_shaders(
        &mut self,
        resources: &ResourceManager,
        screen_dither_mode: i32,
    ) -> Result<(), String> {
        let shader_dir = std::env::var("SHADER_DIR").unwrap_or_else(|_| "shaders".to_string());
        let shader_dir = Path::new(&shader_dir);

        for name in [
            "sprite",
            "terrain_splat",
            "sky",
            "cloud",
            "debug",
            "tonemap",
            "luminance",
            "bloom_threshold",
            "bloom_blur",
            "ui",
        ] {
            let path = shader_dir.join(format!("{name}.wgsl"));
            resources.evict(&path_to_file_uri(&path));
        }

        let variants = self.shader_registry.cached_variants();
        let variant_count = variants.len();
        for (path, _) in &variants {
            resources.evict(path);
        }

        let content_root = resources.base_dir();
        for (path, defines_key) in variants {
            let defines: Vec<String> = if defines_key.is_empty() {
                Vec::new()
            } else {
                defines_key.split(',').map(|s| s.to_string()).collect()
            };
            let handle = resources.load::<ShaderSource>(&path);
            let source = handle
                .try_get()
                .ok_or_else(|| format!("reload: failed to load {path}"))?;
            self.shader_registry
                .reload(&path, &defines, &source.wgsl, &content_root)?;
        }

        self.material_store
            .bump_shader_generations(&mut self.renderer.material_allocator);
        let sources = load_shader_sources(resources, screen_dither_mode);
        self.renderer.reload_shader_sources(sources);
        log::info!("[shaders] hot-reload OK ({variant_count} material shader variants)");
        Ok(())
    }
}

/// Listener from a world→view matrix (position = view origin).
fn listener_from_view(view: glam::Mat4) -> AudioListener {
    let inv = view.inverse();
    // Matches `CameraDefinition::view_matrix` (look_to_rh, forward +Y, world Z-up).
    let mut forward = inv.transform_vector3(glam::Vec3::NEG_Z);
    let mut up = inv.transform_vector3(glam::Vec3::Y);
    if up.length_squared() < 1e-8 {
        up = glam::Vec3::Z;
    }
    forward = forward.normalize_or_zero();
    up = up.normalize_or_zero();
    let pos = inv.transform_point3(glam::Vec3::ZERO);
    AudioListener {
        position: pos.to_array(),
        forward: forward.to_array(),
        up: up.to_array(),
    }
}

/// `ClientEngine::audio_assets` — Host-owned [`ResourceManager`], client tick thread only.
fn with_audio_assets<R>(
    ptr: *const ResourceManager,
    f: impl FnOnce(&ResourceManager) -> R,
) -> Option<R> {
    if ptr.is_null() {
        None
    } else {
        Some(f(unsafe { &*ptr }))
    }
}

/// Load the UI shader. The UI shader is engine-owned boilerplate — its bind
/// groups and the per-draw `draw_translation` contract are part of the
/// renderer's UI pass — so the embedded `internal://shaders/ui.wgsl` is the
/// default. A gamedir may still override it with its own `shaders/ui.wgsl`
/// (loaded from disk, includes resolving relative to that directory).
fn load_ui_shader(rm: &ResourceManager, shader_dir: &Path, defines: &[String]) -> String {
    let override_path = shader_dir.join("ui.wgsl");
    if override_path.exists() {
        return load_wgsl_required(rm, shader_dir, "ui", defines);
    }
    let source = deerpunk_engine_common::resource::internal_asset("shaders/ui.wgsl")
        .expect("internal ui shader (shaders/ui.wgsl) missing from the embedded assets");
    match ShaderPreprocessor::process_at(source, defines, None) {
        Ok(processed) => processed.wgsl,
        Err(err) => panic!("Failed to preprocess internal ui shader: {err}"),
    }
}

fn load_wgsl_required(
    rm: &ResourceManager,
    shader_dir: &Path,
    name: &str,
    defines: &[String],
) -> String {
    let path = shader_dir.join(format!("{name}.wgsl"));
    // Includes resolve relative to the including file's directory.
    load_wgsl_with_base(rm, &path, defines, path.parent())
}

/// Like [`load_wgsl_required`], but with an explicit include base — post-fx
/// effect modules use root-relative includes (`inc/vhs_common.wgsl`) even
/// though they live in `post_fx/`, so their base is the shader root.
fn load_wgsl_with_base(
    rm: &ResourceManager,
    path: &Path,
    defines: &[String],
    base: Option<&Path>,
) -> String {
    let uri = path_to_file_uri(path);
    let handle = rm.load::<ShaderSource>(&uri);
    let source = handle
        .try_get()
        .unwrap_or_else(|| {
            panic!(
                "Failed to load shader via ResourceManager: {uri} (asset={:?})",
                handle.id()
            )
        })
        .wgsl;
    // Strip `#@shader` / `#@prop` decorators (and apply `#ifdef` handling) before
    // handing the source to wgpu — wgpu would otherwise choke on the `#@` lines,
    // which are not valid WGSL. Files without decorators pass through unchanged.
    match ShaderPreprocessor::process_at(&source, defines, base) {
        Ok(processed) => processed.wgsl,
        Err(err) => panic!("Failed to preprocess shader {uri}: {err}"),
    }
}

/// Load WGSL sources through [`ResourceManager`] (`file://…/*.wgsl`).
fn load_shader_sources(rm: &ResourceManager, _screen_dither_mode: i32) -> ShaderSources {
    let shader_dir = std::env::var("SHADER_DIR").unwrap_or_else(|_| "shaders".to_string());
    let shader_dir = Path::new(&shader_dir);
    let no_defines: &[String] = &[];

    let ui = load_ui_shader(rm, shader_dir, no_defines);

    ShaderSources {
        sprite: load_wgsl_required(rm, shader_dir, "sprite", no_defines),
        terrain_splat: load_wgsl_required(rm, shader_dir, "terrain_splat", no_defines),
        sky: load_wgsl_required(rm, shader_dir, "sky", no_defines),
        cloud: load_wgsl_required(rm, shader_dir, "cloud", no_defines),
        debug: load_wgsl_required(rm, shader_dir, "debug", no_defines),
        tonemap: load_wgsl_required(rm, shader_dir, "tonemap", no_defines),
        luminance: load_wgsl_required(rm, shader_dir, "luminance", no_defines),
        bloom_threshold: load_wgsl_required(rm, shader_dir, "bloom_threshold", no_defines),
        bloom_blur: load_wgsl_required(rm, shader_dir, "bloom_blur", no_defines),
        ui,
    }
}

/// Load one post-fx effect module by URI. A URI without a scheme is a path
/// relative to the gamedir `SHADER_DIR` (`.wgsl` appended when missing);
/// `#include`s resolve against the shader root, like the old chain steps. A
/// URI with a scheme goes through the [`ResourceManager`] as-is, includes
/// resolving relative to the URI's own directory.
pub(crate) fn load_post_fx_effect(rm: &ResourceManager, uri: &str) -> Result<String, String> {
    let (path, base) = if uri.contains("://") {
        let content_root = rm.base_dir();
        (
            std::path::PathBuf::from(uri),
            ShaderPreprocessor::shader_include_base(&content_root, uri),
        )
    } else {
        let shader_dir = std::env::var("SHADER_DIR").unwrap_or_else(|_| "shaders".to_string());
        let shader_dir = std::path::PathBuf::from(shader_dir);
        let file = if std::path::Path::new(uri)
            .extension()
            .is_some_and(|e| e == "wgsl")
        {
            uri.to_string()
        } else {
            format!("{uri}.wgsl")
        };
        (shader_dir.join(file), Some(shader_dir))
    };
    let uri_key = path_to_file_uri(&path);
    let handle = rm.load::<ShaderSource>(&uri_key);
    let source = handle
        .try_get()
        .ok_or_else(|| {
            format!(
                "postfx: shader '{uri}' not loaded (asset={:?})",
                handle.id()
            )
        })?
        .wgsl;
    match ShaderPreprocessor::process_at(&source, &[], base.as_deref()) {
        Ok(processed) => Ok(processed.wgsl),
        Err(err) => Err(format!("postfx: preprocess '{uri}': {err}")),
    }
}
