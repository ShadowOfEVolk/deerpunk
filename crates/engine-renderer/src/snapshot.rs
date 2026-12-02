//! `RenderSnapshot` — CPU-сторона rendersnapshot-паттерна.
//!
//! Каждый кадр игра собирает плоский список draw-примитивов
//! ([`Instance`]) в экранных пикселях (верхний левый угол — (0,0), ось Y вниз).
//! Снапшот отдаётся бэкенду (wgpu), который загружает его в GPU и рисует
//! одним инстансированным draw-вызовом.

use std::sync::Arc;

use tiny_skia::Pixmap;

use crate::aabb::Aabb;
use crate::cull::{
    cull_mesh_indices, cull_skinned_indices, CullCamera, CullScratch, CullStats, DEFAULT_CELL_SIZE,
};
use crate::gpu_scene::{GpuScene, SCENE_FLAG_HIDDEN};
use deerpunk_engine_common::components::render_layer::render_layer_visible;

pub use deerpunk_engine_common::material::ShaderId;
pub use deerpunk_engine_common::resource::mesh_handle::MeshHandle;
pub use deerpunk_engine_common::MeshTexture;

/// Skinned mesh draw — [`bone_buffer`] indexes [`RenderSnapshot::bone_palettes`].
#[derive(Clone)]
pub struct SkinnedMeshDraw {
    pub mesh: MeshHandle,
    pub model_mat: [[f32; 4]; 4],
    pub layer_mask: u32,
    pub material_id: u32,
    pub shader_id: ShaderId,
    pub bone_buffer: u32,
    pub world_bounds: Aabb,
    pub entity_id: u64,
}

/// Column-major `Mat4` bone palette for one [`SkinnedMeshDraw::bone_buffer`].
#[derive(Clone)]
pub struct BonePaletteUpload {
    pub handle: u32,
    pub matrices: Vec<[[f32; 4]; 4]>,
}

/// Один draw-вызов террейна со сплат-маппингом.
#[derive(Clone)]
pub struct TerrainSplatDraw {
    pub mesh: MeshHandle,
    pub model_mat: [[f32; 4]; 4],
    pub layers: [MeshTexture; 4],
    pub splat_map: MeshTexture,
    pub sun_dir: [f32; 4],
    pub ambient: [f32; 4],
}

/// Текстура-источник для примитива (`Instance.tex`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TexSel {
    /// Битовый шрифт (белые глифы, tint-ится цветом текста).
    Font = 0,
    /// Атлас спрайтов (символы, объекты и пр.).
    Sprite = 1,
    /// Карта мира (зона-бейк).
    Map = 2,
}

/// Форма примитива (`Instance.shape`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    /// Текстурированный квад.
    Texture = 0,
    /// Сплошной квад.
    Solid = 1,
    /// Круг (SDF, AA в шейдере).
    Circle = 2,
}

/// Один draw-примитив кадра в экранных координатах.
#[derive(Clone)]
pub struct Instance {
    /// Центр квада в экранных пикселях.
    pub x: f32,
    pub y: f32,
    /// Поворот вокруг центра (рад).
    pub rot: f32,
    /// Полуэкстенты в пикселях.
    pub hw: f32,
    pub hh: f32,
    /// UV-прямоугольник в текстуре-источнике (u0, v0, u1, v1).
    /// Для круга — локальные 0..1 координаты квада (для SDF).
    pub uv: [f32; 4],
    /// Цвет tint (straight RGBA 0..1; alpha — непрозрачность).
    pub color: [f32; 4],
    pub shape: Shape,
    pub tex: TexSel,
    /// Параметры спрайта для `TexSel::Sprite`.
    pub sprite: Option<Arc<Pixmap>>,
}

impl Instance {
    pub fn sprite(
        x: f32,
        y: f32,
        rot: f32,
        hw: f32,
        hh: f32,
        sprite: Arc<Pixmap>,
        opacity: f32,
    ) -> Self {
        Self {
            x,
            y,
            rot,
            hw,
            hh,
            uv: [0.0, 0.0, 1.0, 1.0],
            color: [1.0, 1.0, 1.0, opacity],
            shape: Shape::Texture,
            tex: TexSel::Sprite,
            sprite: Some(sprite),
        }
    }

    pub fn font(x: f32, y: f32, hw: f32, hh: f32, uv: [f32; 4], color: [f32; 4]) -> Self {
        Self {
            x,
            y,
            rot: 0.0,
            hw,
            hh,
            uv,
            color,
            shape: Shape::Texture,
            tex: TexSel::Font,
            sprite: None,
        }
    }

    pub fn map_quad(x: f32, y: f32, hw: f32, hh: f32, uv: [f32; 4]) -> Self {
        Self {
            x,
            y,
            rot: 0.0,
            hw,
            hh,
            uv,
            color: [1.0, 1.0, 1.0, 1.0],
            shape: Shape::Texture,
            tex: TexSel::Map,
            sprite: None,
        }
    }

    pub fn solid(x: f32, y: f32, hw: f32, hh: f32, color: [f32; 4]) -> Self {
        Self {
            x,
            y,
            rot: 0.0,
            hw,
            hh,
            uv: [0.0, 0.0, 1.0, 1.0],
            color,
            shape: Shape::Solid,
            tex: TexSel::Font,
            sprite: None,
        }
    }

    pub fn circle(x: f32, y: f32, radius: f32, color: [f32; 4]) -> Self {
        Self {
            x,
            y,
            rot: 0.0,
            hw: radius,
            hh: radius,
            uv: [0.0, 0.0, 1.0, 1.0],
            color,
            shape: Shape::Circle,
            tex: TexSel::Font,
            sprite: None,
        }
    }

    pub fn with_rot(mut self, r: f32) -> Self {
        self.rot = r;
        self
    }
}

/// Данные для фонового неба (gamelib Hosek + fullscreen triangle).
#[derive(Clone, Copy, Debug)]
pub struct SkyDraw {
    /// `scene_sun_dir()` at extract — copied verbatim into GPU `SkyUniform.sun_dir`.
    pub scene_sun: [f32; 4],
    /// Направление на солнце (нормализованное) в мировых координатах.
    pub sun_dir: [f32; 3],
    /// Позиция камеры в мире.
    pub camera_pos: [f32; 3],
    /// 27 коэффициентов HW + 3 масштаба радианса + exposure + day_fade
    /// (gamelib `SkyEnvironment`, e.g. ohmyblock `shared-sky`).
    pub params: [f32; 32],
    /// Линейный цвет горизонта (дымка) — для облаков и тумана.
    pub sky_color: [f32; 3],
    /// Линейный зенит (купол), с CPU Hosek.
    pub zenith: [f32; 3],
}

/// Полный снапшот кадра.
#[derive(Clone)]
pub struct RenderSnapshot {
    /// Color attachment load policy (clear vs keep existing). Clear color itself
    /// is [`RenderScene::clear`] (scene-level, sky-driven).
    pub color_load: deerpunk_engine_common::components::ColorLoad,
    /// Scene-level clear color used when [`color_load`] is [`ColorLoad::Clear`].
    pub clear: [f32; 4],
    /// 3D-примитивы в мировых координатах (отрисовываются с view_proj камеры).
    pub instances: Vec<Instance>,
    /// HUD-примитивы в экранных пикселях (отрисовываются с ортографической проекцией).
    pub hud: Vec<Instance>,
    /// Native instanced particles (one instance buffer, static quad, GPU billboards).
    /// Shared per-frame `Arc`: every surface camera clones the pointer, not the data.
    pub particles: std::sync::Arc<deerpunk_engine_common::particle_gpu::ParticleFrame>,
    /// View-projection матрица для3D-примитивов (column-major).
    pub view_proj: [[f32; 4]; 4],
    /// Inverse view-projection (computed from view_proj).
    pub inv_view_proj: [[f32; 4]; 4],
    /// Sky/cloud ray reconstuction: `inv(proj * view_rot)` with view translation stripped.
    pub inv_view_proj_sky: [[f32; 4]; 4],
    /// World-space camera position.
    pub camera_pos: [f32; 3],
    /// Static scene slots this camera draws (filled by `build_snapshots`).
    pub visible_slots: Vec<u32>,
    pub skinned_mesh_draws: Vec<SkinnedMeshDraw>,
    pub skinned_geometry_indices: Vec<u32>,
    pub bone_palettes: std::sync::Arc<[BonePaletteUpload]>,
    /// Террейн со сплат-маппингом.
    pub terrain_splat_draws: Vec<TerrainSplatDraw>,
    /// Forward point lights (capped by renderer).
    pub point_lights: std::sync::Arc<[PointLightDraw]>,
    /// Фоновое небо (если задано — рисуется перед 3D-сценой).
    pub sky: Option<SkyDraw>,
    /// Debug-примитивы (линии, сферы, текст) — рисуются поверх 3D-сцены.
    pub debug_draw: Vec<crate::debug_draw::DebugPrimitive>,
    /// Game time in seconds (for animated effects like clouds).
    pub game_time: f32,
    /// Frustum cull stats for the active camera (when enabled).
    pub cull_stats: CullStats,
    pub frustum_culled: bool,
    /// [`cam_features`] bitmask copied from the active camera snapshot.
    pub pass_mask: u32,
    /// Depth attachment (target id + load policy) for this camera's passes.
    pub depth: deerpunk_engine_common::components::DepthAttachment,
    /// BSP / map static lights visible this frame (gamelib may set).
    pub visible_world_lights: u32,
    /// PVS occluder volumes tested (reserved).
    pub visible_occluders: u32,
}

impl RenderSnapshot {
    pub fn new(color_load: deerpunk_engine_common::components::ColorLoad) -> Self {
        Self {
            color_load,
            clear: [0.0, 0.0, 0.0, 1.0],
            instances: Vec::new(),
            hud: Vec::new(),
            particles: Default::default(),
            visible_slots: Vec::new(),
            skinned_mesh_draws: Vec::new(),
            skinned_geometry_indices: Vec::new(),
            bone_palettes: Vec::new().into(),
            terrain_splat_draws: Vec::new(),
            point_lights: Vec::new().into(),
            sky: None,
            debug_draw: Vec::new(),
            game_time: 0.0,
            view_proj: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            inv_view_proj: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            inv_view_proj_sky: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            camera_pos: [0.0, 0.0, 0.0],
            cull_stats: CullStats::default(),
            frustum_culled: false,
            pass_mask: cam_features::WORLD_DEFAULT,
            depth: deerpunk_engine_common::components::DepthAttachment::owned(
                deerpunk_engine_common::components::DepthTargetId(0),
            ),
            visible_world_lights: 0,
            visible_occluders: 0,
        }
    }

    pub fn push(&mut self, inst: Instance) {
        self.instances.push(inst);
    }

    pub fn push_hud(&mut self, inst: Instance) {
        self.hud.push(inst);
    }
}

/// Хелпер: [u8;3] → [f32;4] RGBA.
pub fn rgba_u8(rgb: [u8; 3], a: u8) -> [f32; 4] {
    [
        rgb[0] as f32 / 255.0,
        rgb[1] as f32 / 255.0,
        rgb[2] as f32 / 255.0,
        a as f32 / 255.0,
    ]
}

/// Хелпер: [u8;4] → [f32;4] RGBA.
pub fn rgba_u8_4(rgba: [u8; 4]) -> [f32; 4] {
    [
        rgba[0] as f32 / 255.0,
        rgba[1] as f32 / 255.0,
        rgba[2] as f32 / 255.0,
        rgba[3] as f32 / 255.0,
    ]
}

// ── Scene building ───────────────────────────────────────────────────

/// Куда камера рендерит (аналог Unity Camera.target).
#[derive(Clone, Debug)]
pub enum RenderTarget {
    Surface,
    Texture {
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
    },
    None,
}

/// Which scene passes a [`CameraDefinition`] runs (see [`deerpunk_engine_common::components::cam_pass`]).
pub mod cam_features {
    pub use deerpunk_engine_common::components::cam_pass::{
        DEBUG, DEFAULT_OVERLAY, DEFAULT_WORLD as WORLD_DEFAULT, MESH, SKY, SPRITES_3D, TERRAIN,
    };
}

/// Определение камеры в сцене.
#[derive(Clone)]
pub struct CameraDefinition {
    pub position: [f32; 3],
    pub rotation: glam::Quat,
    pub fov_y: f32,
    pub near: f32,
    pub far: f32,
    pub target: RenderTarget,
    /// Slot [`layer mask`](crate::gpu_scene::SceneMetaGpu) / skinned layer must overlap this mask.
    pub layer_mask: u32,
    /// Sort key for surface targets (lower first).
    pub order: u8,
    /// [`cam_features`] bitmask — which render passes this camera runs.
    pub pass_mask: u32,
    /// Color attachment load policy for this camera.
    pub color_load: deerpunk_engine_common::components::ColorLoad,
    /// Depth attachment (target id + load policy).
    pub depth: deerpunk_engine_common::components::DepthAttachment,
    pub dirty: bool,
}

impl Default for CameraDefinition {
    fn default() -> Self {
        Self {
            position: [0.0, 0.0, 5.0],
            rotation: glam::Quat::IDENTITY,
            fov_y: 60.0_f32.to_radians(),
            near: 0.1,
            far: 1024.0,
            target: RenderTarget::Surface,
            layer_mask: deerpunk_engine_common::components::render_layer::RENDER_LAYER_WORLD,
            order: 0,
            pass_mask: cam_features::WORLD_DEFAULT,
            color_load: deerpunk_engine_common::components::ColorLoad::Clear,
            depth: deerpunk_engine_common::components::DepthAttachment::owned(
                deerpunk_engine_common::components::DepthTargetId(0),
            ),
            dirty: true,
        }
    }
}

impl CameraDefinition {
    pub fn view_matrix(&self) -> glam::Mat4 {
        deerpunk_engine_common::coord::view_matrix_z_up_rh(
            glam::Vec3::from(self.position),
            self.rotation,
        )
    }

    pub fn projection_matrix(&self, aspect: f32) -> glam::Mat4 {
        deerpunk_engine_common::coord::perspective_rh_wgpu(self.fov_y, aspect, self.near, self.far)
    }
}

/// One forward point light for the frame.
#[derive(Clone, Copy, Debug)]
pub struct PointLightDraw {
    pub position: [f32; 3],
    pub color: [f32; 3],
    pub intensity: f32,
    pub range: f32,
}

/// Геометрия сцены — всё что можно рендерить (shared; each camera culls by layer).
#[derive(Clone, Default)]
pub struct SceneGeometry {
    pub skinned_mesh_draws: Vec<SkinnedMeshDraw>,
    pub bone_palettes: Vec<BonePaletteUpload>,
    pub terrain_splat_draws: Vec<TerrainSplatDraw>,
    pub sky: Option<SkyDraw>,
    pub point_lights: Vec<PointLightDraw>,
    /// Hash of skinned draw keys/bounds; bump via [`Self::refresh_cull_serial`].
    pub cull_serial: u64,
}

impl SceneGeometry {
    /// Recompute [`Self::cull_serial`] once per extract (O(n); cull uses O(1) compare).
    pub fn refresh_cull_serial(&mut self) {
        self.cull_serial = crate::cull::scene_geometry_cull_serial(self);
    }
}

/// Собранный снапшот одной камеры: матрицы + индексы в [`RenderScene::geometry`].
#[derive(Clone)]
pub struct CameraRenderSnapshot {
    pub view: glam::Mat4,
    pub projection: glam::Mat4,
    pub view_proj: glam::Mat4,
    pub inv_view_proj: glam::Mat4,
    pub inv_view_proj_sky: glam::Mat4,
    /// World eye — same as [`CameraDefinition::position`] from extract (transform hierarchy).
    pub camera_pos: [f32; 3],
    /// Scene slots this camera draws (persistent static slots after cull).
    pub visible_slots: Vec<u32>,
    /// Indices into `geometry.skinned_mesh_draws` when [`frustum_culled`] is true.
    pub visible_skinned: Vec<u32>,
    /// If false, use full `geometry.*` draw lists (culling off).
    pub frustum_culled: bool,
    pub bone_palettes: std::sync::Arc<[BonePaletteUpload]>,
    pub point_lights: std::sync::Arc<[PointLightDraw]>,
    pub sky: Option<SkyDraw>,
    /// Scene-level clear color (driven by sky compositor). Used when
    /// [`color_load`] is [`ColorLoad::Clear`].
    pub clear: [f32; 4],
    pub color_load: deerpunk_engine_common::components::ColorLoad,
    pub game_time: f32,
    pub target: RenderTarget,
    pub cull_stats: CullStats,
    /// Copied from [`CameraDefinition`] for multi-camera compose.
    pub layer_mask: u32,
    pub order: u8,
    pub pass_mask: u32,
    pub depth: deerpunk_engine_common::components::DepthAttachment,
}

/// Полная сцена рендеринга — камеры + геометрия.
/// Frustum-culling toggles for [`RenderScene::build_snapshots`].
#[derive(Clone, Copy, Debug)]
pub struct CullOptions {
    pub enabled: bool,
    pub cell_size: f32,
}

impl Default for CullOptions {
    fn default() -> Self {
        Self {
            enabled: true,
            cell_size: DEFAULT_CELL_SIZE,
        }
    }
}

pub struct RenderScene {
    pub cameras: Vec<CameraDefinition>,
    pub geometry: SceneGeometry,
    pub clear: [f32; 4],
    pub game_time: f32,
    pub cull: CullOptions,
}

impl RenderScene {
    pub fn new() -> Self {
        Self {
            cameras: Vec::new(),
            geometry: SceneGeometry::default(),
            clear: [0.1, 0.1, 0.15, 1.0],
            game_time: 0.0,
            cull: CullOptions::default(),
        }
    }

    pub fn push_camera(&mut self, cam: CameraDefinition) {
        self.cameras.push(cam);
    }

    pub fn set_geometry(&mut self, geo: SceneGeometry) {
        self.geometry = geo;
    }

    /// Для каждой камеры строит CameraRenderSnapshot (видимые слоты сцены).
    pub fn build_snapshots(
        &self,
        aspect: f32,
        scratch: &mut CullScratch,
        scene: &GpuScene,
    ) -> Vec<CameraRenderSnapshot> {
        let mut out = Vec::new();
        self.build_snapshots_into(aspect, scratch, &mut out, scene);
        out
    }

    pub fn build_snapshots_into(
        &self,
        aspect: f32,
        scratch: &mut CullScratch,
        out: &mut Vec<CameraRenderSnapshot>,
        scene: &GpuScene,
    ) {
        scratch.reset_build_timing();
        out.clear();
        out.reserve(self.cameras.len());
        // Shared per frame (refcounted): every camera snapshot points at the same
        // palettes/lights instead of cloning the vectors per camera.
        let bone_palettes: std::sync::Arc<[BonePaletteUpload]> =
            std::sync::Arc::from(self.geometry.bone_palettes.as_slice());
        let point_lights: std::sync::Arc<[PointLightDraw]> =
            std::sync::Arc::from(self.geometry.point_lights.as_slice());
        for cam in &self.cameras {
            let view = cam.view_matrix();
            let projection = cam.projection_matrix(aspect);
            let view_proj_cull = projection * view;
            let view_proj =
                deerpunk_engine_common::coord::view_proj_world_mesh_clip(projection, cam.rotation);
            let cull_cam = CullCamera {
                view_proj: view_proj_cull,
                layer_mask: cam.layer_mask,
            };

            let cull_serial = self.geometry.cull_serial;
            let frustum_start = std::time::Instant::now();
            let (frustum_culled, cull_stats, visible_slots, visible_skinned) = if self.cull.enabled
            {
                let (mt, mv) = cull_mesh_indices(scene, &cull_cam, scratch);
                let visible_slots = std::mem::take(&mut scratch.visible_slots);
                let (st, sv) = cull_skinned_indices(
                    &self.geometry.skinned_mesh_draws,
                    &cull_cam,
                    cull_serial,
                    scratch,
                );
                let visible_skinned = std::mem::take(&mut scratch.visible_skinned);
                scratch.last_frustum_ms += frustum_start.elapsed().as_secs_f32() * 1000.0;
                (
                    true,
                    CullStats {
                        mesh_total: mt,
                        mesh_visible: mv,
                        skinned_total: st,
                        skinned_visible: sv,
                    },
                    visible_slots,
                    visible_skinned,
                )
            } else {
                let slots = layer_visible_slots(scene, cam.layer_mask);
                let n = slots.len() as u32;
                let s = self.geometry.skinned_mesh_draws.len() as u32;
                scratch.last_frustum_ms += frustum_start.elapsed().as_secs_f32() * 1000.0;
                (
                    false,
                    CullStats {
                        mesh_total: n,
                        mesh_visible: n,
                        skinned_total: s,
                        skinned_visible: s,
                    },
                    slots,
                    Vec::new(),
                )
            };

            let assemble_start = std::time::Instant::now();
            let inv_view_proj = view_proj_cull.inverse();
            let inv_view_proj_sky =
                deerpunk_engine_common::coord::inv_view_proj_sky_at_origin(view, projection);
            let snap = CameraRenderSnapshot {
                view,
                projection,
                view_proj,
                inv_view_proj,
                inv_view_proj_sky: glam::Mat4::from_cols_array_2d(&inv_view_proj_sky),
                camera_pos: cam.position,
                visible_slots,
                visible_skinned,
                frustum_culled,
                bone_palettes: bone_palettes.clone(),
                point_lights: point_lights.clone(),
                sky: self.geometry.sky,
                clear: self.clear,
                color_load: cam.color_load,
                game_time: self.game_time,
                target: cam.target.clone(),
                cull_stats,
                layer_mask: cam.layer_mask,
                order: cam.order,
                pass_mask: cam.pass_mask,
                depth: cam.depth,
            };
            scratch.last_assemble_ms += assemble_start.elapsed().as_secs_f32() * 1000.0;
            out.push(snap);
        }
    }
}

/// Every live slot the camera layer accepts, without frustum testing
/// (`CullOptions.enabled == false`). Hidden slots stay out. Covers persistent
/// slots and this frame's transient slots (prepare-system submits).
fn layer_visible_slots(scene: &GpuScene, cam_layer: u32) -> Vec<u32> {
    let mut out = Vec::new();
    for slot in scene.live_slots().chain(scene.transient_slots()) {
        let meta = &scene.entry(slot).meta;
        if meta.flags & SCENE_FLAG_HIDDEN != 0 {
            continue;
        }
        if render_layer_visible(meta.layer_mask, cam_layer) {
            out.push(slot);
        }
    }
    out
}

impl Default for RenderScene {
    fn default() -> Self {
        Self::new()
    }
}
