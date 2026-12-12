//! `RenderSnapshot` — CPU-сторона rendersnapshot-паттерна.
//!
//! Каждый кадр игра собирает плоский список draw-примитивов
//! ([`Instance`]) в экранных пикселях (верхний левый угол — (0,0), ось Y вниз).
//! Снапшот отдаётся бэкенду (wgpu), который загружает его в GPU и рисует
//! одним инстансированным draw-вызовом.

use std::sync::Arc;

use tiny_skia::Pixmap;

use deerpunk_engine_common::components::render_layer::RENDER_LAYER_WORLD;

pub use deerpunk_engine_common::material::ShaderId;
pub use deerpunk_engine_common::resource::mesh_handle::MeshHandle;
pub use deerpunk_engine_common::MeshTexture;

/// Bone palette of one scene skinned slot: matrices for the palette handle
/// (`handle`), uploaded per frame from the bone buffer pool.
#[derive(Clone)]
pub struct BonePaletteUpload {
    pub handle: u32,
    pub matrices: Vec<[[f32; 4]; 4]>,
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
    /// (gamelib `SkyEnvironment`, e.g. a game's `shared-sky` crate).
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
    /// Camera render-layer mask the mesh pass's GPU cull tests slots against.
    pub layer_mask: u32,
    /// Bone palettes of this frame's skinned scene slots (`fill_bone_palettes`).
    pub bone_palettes: std::sync::Arc<[BonePaletteUpload]>,
    /// Forward point lights (capped by renderer).
    pub point_lights: std::sync::Arc<[PointLightDraw]>,
    /// Forward spot lights (own slot array, capped like the point list).
    pub spot_lights: std::sync::Arc<[SpotLightDraw]>,
    /// Фоновое небо (если задано — рисуется перед 3D-сценой).
    pub sky: Option<SkyDraw>,
    /// Debug-примитивы (линии, сферы, текст) — рисуются поверх 3D-сцены.
    pub debug_draw: Vec<crate::debug_draw::DebugPrimitive>,
    /// Game time in seconds (for animated effects like clouds).
    pub game_time: f32,
    /// [`cam_features`] bitmask copied from the active camera snapshot.
    pub pass_mask: u32,
    /// Depth attachment (target id + load policy) for this camera's passes.
    pub depth: deerpunk_engine_common::components::DepthAttachment,
    /// Map static lights visible this frame (gamelib may set).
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
            layer_mask: RENDER_LAYER_WORLD,
            bone_palettes: Vec::new().into(),
            point_lights: Vec::new().into(),
            spot_lights: Vec::new().into(),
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
    /// Slot [`layer mask`](crate::gpu_scene::SceneMetaGpu) must overlap this mask.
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

/// One forward spot light for the frame. `direction` is the world-space cone
/// axis (entity local +Y through its rotation quaternion); `inner_angle` /
/// `outer_angle` are half-angles in radians; `cookie` is a texture-pool slot
/// (`0` = no cookie, sampled as white).
#[derive(Clone, Copy, Debug)]
pub struct SpotLightDraw {
    pub position: [f32; 3],
    pub direction: [f32; 3],
    pub color: [f32; 3],
    pub intensity: f32,
    pub range: f32,
    pub inner_angle: f32,
    pub outer_angle: f32,
    pub cookie: u32,
}

/// Собранный снапшот одной камеры: матрицы + per-frame shared data.
#[derive(Clone)]
pub struct CameraRenderSnapshot {
    pub view: glam::Mat4,
    pub projection: glam::Mat4,
    pub view_proj: glam::Mat4,
    pub inv_view_proj: glam::Mat4,
    pub inv_view_proj_sky: glam::Mat4,
    /// World eye — same as [`CameraDefinition::position`] from extract (transform hierarchy).
    pub camera_pos: [f32; 3],
    pub bone_palettes: std::sync::Arc<[BonePaletteUpload]>,
    pub point_lights: std::sync::Arc<[PointLightDraw]>,
    pub spot_lights: std::sync::Arc<[SpotLightDraw]>,
    pub sky: Option<SkyDraw>,
    /// Scene-level clear color (driven by sky compositor). Used when
    /// [`color_load`] is [`ColorLoad::Clear`].
    pub clear: [f32; 4],
    pub color_load: deerpunk_engine_common::components::ColorLoad,
    pub game_time: f32,
    pub target: RenderTarget,
    /// Copied from [`CameraDefinition`] for multi-camera compose.
    pub layer_mask: u32,
    pub order: u8,
    pub pass_mask: u32,
    pub depth: deerpunk_engine_common::components::DepthAttachment,
}

pub struct RenderScene {
    pub cameras: Vec<CameraDefinition>,
    /// Bone palettes of this frame's skinned scene slots — per-frame matrices,
    /// filled by the client after the scene sync (`fill_bone_palettes`).
    pub bone_palettes: Vec<BonePaletteUpload>,
    pub sky: Option<SkyDraw>,
    pub point_lights: Vec<PointLightDraw>,
    pub spot_lights: Vec<SpotLightDraw>,
    pub clear: [f32; 4],
    pub game_time: f32,
}

impl RenderScene {
    pub fn new() -> Self {
        Self {
            cameras: Vec::new(),
            bone_palettes: Vec::new(),
            sky: None,
            point_lights: Vec::new(),
            spot_lights: Vec::new(),
            // Void за камерой: чёрный по умолчанию (студийный серо-голубой
            // [0.1, 0.1, 0.15] читался как «серый фон» в играх без скайбокса).
            clear: [0.0, 0.0, 0.0, 1.0],
            game_time: 0.0,
        }
    }

    pub fn push_camera(&mut self, cam: CameraDefinition) {
        self.cameras.push(cam);
    }

    /// Для каждой камеры строит CameraRenderSnapshot (матрицы + shared data).
    pub fn build_snapshots(&self, aspect: f32) -> Vec<CameraRenderSnapshot> {
        let mut out = Vec::new();
        self.build_snapshots_into(aspect, &mut out);
        out
    }

    pub fn build_snapshots_into(&self, aspect: f32, out: &mut Vec<CameraRenderSnapshot>) {
        out.clear();
        out.reserve(self.cameras.len());
        // Shared per frame (refcounted): every camera snapshot points at the same
        // palettes/lights instead of cloning the vectors per camera.
        let bone_palettes: std::sync::Arc<[BonePaletteUpload]> =
            std::sync::Arc::from(self.bone_palettes.as_slice());
        let point_lights: std::sync::Arc<[PointLightDraw]> =
            std::sync::Arc::from(self.point_lights.as_slice());
        let spot_lights: std::sync::Arc<[SpotLightDraw]> =
            std::sync::Arc::from(self.spot_lights.as_slice());
        for cam in &self.cameras {
            let view = cam.view_matrix();
            let projection = cam.projection_matrix(aspect);
            let view_proj_cull = projection * view;
            let view_proj =
                deerpunk_engine_common::coord::view_proj_world_mesh_clip(projection, cam.rotation);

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
                bone_palettes: bone_palettes.clone(),
                point_lights: point_lights.clone(),
                spot_lights: spot_lights.clone(),
                sky: self.sky,
                clear: self.clear,
                color_load: cam.color_load,
                game_time: self.game_time,
                target: cam.target.clone(),
                layer_mask: cam.layer_mask,
                order: cam.order,
                pass_mask: cam.pass_mask,
                depth: cam.depth,
            };
            out.push(snap);
        }
    }
}

impl Default for RenderScene {
    fn default() -> Self {
        Self::new()
    }
}
