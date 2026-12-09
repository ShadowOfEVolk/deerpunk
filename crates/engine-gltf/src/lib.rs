//! glTF 2.0 scene loading for deerpunk game libraries.
//!
//! Loads `.gltf` (with external `.bin`) and `.glb` files into the client
//! world: one engine mesh per glTF primitive (`MeshApi::create_packed`,
//! 32-byte `legacy_basic` stride: position, normal, uv — or the 64-byte
//! `legacy_skinned` stride with joints/weights for skinned primitives;
//! indices widened to u32), one material per glTF material, one entity per
//! glTF node (extra primitives of a node go onto child entities).
//!
//! # Staged loading
//!
//! [`SceneLoad`] splits a load into stages — read buffers, decode images,
//! pack geometry, create materials, upload meshes, spawn entities — that
//! the caller advances a few milliseconds at a time on the main thread
//! ([`SceneLoad::step`]); [`SceneLoad::progress`] reports per-stage counts
//! and [`LoadProgress::fraction`] a weighted overall estimate. Guarantees
//! match [`load_scene`]: the same error types and messages, and the
//! texture-store hand-off — a `SceneLoad` dropped before it finishes
//! releases the texture entries it published, and [`SceneLoad::abort`]
//! additionally destroys the entities spawned so far. [`load_scene`] is the
//! blocking convenience over the same machinery.
//!
//! # Coordinate systems
//!
//! glTF is Y-up, metres, right-handed. The engine is Z-up (HL style:
//! X = right, Y = forward, Z = up — `crates/engine-common/src/coord.rs`;
//! gravity `(0, 0, −9.81)` in `deerpunk-physics/src/world.rs`). The up-axis
//! fix is one rotation on the scene root entity,
//! [`GltfLoadOptions::default`] = +90° about X (glTF +Y → engine +Z); glTF
//! nodes keep their file-local TRS, so non-conformant files are handled by
//! changing only the root rotation and scale, e.g. an asset authored in
//! centimetres with "up" along −Z in file space:
//!
//! ```
//! use deerpunk_engine_gltf::{GltfLoadOptions};
//! use glam::Quat;
//! let opts = GltfLoadOptions::new()
//!     .with_scale(0.01)
//!     .with_root_rotation(Quat::from_rotation_x(std::f32::consts::PI));
//! ```
//!
//! # Materials
//!
//! - OPAQUE → [`GltfLoadOptions::opaque_shader`] (default
//!   `shaders/mesh.wgsl`); MASK → [`GltfLoadOptions::cutout_shader`]
//!   (default `shaders/gltf_pbr_cutout.wgsl`, `pass=mesh_opaque` with the
//!   alpha test at a fixed 0.5 — other `alphaCutoff` values are logged as
//!   dropped); BLEND → [`GltfLoadOptions::alpha_shader`] (default
//!   `shaders/gltf_pbr_alpha.wgsl`, `pass=mesh_transparent`). Cut-outs are
//!   opaque geometry: they write depth, occlude and are HiZ-occluded like
//!   every opaque draw — only true transparency sorts back-to-front.
//!   Primitives with `JOINTS_0` / `WEIGHTS_0` render through
//!   [`GltfLoadOptions::skinned_shader`] instead (see "Skins"); a glTF
//!   material used by both static and skinned primitives loads both shader
//!   variants.
//! - `pbrMetallicRoughness` (G = roughness, B = metallic) and
//!   `occlusionTexture` (R) compose into one engine ORM image (R = AO,
//!   G = roughness, B = metallic) on the CPU; missing channels fall back to
//!   the factors / constants.
//! - Normal maps: glTF ships OpenGL-style (green channel = image top). The
//!   engine's mesh shaders sample with wgpu's top-left V and negate the
//!   cotangent bitangent, which matches OpenGL-style maps — no flip by
//!   default ([`GltfLoadOptions::flip_normal_green`] for DirectX-style
//!   files).
//! - `doubleSided` materials load the OPAQUE / MASK shaders with the
//!   `DOUBLE_SIDED` define (their `#@shader cull=none` variant), so both
//!   faces render on the opaque pass; BLEND never culls.
//! - Emissive factor (× `KHR_materials_emissive_strength` ×
//!   [`GltfLoadOptions::emissive_scale`]) passes through as the `_Emission`
//!   color on both shaders, and `emissiveTexture` becomes a `_EmissionMap`
//!   texture prop (the shader multiplies the color with the sampled texel);
//!   a material with only the factor keeps the white default texel.
//! - `KHR_materials_transmission` (glass) renders as alpha blend on the
//!   transparent pass, logged per material.
//!
//! # Textures
//!
//! PNG / JPEG, decoded with the `image` pipeline of the `gltf` crate — or,
//! with [`GltfLoadOptions::prefer_ktx2`], GPU block-compressed KTX2
//! siblings: a texture URI ending in `.png` / `.jpg` whose sibling
//! `<stem>.ktx2` exists (ASTC 4×4 / BC7 with a full mip chain, produced by
//! `examples/showcase/prepare_bistro.py`) loads as blocks and skips the CPU
//! decode entirely; the staged `Images` stage totals count only the images
//! still decoded. Images that feed the ORM composer always decode
//! (composition needs pixels); `flip_normal_green` / `max_texture_size`
//! cannot reshape blocks and are warned about when they would have applied.
//! During
//! a load the decoded pixels sit in a short-lived in-memory store served
//! through a `gltf://` resource loader on the host `ResourceManager`;
//! materials reference them by URI — `gltf://<dir/file as given>/<tag>`,
//! stable per scene **file** — and the engine resolves each URI while the
//! material is created, uploads it into the right texture-array role
//! (albedo / normal / ORM / emissive) and caches the pixels per URI, like
//! any `file://` texture. The loader keeps nothing: its store is dropped as
//! soon as the materials exist. Re-loading a scene file therefore re-decodes
//! the glTF but re-uploads nothing while the engine-side caches still hold
//! the textures (the engine dedups GPU uploads by `(role, uri)` and
//! materials by content hash). The scene owns the material handles it
//! created: [`unload_scene`] releases them, and a release by the last owner
//! frees the material, its GPU row and its texture-pool slots for reuse by
//! the next scene. After an engine-side `ResourceManager::evict` of a scene
//! URI the engine cannot resolve that texture until the scene is loaded
//! again. When the occlusion
//! and metallicRoughness textures are the same image and all factors are
//! neutral, the source is referenced directly under the ORM role instead of
//! composing a duplicate. The engine's texture pool holds every texture at
//! its own size (one flat bindless binding array), so no per-scene size
//! budget applies; [`GltfLoadOptions::max_texture_size`] remains available
//! to clamp oversized source images.
//!
//! # Lights
//!
//! `KHR_lights_punctual` point lights map to the engine's `PointLight`
//! component (position from the node transform; intensity scaled from
//! candela by a documented heuristic, `range` scaled by
//! [`GltfLoadOptions::scale`]). Directional and spot lights have no engine
//! component mapping and are reported in the warnings.
//!
//! # Animations
//!
//! With [`GltfLoadOptions::animations_dir`] set to a directory of ozz
//! archives (produced by `examples/showcase/tools/ozz_import.sh`, one
//! `<stem>_skeleton.ozz` and one `<AnimationName>.ozz` per glTF animation),
//! the loader loads a skeleton, the skin's inverse binds and every named
//! clip into the engine's animation pools (`v1:anim` MethodDB binds), and
//! puts a paused [`AnimationPlayer`] on each skinned entity. The engine's
//! client animation system samples players each frame and writes their bone
//! palettes — game libraries drive playback by writing the component (see
//! `docs/guide/world/animation.mdx`). A missing archive fails the load
//! naming the file; paths resolve gamedir-relative through the engine file
//! system. Without the option no player is attached and scenes render the
//! bind pose.
//!
//! # Skins
//!
//! Primitives carrying `JOINTS_0` / `WEIGHTS_0` pack in the 64-byte skinned
//! vertex layout (`VertexLayoutSpec::legacy_skinned`) and route to
//! [`GltfLoadOptions::skinned_shader`]; their node spawns a `SkinnedMesh3D`
//! whose `bone_buffer` handle shares one identity-initialised bone palette
//! per skin (sized to the joint count; the client pool's `alloc` writes
//! identity matrices). The palette matrices
//! are **model-space skinning matrices** (`pose_global × inverse_bind_global`
//! per joint, glTF joint-list order), applied to vertex positions before the
//! node's world transform, column-major — exactly what a game's
//! `palette_from_pose` + `mesh_skinned.wgsl` pipeline expects; the identity
//! palette is therefore the bind pose. With
//! [`GltfLoadOptions::animations_dir`] set (see "Animations"), a paused
//! [`AnimationPlayer`] rides the skinned entity and the engine's animation
//! system writes the palettes per frame; without it the palettes start at
//! identity and stay there.

mod error;
mod ktx2;
mod material;
mod options;
mod scene;
mod textures;
mod vertex;

pub use error::GltfError;
pub use options::{default_root_rotation, GltfLoadOptions};

use deerpunk_engine_api::{ComponentId, EngineApi, EntityId};
use deerpunk_engine_common::components::{
    AnimationPlayer, Mesh3D, PointLight, SkinnedMesh3D, TransformComponent,
};
use deerpunk_engine_common::material::{DrawMaterial, MaterialHandle};
use deerpunk_engine_common::resource::mesh::Mesh;
use deerpunk_engine_common::resource::mesh_handle::MeshHandle;
use glam::{Quat, Vec3};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use textures::ImageSource;

/// Extensions the loader accepts in `extensionsRequired` (it may approximate
/// some — that is logged). Anything else required fails with
/// [`GltfError::Unsupported`]; the same list in `extensionsUsed` (optional)
/// is only warned about.
const SUPPORTED_REQUIRED: &[&str] = &[
    "KHR_lights_punctual",
    "KHR_materials_emissive_strength",
    "KHR_materials_transmission",
    "KHR_materials_unlit",
    "KHR_materials_specular",
    "KHR_materials_ior",
    "KHR_materials_volume",
];

/// One loaded glTF scene: the root entity plus every entity the loader
/// spawned (nodes, per-primitive children). `unload_scene` destroys the
/// whole subtree, frees the scene's bone palettes and animation resources
/// and releases the scene's engine materials (the last owner frees the
/// material, its GPU row and its texture slots).
#[derive(Clone)]
pub struct GltfScene {
    pub root: EntityId,
    pub entities: Vec<EntityId>,
    /// Engine material handles the scene created (static and skinned
    /// variants, deduplicated). Released with the scene.
    pub materials: Vec<MaterialHandle>,
    /// Host bone-buffer handles, one per parsed skin that a skinned node
    /// uses (`0` = the skin has no skinned entity). Identity palettes: the
    /// scene renders its bind pose until an animation runtime writes poses.
    pub bone_buffers: Vec<u32>,
    /// Animation resources per skin that loaded one
    /// ([`GltfLoadOptions::animations_dir`]); freed with the scene.
    pub animations: Vec<SkinAnimations>,
}

/// Engine-side animation resources of one skin: the skeleton, its inverse
/// bind palette and the loaded clips (glTF animation order). Handles free
/// per kind on scene unload.
#[derive(Clone, Debug, Default)]
pub struct SkinAnimations {
    pub skeleton: u32,
    pub bind_pose: u32,
    pub clips: Vec<u32>,
}

impl SkinAnimations {
    /// Whether this skin loaded a skeleton (and can carry a player).
    pub fn is_empty(&self) -> bool {
        self.skeleton == 0
    }
}

/// Clones keep the variant and message; an `Io` clone keeps the error kind
/// and text but loses the inner source chain (`std::io::Error` is not
/// `Clone`). Used to re-return a stored load failure from later
/// [`SceneLoad::step`] calls.
impl Clone for GltfError {
    fn clone(&self) -> Self {
        match self {
            Self::Io { path, source } => Self::Io {
                path: path.clone(),
                source: std::io::Error::new(source.kind(), source.to_string()),
            },
            Self::Decode(msg) => Self::Decode(msg.clone()),
            Self::Unsupported { extensions } => Self::Unsupported {
                extensions: extensions.clone(),
            },
            Self::EngineLimit(msg) => Self::EngineLimit(msg.clone()),
            Self::EngineRefused(msg) => Self::EngineRefused(msg.clone()),
        }
    }
}

/// Stages of a staged scene load, in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadStage {
    /// Read the external `.bin` buffers (or take the GLB blob).
    Buffers,
    /// Decode every image (PNG / JPEG — the bulk of a load's wall time).
    Images,
    /// Parse materials and pack primitive geometry, then walk the nodes.
    Geometry,
    /// Create engine materials (resolves the `gltf://` textures).
    Materials,
    /// Upload one packed mesh per primitive.
    Meshes,
    /// Spawn one entity per node (extra primitives become children).
    Entities,
}

/// Work-item counts of one stage. Totals are known from the document at
/// [`SceneLoad::open`] time, except `Entities`: its total is the parsed
/// node count, final once the CPU stages are done.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoadProgress {
    pub stage: LoadStage,
    pub done: u32,
    pub total: u32,
}

impl LoadProgress {
    /// Overall load fraction in `0..=1`: the stage's `done / total` weighted
    /// by the stage's typical share of load time. The weights are estimates
    /// measured on large real scenes (Bistro): image decoding dominates,
    /// vertex packing is second, engine uploads trail; `Buffers` is one
    /// quick step and carries no weight. Monotonic over a load, exactly 0
    /// at the start and 1 when the last stage completes.
    pub fn fraction(&self) -> f32 {
        // Stage weights in percent of the whole load (sum = 100).
        const IMAGES: f32 = 55.0;
        const GEOMETRY: f32 = 20.0;
        const MATERIALS: f32 = 15.0;
        const MESHES: f32 = 8.0;
        const ENTITIES: f32 = 2.0;
        let (base, weight) = match self.stage {
            LoadStage::Buffers => (0.0, 0.0),
            LoadStage::Images => (0.0, IMAGES),
            LoadStage::Geometry => (IMAGES, GEOMETRY),
            LoadStage::Materials => (IMAGES + GEOMETRY, MATERIALS),
            LoadStage::Meshes => (IMAGES + GEOMETRY + MATERIALS, MESHES),
            LoadStage::Entities => (IMAGES + GEOMETRY + MATERIALS + MESHES, ENTITIES),
        };
        // An empty stage contributes fully; clamp a `done > total` input (the
        // fields are public) so the documented 0..=1 range holds for any
        // `LoadProgress`. Percent integers keep the endpoints exact.
        let unit = if self.total == 0 {
            1.0
        } else {
            self.done.min(self.total) as f32 / self.total as f32
        };
        (base + weight * unit) / 100.0
    }
}

/// Load a `.gltf` / `.glb` scene into the client world.
///
/// Blocking convenience over [`SceneLoad`]: opens the scene and runs steps
/// without a budget (the previous behaviour of this function). See
/// [`SceneLoad::open`] for the path rules and error behaviour.
pub fn load_scene(
    api: &EngineApi,
    dir: &Path,
    file: &str,
    opts: &GltfLoadOptions,
) -> Result<GltfScene, GltfError> {
    let mut load = SceneLoad::open(dir, file, opts)?;
    loop {
        match load.step(api, Duration::MAX) {
            Some(result) => return result,
            // Unreachable with an unbounded budget: `step` only returns
            // `None` while the budget holds work back.
            None => continue,
        }
    }
}

/// Per-stage work-item counts; `entities` is filled in once the CPU stages
/// are done (the parsed node count).
#[derive(Clone, Copy)]
struct Totals {
    images: usize,
    materials: usize,
    primitives: usize,
    entities: usize,
}

/// What a finished or aborted [`SceneLoad`] returns from `step` forever.
enum Outcome {
    Pending,
    Scene(GltfScene),
    Failed(GltfError),
    Aborted,
}

/// Load phase. Set together with [`Outcome`], so a `Pending` outcome
/// guarantees a work phase.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Buffers,
    Images { next: usize },
    Geometry { next: usize },
    Materials { setup_done: bool, next: usize },
    Meshes { next: usize },
    Entities { next: usize },
    Finished,
}

/// Images one work item of the `Images` stage decodes: one per available
/// core. Decoding is pure CPU work on independent images, so the stage keeps
/// the main thread's per-item latency near one image while loading this many
/// images per item.
fn decode_threads() -> usize {
    std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get)
}

/// Decode images `indices` in parallel (one thread per image), in file
/// order. The failure of the lowest image index is the error, as a
/// sequential decode would report it. Returns one entry per index, aligned
/// with the input.
fn decode_images(
    document: &gltf::Document,
    base: &Path,
    buffers: &[gltf::buffer::Data],
    indices: &[usize],
) -> Result<Vec<gltf::image::Data>, gltf::Error> {
    std::thread::scope(|scope| {
        let decoders: Vec<_> = indices
            .iter()
            .map(|&index| {
                scope.spawn(move || {
                    let image = document
                        .images()
                        .nth(index)
                        .expect("image index below the counted total");
                    gltf::image::Data::from_source(image.source(), Some(base), buffers)
                })
            })
            .collect();
        decoders
            .into_iter()
            .map(|decoder| decoder.join().expect("image decoder panicked"))
            .collect()
    })
}

/// Engine-side state built while the engine stages run.
struct EnginePhase {
    ids: ComponentIds,
    root: EntityId,
    material_handles: Vec<MaterialHandle>,
    /// Parallel to the parsed materials: the skinned-shader variant of each
    /// material some skinned primitive uses (`NONE` elsewhere). One glTF
    /// material can serve both static and skinned primitives, which need
    /// different shaders — hence two engine materials for the mixed case.
    skinned_material_handles: Vec<MaterialHandle>,
    meshes: Vec<UploadedMesh>,
    /// Host bone-buffer handle per parsed skin index (`0` = no skinned
    /// entity uses it); identity palettes (bind pose).
    skin_bone_buffers: Vec<u32>,
    /// Animation resources per parsed skin (empty entries when
    /// `animations_dir` is unset or the skin has no skinned drawable).
    skin_animations: Vec<SkinAnimations>,
    /// Entities spawned so far (nodes + per-primitive children), for
    /// rollback on failure / abort.
    spawned: Vec<EntityId>,
    /// Parsed node index → entity (parents predate children).
    node_entities: Vec<EntityId>,
}

impl EnginePhase {
    /// Every material handle the load created (static + skinned variants),
    /// deduplicated — the scene releases them on unload / rollback. Several
    /// glTF materials can content-dedup onto one handle; each is released
    /// once.
    fn scene_materials(&self) -> Vec<MaterialHandle> {
        let mut out = Vec::new();
        for handle in self
            .material_handles
            .iter()
            .chain(self.skinned_material_handles.iter())
        {
            if !handle.is_none() && !out.contains(handle) {
                out.push(*handle);
            }
        }
        out
    }
}

/// Engine stages only run after the CPU half finished and materials setup
/// spawned the root; those steps establish these invariants.
const ENGINE_STAGE_PANIC: &str = "engine load stage before its setup ran";

/// A glTF scene load split into stages the caller advances a few
/// milliseconds at a time, so the main thread stays responsive during
/// multi-second loads. See the crate docs and [`Self::step`].
pub struct SceneLoad {
    /// File name as given — prefix of the glTF-crate error messages.
    file: String,
    /// `gltf://` prefix of the scene's texture-store keys.
    prefix: String,
    opts: GltfLoadOptions,
    /// Parent directory of the scene file (external references resolve
    /// against it).
    base: PathBuf,
    gltf: gltf::Gltf,
    totals: Totals,
    /// Buffers of the scene, filled by the `Buffers` stage; primitives read
    /// from them during the parse.
    buffers: Vec<gltf::buffer::Data>,
    /// One slot per glTF image index: KTX2-preloaded at open, or filled by
    /// the staged `Images` decode.
    sources: Vec<Option<ImageSource>>,
    /// Image indices the `Images` stage still decodes (all others arrived as
    /// KTX2). Progress totals count these only.
    decode_indices: Vec<usize>,
    /// Images one `Images` work item decodes in parallel ([`decode_threads`]).
    decode_batch: usize,
    parse: scene::ParseState,
    /// The finished CPU half, consumed by the engine stages.
    parsed: Option<scene::ParsedScene>,
    engine: Option<EnginePhase>,
    phase: Phase,
    outcome: Outcome,
}

impl SceneLoad {
    /// Validate and open the scene file (cheap: JSON parse and validation;
    /// no buffer reads, no image decodes). Same path rules and error
    /// behaviour as [`load_scene`].
    pub fn open(dir: &Path, file: &str, opts: &GltfLoadOptions) -> Result<Self, GltfError> {
        let path = dir.join(file);
        let scene_path = path.display().to_string();
        if scene_path.contains('#') || scene_path.contains('?') {
            return Err(GltfError::Decode(format!(
                "scene path '{scene_path}' contains '#' or '?'; the engine URI parser would \
                 truncate it"
            )));
        }
        let raw = std::fs::read(&path).map_err(|source| GltfError::Io {
            path: scene_path.clone(),
            source,
        })?;
        check_required_extensions(&raw)?;
        log_used_extensions(&raw, file);
        let gltf =
            gltf::Gltf::open(&path).map_err(|e| GltfError::Decode(format!("{file}: {e}")))?;
        let document = &gltf.document;
        let base = path.parent().unwrap_or_else(|| Path::new("./"));
        // With prefer_ktx2, every texture with a usable KTX2 sibling loads
        // its blocks now and skips the staged decode entirely — except the
        // images the ORM composer needs as pixels.
        let composer_inputs = if opts.prefer_ktx2 {
            scene::composer_image_indices(document)
        } else {
            Default::default()
        };
        let mut sources = Vec::new();
        let mut decode_indices = Vec::new();
        let mut ktx2_count = 0usize;
        for (index, image) in document.images().enumerate() {
            let preloaded = if opts.prefer_ktx2 && !composer_inputs.contains(&index) {
                ktx2::load_sibling(&base, image.source())
                    .map_err(|e| GltfError::Decode(format!("{file}: {e}")))?
            } else {
                None
            };
            match preloaded {
                Some(compressed) => {
                    ktx2_count += 1;
                    sources.push(Some(ImageSource::Ktx2(compressed)));
                }
                None => {
                    decode_indices.push(index);
                    sources.push(Some(ImageSource::Decode(textures::empty_image_data())));
                }
            }
        }
        if ktx2_count > 0 {
            log::info!(
                "[gltf] {file}: {ktx2_count} KTX2 textures preloaded ({} images to decode)",
                decode_indices.len()
            );
        }
        let totals = Totals {
            images: decode_indices.len(),
            materials: scene::material_count(document),
            primitives: scene::primitive_count(document),
            entities: 0,
        };
        Ok(Self {
            file: file.to_owned(),
            prefix: textures::scene_prefix(&scene_path),
            opts: opts.clone(),
            base: base.to_path_buf(),
            gltf,
            totals,
            buffers: Vec::new(),
            sources,
            decode_indices,
            decode_batch: decode_threads(),
            parse: scene::ParseState::default(),
            parsed: None,
            engine: None,
            phase: Phase::Buffers,
            outcome: Outcome::Pending,
        })
    }

    /// Per-stage work-item counts; [`LoadProgress::fraction`] turns them
    /// into the overall 0..1 estimate.
    pub fn progress(&self) -> LoadProgress {
        let (stage, done, total) = match self.phase {
            Phase::Buffers => (LoadStage::Buffers, 0, 1),
            Phase::Images { next } => (LoadStage::Images, next as u32, self.totals.images as u32),
            Phase::Geometry { next } => (
                LoadStage::Geometry,
                next as u32,
                (self.totals.materials + self.totals.primitives) as u32,
            ),
            Phase::Materials { next, .. } => (
                LoadStage::Materials,
                next as u32,
                self.totals.materials as u32,
            ),
            Phase::Meshes { next } => (
                LoadStage::Meshes,
                next as u32,
                self.totals.primitives as u32,
            ),
            Phase::Entities { next } => (
                LoadStage::Entities,
                next as u32,
                self.totals.entities as u32,
            ),
            Phase::Finished => (
                LoadStage::Entities,
                self.totals.entities as u32,
                self.totals.entities as u32,
            ),
        };
        LoadProgress { stage, done, total }
    }

    /// Do work until `budget` is used up or the load ends; `Some(result)`
    /// once finished (later calls keep returning it). Always finishes the
    /// work item it starts, whatever its cost — so even a spent budget
    /// makes progress instead of spinning. `Duration::ZERO` runs exactly
    /// one work item; `Duration::MAX` runs the load to completion.
    pub fn step(
        &mut self,
        api: &EngineApi,
        budget: Duration,
    ) -> Option<Result<GltfScene, GltfError>> {
        let start = Instant::now();
        loop {
            match &self.outcome {
                Outcome::Pending => {}
                Outcome::Scene(scene) => return Some(Ok(scene.clone())),
                Outcome::Failed(error) => return Some(Err(error.clone())),
                // An aborted load is dead; `step` returns `None` forever.
                Outcome::Aborted => return None,
            }
            if self.cpu_half_done() {
                if let Err(error) = self.step_engine_item(api) {
                    self.fail(error);
                    return self.peek_result();
                }
            } else {
                match self.step_cpu(budget.saturating_sub(start.elapsed())) {
                    Some(Ok(())) => {}
                    // `step_cpu` already recorded the failure.
                    Some(Err(error)) => return Some(Err(error)),
                    None => return None, // budget spent inside the CPU half
                }
            }
            if start.elapsed() >= budget {
                return None;
            }
        }
    }

    /// Stop the load: destroy the entities spawned so far (the root and any
    /// node children), release the published texture entries, and make
    /// [`Self::step`] return `None` forever. Plain [`Drop`] releases the
    /// texture entries too but cannot destroy entities — call this when
    /// dropping a load whose engine stages may have started. No-op once the
    /// load finished.
    pub fn abort(&mut self, api: &EngineApi) {
        if self.phase == Phase::Finished {
            return;
        }
        self.destroy_partial(api);
        textures::release_scene(&self.prefix);
        self.phase = Phase::Finished;
        self.outcome = Outcome::Aborted;
    }

    fn peek_result(&self) -> Option<Result<GltfScene, GltfError>> {
        match &self.outcome {
            Outcome::Pending | Outcome::Aborted => None,
            Outcome::Scene(scene) => Some(Ok(scene.clone())),
            Outcome::Failed(error) => Some(Err(error.clone())),
        }
    }

    fn fail(&mut self, error: GltfError) {
        self.phase = Phase::Finished;
        self.outcome = Outcome::Failed(error);
    }

    /// Advance the CPU-only stages (buffers, images, geometry) within
    /// `budget`, one finished work item at a time; `Some(Ok(()))` once the
    /// CPU half is done, `Some(Err)` on failure (recorded), `None` while
    /// the budget ran out with work left. Split from [`Self::step`] so
    /// parsing is testable without an engine.
    fn step_cpu(&mut self, budget: Duration) -> Option<Result<(), GltfError>> {
        let start = Instant::now();
        loop {
            if self.cpu_half_done() {
                return Some(Ok(()));
            }
            if let Err(error) = self.step_cpu_item() {
                self.fail(error.clone());
                return Some(Err(error));
            }
            if start.elapsed() >= budget {
                return None;
            }
        }
    }

    fn cpu_half_done(&self) -> bool {
        matches!(
            self.phase,
            Phase::Materials { .. }
                | Phase::Meshes { .. }
                | Phase::Entities { .. }
                | Phase::Finished
        )
    }

    /// Log the parsed-scene summary and per-material notes (what the
    /// blocking loader logged right after parsing).
    fn log_parse_summary(&self, parsed: &scene::ParsedScene) {
        for warning in &parsed.warnings {
            log::warn!("[gltf] {}: {warning}", self.file);
        }
        let count_of =
            |kind: material::ShaderKind| parsed.materials.iter().filter(|m| m.kind == kind).count();
        let emissive = parsed
            .materials
            .iter()
            .filter(|m| m.emissive_key.is_some())
            .count();
        log::info!(
            "[gltf] {}: {} nodes, {} primitives, {} materials ({} opaque, {} mask, {} blend), {} emissive textures",
            self.file,
            parsed.nodes.len(),
            parsed.primitives.len(),
            parsed.materials.len(),
            count_of(material::ShaderKind::Opaque),
            count_of(material::ShaderKind::Mask),
            count_of(material::ShaderKind::Blend),
            emissive
        );
        if !parsed.skins.is_empty() {
            let joints: Vec<String> = parsed
                .skins
                .iter()
                .map(|s| {
                    format!(
                        "{} joints, skeleton node {}, {} inverse binds",
                        s.joints.len(),
                        s.skeleton
                            .map(|n| n.to_string())
                            .unwrap_or_else(|| "implicit".to_owned()),
                        s.inverse_binds.len()
                    )
                })
                .collect();
            let skinned = parsed.primitives.iter().filter(|p| p.skinned).count();
            let shader_file = self.opts.skinned_shader.rsplit('/').next().unwrap_or("?");
            log::info!(
                "[gltf] {}: {} skins ({}), {skinned} skinned primitives on the {} layout",
                self.file,
                parsed.skins.len(),
                joints.join("; "),
                shader_file
            );
        }
        if parsed.animations > 0 {
            log::info!(
                "[gltf] {}: {} animations (not loaded)",
                self.file,
                parsed.animations
            );
        }
        let lights = parsed.nodes.iter().filter(|n| n.light.is_some()).count();
        if lights > 0 {
            log::info!(
                "[gltf] {}: {lights} KHR_lights_punctual point lights",
                self.file
            );
        }
        for m in parsed.materials.iter().filter(|m| !m.notes.is_empty()) {
            log::warn!(
                "[gltf] {}: material '{}': {}",
                self.file,
                m.name,
                m.notes.join("; ")
            );
        }
    }

    fn cpu_parser(&mut self) -> scene::SceneParser<'_> {
        scene::SceneParser::new(
            &self.gltf.document,
            &self.buffers,
            &mut self.sources,
            &self.opts,
            &mut self.parse,
        )
    }

    /// Run one CPU work item (buffers / images / geometry).
    fn step_cpu_item(&mut self) -> Result<(), GltfError> {
        match self.phase {
            Phase::Buffers => {
                let blob = self.gltf.blob.take();
                let buffers = gltf::import_buffers(&self.gltf.document, Some(&self.base), blob)
                    .map_err(|e| GltfError::Decode(format!("{}: {e}", self.file)))?;
                self.buffers = buffers;
                self.phase = Phase::Images { next: 0 };
                Ok(())
            }
            Phase::Images { next } => {
                if next >= self.totals.images {
                    self.phase = Phase::Geometry { next: 0 };
                    return Ok(());
                }
                let end = next
                    .saturating_add(self.decode_batch)
                    .min(self.totals.images);
                let indices = &self.decode_indices[next..end];
                let decoded =
                    decode_images(&self.gltf.document, &self.base, &self.buffers, indices)
                        .map_err(|e| GltfError::Decode(format!("{}: {e}", self.file)))?;
                for (index, data) in indices.iter().zip(decoded) {
                    self.sources[*index] = Some(ImageSource::Decode(data));
                }
                self.phase = Phase::Images { next: end };
                Ok(())
            }
            Phase::Geometry { next } => {
                if next < self.totals.materials {
                    self.cpu_parser().parse_material(next)?;
                } else {
                    let prim_index = next - self.totals.materials;
                    if prim_index < self.totals.primitives {
                        self.cpu_parser().parse_primitive(prim_index)?;
                    } else {
                        // Last item of the stage: the node walk completes the
                        // CPU half. Log the same summary the blocking loader
                        // logged right after parsing.
                        let mut parser = self.cpu_parser();
                        parser.parse_nodes()?;
                        let parsed = parser.finish();
                        self.log_parse_summary(&parsed);
                        self.totals.entities = parsed.nodes.len();
                        self.parsed = Some(parsed);
                        self.phase = Phase::Materials {
                            setup_done: false,
                            next: 0,
                        };
                        return Ok(());
                    }
                }
                self.phase = Phase::Geometry { next: next + 1 };
                Ok(())
            }
            // The callers route engine phases to `step_engine_item`; this
            // arm only satisfies exhaustiveness.
            Phase::Materials { .. }
            | Phase::Meshes { .. }
            | Phase::Entities { .. }
            | Phase::Finished => Ok(()),
        }
    }

    /// Run one engine work item (materials setup / materials / meshes /
    /// entities), rolling the partial scene back on failure. Order matches
    /// the blocking loader: materials, meshes, then entities — every
    /// failure happens before any entity is spawned.
    fn step_engine_item(&mut self, api: &EngineApi) -> Result<(), GltfError> {
        match self.phase {
            Phase::Materials { setup_done, next } => {
                if !setup_done {
                    return self.materials_setup(api);
                }
                let materials_len = self
                    .parsed
                    .as_ref()
                    .expect(ENGINE_STAGE_PANIC)
                    .materials
                    .len();
                if next >= materials_len {
                    self.phase = Phase::Meshes { next: 0 };
                    return Ok(());
                }
                let created = {
                    let parsed = self.parsed.as_mut().expect(ENGINE_STAGE_PANIC);
                    let build = &parsed.materials[next];
                    let handle =
                        material::create_material(api, build, &self.opts, &self.prefix, false);
                    if handle == 0 {
                        let shader = match build.kind {
                            material::ShaderKind::Opaque => &self.opts.opaque_shader,
                            material::ShaderKind::Mask => &self.opts.cutout_shader,
                            material::ShaderKind::Blend => &self.opts.alpha_shader,
                        };
                        Err(GltfError::EngineRefused(format!(
                            "material {next} '{}' (engine log has the cause; is `{shader}` \
                             loadable from the gamedir?)",
                            build.name
                        )))
                    } else if parsed.material_skinned[next] {
                        // The same glTF material also serves skinned
                        // primitives: build the skinned-shader variant (the
                        // static one above serves the static primitives).
                        if build.kind == material::ShaderKind::Blend {
                            log::warn!(
                                "[gltf] {}: material '{}': skinned BLEND renders on the \
                                 opaque pass (no skinned transparent variant)",
                                self.file,
                                build.name
                            );
                        }
                        let skinned =
                            material::create_material(api, build, &self.opts, &self.prefix, true);
                        if skinned == 0 {
                            Err(GltfError::EngineRefused(format!(
                                "skinned material {next} '{}' (engine log has the cause; \
                                 is `{}` loadable from the gamedir?)",
                                build.name, self.opts.skinned_shader
                            )))
                        } else {
                            Ok((handle, skinned))
                        }
                    } else {
                        Ok((handle, 0))
                    }
                };
                match created {
                    Ok((handle, skinned)) => {
                        let engine = self.engine.as_mut().expect(ENGINE_STAGE_PANIC);
                        engine.material_handles.push(MaterialHandle(handle));
                        if skinned != 0 {
                            engine.skinned_material_handles[next] = MaterialHandle(skinned);
                        }
                        self.phase = Phase::Materials {
                            setup_done: true,
                            next: next + 1,
                        };
                        Ok(())
                    }
                    Err(error) => {
                        self.destroy_partial(api);
                        Err(error)
                    }
                }
            }
            Phase::Meshes { next } => {
                let primitives_len = self
                    .parsed
                    .as_ref()
                    .expect(ENGINE_STAGE_PANIC)
                    .primitives
                    .len();
                if next >= primitives_len {
                    self.phase = Phase::Entities { next: 0 };
                    return Ok(());
                }
                let uploaded = {
                    let parsed = self.parsed.as_mut().expect(ENGINE_STAGE_PANIC);
                    let packed = parsed.primitives[next].take_packed();
                    upload_packed(api, next, packed)
                };
                match uploaded {
                    Ok(mesh) => {
                        let engine = self.engine.as_mut().expect(ENGINE_STAGE_PANIC);
                        engine.meshes.push(mesh);
                        self.phase = Phase::Meshes { next: next + 1 };
                        Ok(())
                    }
                    Err(error) => {
                        self.destroy_partial(api);
                        Err(error)
                    }
                }
            }
            Phase::Entities { next } => {
                let nodes_len = self.parsed.as_ref().expect(ENGINE_STAGE_PANIC).nodes.len();
                if next >= nodes_len {
                    // Load complete: hand the texture-store entries to the
                    // engine's cache (the same hand-off the blocking loader
                    // makes after spawning) and expose the result.
                    textures::release_scene(&self.prefix);
                    let engine = self.engine.take().expect(ENGINE_STAGE_PANIC);
                    self.parsed = None;
                    self.phase = Phase::Finished;
                    let materials = engine.scene_materials();
                    self.outcome = Outcome::Scene(GltfScene {
                        root: engine.root,
                        entities: engine.spawned,
                        materials,
                        bone_buffers: engine.skin_bone_buffers,
                        animations: engine
                            .skin_animations
                            .into_iter()
                            .filter(|skin| !skin.is_empty())
                            .collect(),
                    });
                    return Ok(());
                }
                self.spawn_node(api, next);
                self.phase = Phase::Entities { next: next + 1 };
                Ok(())
            }
            // The callers route CPU phases to `step_cpu_item`; this arm
            // only satisfies exhaustiveness.
            Phase::Buffers | Phase::Images { .. } | Phase::Geometry { .. } | Phase::Finished => {
                Ok(())
            }
        }
    }

    /// One-time engine preparation before the first material: register the
    /// `gltf://` loader and components, spawn the root, hand the parsed
    /// images to the texture store and allocate the skins' bone palettes —
    /// the blocking loader's setup.
    fn materials_setup(&mut self, api: &EngineApi) -> Result<(), GltfError> {
        textures::ensure_loader_registered(api);
        let (with_lights, with_skinned, images, materials_len, primitives_len, nodes_len) = {
            let parsed = self.parsed.as_mut().expect(ENGINE_STAGE_PANIC);
            let with_lights = parsed.nodes.iter().any(|n| n.light.is_some());
            let with_skinned = parsed.nodes.iter().any(|n| n.skin.is_some());
            (
                with_lights,
                with_skinned,
                std::mem::take(&mut parsed.images),
                parsed.materials.len(),
                parsed.primitives.len(),
                parsed.nodes.len(),
            )
        };
        let with_animations = self.opts.animations_dir.is_some() && with_skinned;
        let ids = register_components(api, with_lights, with_skinned, with_animations)?;
        let root = api.client_world.spawn();
        for (key, image) in images {
            textures::publish(&format!("{}{key}", self.prefix), image);
        }
        // The up-axis fix and the unit scale live on the root alone; nodes
        // keep their file-local TRS.
        api.client_world.set(
            root,
            ids.transform,
            TransformComponent {
                position: Vec3::ZERO,
                rotation: self.opts.root_rotation,
                scale: Vec3::splat(self.opts.scale),
            },
        );
        // One bone palette per skin a skinned node actually draws with. The
        // pool fills it with identity matrices — the bind pose, since an
        // identity palette applies no transform (see the crate docs for the
        // palette space convention). Written again (with poses) by the
        // animation stage later; nothing here animates.
        let parsed = self.parsed.as_ref().expect(ENGINE_STAGE_PANIC);
        let mut skin_bone_buffers = vec![0u32; parsed.skins.len()];
        for node in &parsed.nodes {
            let Some(si) = node.skin else {
                continue;
            };
            if node.primitives.is_empty() || skin_bone_buffers[si] != 0 {
                continue;
            }
            let handle = api.bone_buffer.alloc(parsed.skins[si].joints.len() as u32);
            if handle == 0 {
                api.client_world.destroy(root);
                return Err(GltfError::EngineRefused(format!(
                    "bone buffer allocation for skin {si} ({} joints) failed",
                    parsed.skins[si].joints.len()
                )));
            }
            skin_bone_buffers[si] = handle;
        }
        // Animation resources per skin: `<stem>_skeleton.ozz` plus one
        // `<AnimationName>.ozz` per glTF animation (the ozz importer's
        // output layout). Handles live in the engine pools and free with
        // the scene; a missing or corrupt archive fails the load — a
        // player without its clips is worse than no player.
        let mut skin_animations = vec![SkinAnimations::default(); parsed.skins.len()];
        if let Some(anim_dir) = self.opts.animations_dir.as_ref() {
            let stem = self
                .file
                .strip_suffix(".gltf")
                .or_else(|| self.file.strip_suffix(".glb"))
                .unwrap_or(&self.file);
            // Rollback on failure: every skin's resources and the bone
            // palettes allocated above, then the root entity.
            macro_rules! bail {
                ($message:expr) => {
                    return Err(bail_anim_load(
                        api,
                        &skin_animations,
                        &skin_bone_buffers,
                        root,
                        $message,
                    ));
                };
            }
            for (si, skin) in parsed.skins.iter().enumerate() {
                if skin_bone_buffers[si] == 0 {
                    continue;
                }
                if skin.inverse_binds.is_empty() {
                    log::warn!(
                        "[gltf] {}: skin {si} has no inverseBindMatrices — no animation player",
                        self.file
                    );
                    continue;
                }
                let skeleton_path = format!("{}/{}_skeleton.ozz", anim_dir.display(), stem);
                let skeleton = api.anim.skeleton_load(&skeleton_path);
                if skeleton == 0 {
                    bail!(format!(
                        "animation skeleton archive '{skeleton_path}' failed to load \
                         (engine log has the cause)"
                    ));
                }
                let bind_pose = api.anim.bind_set(&skin.inverse_binds);
                if bind_pose == 0 {
                    api.anim.skeleton_free(skeleton);
                    bail!(format!("inverse-bind palette upload for skin {si} failed"));
                }
                let mut clips = Vec::with_capacity(parsed.animation_names.len());
                for name in &parsed.animation_names {
                    let clip_path = format!("{}/{}.ozz", anim_dir.display(), name);
                    let handle = api.anim.animation_load(&clip_path);
                    if handle == 0 {
                        api.anim.bind_free(bind_pose);
                        api.anim.skeleton_free(skeleton);
                        for handle in &clips {
                            api.anim.animation_free(*handle);
                        }
                        bail!(format!(
                            "animation clip archive '{clip_path}' failed to load \
                             (engine log has the cause)"
                        ));
                    }
                    clips.push(handle);
                }
                log::info!(
                    "[gltf] {}: skin {si}: animation player attached ({} joints, clips: {})",
                    self.file,
                    skin.joints.len(),
                    if parsed.animation_names.is_empty() {
                        "none".to_owned()
                    } else {
                        parsed.animation_names.join(", ")
                    }
                );
                skin_animations[si] = SkinAnimations {
                    skeleton,
                    bind_pose,
                    clips,
                };
            }
        }
        self.engine = Some(EnginePhase {
            ids,
            root,
            material_handles: Vec::with_capacity(materials_len),
            skinned_material_handles: vec![MaterialHandle::NONE; materials_len],
            meshes: Vec::with_capacity(primitives_len),
            skin_bone_buffers,
            skin_animations,
            spawned: Vec::new(),
            node_entities: vec![EntityId::default(); nodes_len],
        });
        self.phase = Phase::Materials {
            setup_done: true,
            next: 0,
        };
        Ok(())
    }

    /// Spawn the entity (plus per-primitive children) for parsed node
    /// `next`. Node order is preorder DFS, so parents exist before children
    /// are parented.
    fn spawn_node(&mut self, api: &EngineApi, next: usize) {
        let parsed = self.parsed.as_ref().expect(ENGINE_STAGE_PANIC);
        let engine = self.engine.as_mut().expect(ENGINE_STAGE_PANIC);
        let node = &parsed.nodes[next];
        let w = &api.client_world;
        let entity = w.spawn();
        engine.node_entities[next] = entity;
        engine.spawned.push(entity);
        w.set(
            entity,
            engine.ids.transform,
            TransformComponent {
                position: Vec3::from_array(node.translation),
                rotation: Quat::from_array(node.rotation),
                scale: Vec3::from_array(node.scale),
            },
        );
        let parent = node
            .parent
            .map(|p| engine.node_entities[p])
            .unwrap_or(engine.root);
        w.set_parent(entity, Some(parent));
        if let (Some(light), Some(light_id)) = (node.light, engine.ids.point_light) {
            w.set(
                entity,
                light_id,
                PointLight {
                    color: light.color,
                    intensity: light.intensity,
                    range: light.range,
                    _pad: [0.0; 3],
                },
            );
        }
        for (k, &prim_i) in node.primitives.iter().enumerate() {
            let target = if k == 0 {
                entity
            } else {
                let child = w.spawn();
                engine.spawned.push(child);
                w.set(
                    child,
                    engine.ids.transform,
                    TransformComponent {
                        position: Vec3::ZERO,
                        rotation: Quat::IDENTITY,
                        scale: Vec3::ONE,
                    },
                );
                w.set_parent(child, Some(entity));
                child
            };
            let m = &engine.meshes[prim_i];
            let prim = &parsed.primitives[prim_i];
            if let (true, Some(skinned_id)) = (prim.skinned, engine.ids.skinned_mesh) {
                // Skinned draw: GEOMETRY is the `Mesh3D` below; the
                // `SkinnedMesh3D` marker carries the palette — the node
                // skin's bone buffer (allocated for every skin a skinned
                // node draws with, so the handle is valid here). Identity
                // palette = bind pose.
                let skin_index = node.skin.expect("skinned primitive implies a node skin");
                let bone_buffer = engine.skin_bone_buffers[skin_index];
                w.set(
                    target,
                    skinned_id,
                    SkinnedMesh3D::new(bone_buffer),
                );
                // Animation resources for this skin exist only when
                // `animations_dir` was set and the archives loaded; the
                // player starts paused on the first clip (bind pose).
                if let (Some(anim_player_id), Some(skin_anim)) = (
                    engine.ids.animation_player,
                    engine
                        .skin_animations
                        .get(skin_index)
                        .filter(|s| !s.is_empty()),
                ) {
                    w.set(
                        target,
                        anim_player_id,
                        AnimationPlayer::new(
                            skin_anim.skeleton,
                            skin_anim.bind_pose,
                            &skin_anim.clips,
                        ),
                    );
                }
            }
            // GEOMETRY for both paths — the skinned marker above only
            // switches the vertex path on this `Mesh3D`.
            w.set(
                target,
                engine.ids.mesh,
                Mesh3D::with_handle(m.handle).set_local_bounds(m.bounds_min, m.bounds_max),
            );
            let mat = if prim.skinned {
                prim.material
                    .and_then(|mi| engine.skinned_material_handles.get(mi).copied())
                    .unwrap_or(MaterialHandle::NONE)
            } else {
                prim.material
                    .and_then(|mi| engine.material_handles.get(mi).copied())
                    .unwrap_or(MaterialHandle::NONE)
            };
            w.set(target, engine.ids.draw_mat, DrawMaterial::with_handle(mat));
        }
    }

    /// Destroy the partial scene (spawned entities + root) when an engine
    /// stage fails or the load is aborted: free the allocated bone palettes
    /// and release every material created so far (the loader owns them, so
    /// even a hash-dedup hit against another scene's material only drops one
    /// reference).
    fn destroy_partial(&mut self, api: &EngineApi) {
        if let Some(engine) = self.engine.take() {
            for handle in engine.scene_materials() {
                api.materials.release(handle.0);
            }
            for skin in &engine.skin_animations {
                free_skin_animations(api, skin);
            }
            for handle in engine.skin_bone_buffers.iter().copied().filter(|h| *h != 0) {
                api.bone_buffer.free(handle);
            }
            for entity in engine.spawned.iter().rev() {
                if api.client_world.is_alive(*entity) {
                    api.client_world.destroy(*entity);
                }
            }
            if api.client_world.is_alive(engine.root) {
                api.client_world.destroy(engine.root);
            }
        }
    }
}

impl Drop for SceneLoad {
    fn drop(&mut self) {
        // The texture store only serves the hand-off while a scene's
        // materials are being created; an unfinished or aborted load must
        // not leave its entries resolvable. Releasing twice (finished load)
        // is a no-op.
        textures::release_scene(&self.prefix);
    }
}

/// Destroy every entity of a [`load_scene`] result and release the scene's
/// engine resources: materials (the last owner frees the material, its GPU
/// SSBO row and its texture slots for reuse), bone palettes and animation
/// resources. Mesh GPU memory is reclaimed by the engine's registry sweep
/// once the entities are gone. Safe to call once per loaded scene, and safe
/// **after a client scene flush** (`flush_client_scene`): every entity is
/// checked with `is_alive` before `destroy`, so entities the engine already
/// destroyed are skipped.
pub fn unload_scene(api: &EngineApi, scene: &GltfScene) {
    for entity in scene.entities.iter().rev() {
        if api.client_world.is_alive(*entity) {
            api.client_world.destroy(*entity);
        }
    }
    if api.client_world.is_alive(scene.root) {
        api.client_world.destroy(scene.root);
    }
    for handle in &scene.materials {
        api.materials.release(handle.0);
    }
    for handle in scene.bone_buffers.iter().copied().filter(|h| *h != 0) {
        api.bone_buffer.free(handle);
    }
    for skin in &scene.animations {
        free_skin_animations(api, skin);
    }
}

/// Extract the top-level JSON of a `.gltf` (whole file) or `.glb`
/// (JSON chunk after the 12-byte header).
fn top_level_json(raw: &[u8]) -> Result<serde_json::Value, GltfError> {
    let json: &[u8] = if raw.len() >= 20 && &raw[0..4] == b"glTF" {
        let chunk_len = u32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize;
        raw.get(20..20 + chunk_len)
            .ok_or_else(|| GltfError::Decode("GLB JSON chunk out of bounds".to_owned()))?
    } else {
        raw
    };
    serde_json::from_slice(json).map_err(|e| GltfError::Decode(format!("JSON: {e}")))
}

fn check_required_extensions(raw: &[u8]) -> Result<(), GltfError> {
    let json = top_level_json(raw)?;
    let Some(required) = json.get("extensionsRequired").and_then(|v| v.as_array()) else {
        return Ok(());
    };
    let unsupported: Vec<String> = required
        .iter()
        .filter_map(|v| v.as_str())
        .filter(|name| !SUPPORTED_REQUIRED.contains(name))
        .map(str::to_owned)
        .collect();
    if unsupported.is_empty() {
        Ok(())
    } else {
        Err(GltfError::Unsupported {
            extensions: unsupported,
        })
    }
}

fn log_used_extensions(raw: &[u8], file: &str) {
    let Ok(json) = top_level_json(raw) else {
        return; // reported later by the real import
    };
    if let Some(used) = json.get("extensionsUsed").and_then(|v| v.as_array()) {
        for name in used.iter().filter_map(|v| v.as_str()) {
            if !SUPPORTED_REQUIRED.contains(&name) {
                log::warn!(
                    "[gltf] {file}: uses optional extension {name} (not implemented; rendering may differ)"
                );
            }
        }
    }
}

/// Component ids registered by name (idempotent — the engine registers the
/// same names).
struct ComponentIds {
    transform: ComponentId,
    mesh: ComponentId,
    skinned_mesh: Option<ComponentId>,
    draw_mat: ComponentId,
    point_light: Option<ComponentId>,
    animation_player: Option<ComponentId>,
}

/// Rollback for a failed animation setup in [`SceneLoad`]: free every
/// skin's animation handles and bone palette, destroy the root, and return
/// the load error.
fn bail_anim_load(
    api: &EngineApi,
    skins: &[SkinAnimations],
    bone_buffers: &[u32],
    root: EntityId,
    message: String,
) -> GltfError {
    for skin in skins {
        free_skin_animations(api, skin);
    }
    for handle in bone_buffers.iter().copied().filter(|h| *h != 0) {
        api.bone_buffer.free(handle);
    }
    api.client_world.destroy(root);
    GltfError::EngineRefused(message)
}

/// Free one skin's engine-side animation handles (per kind; stale or zero
/// handles are no-ops on the engine side).
fn free_skin_animations(api: &EngineApi, skin: &SkinAnimations) {
    if skin.bind_pose != 0 {
        api.anim.bind_free(skin.bind_pose);
    }
    for handle in &skin.clips {
        api.anim.animation_free(*handle);
    }
    if skin.skeleton != 0 {
        api.anim.skeleton_free(skin.skeleton);
    }
}

fn register_components(
    api: &EngineApi,
    with_lights: bool,
    with_skinned: bool,
    with_animations: bool,
) -> Result<ComponentIds, GltfError> {
    let w = &api.client_world;
    let reg = |name: &str, size: usize, align: usize| {
        w.register_component(name, size, align)
            .map_err(|e| GltfError::EngineRefused(format!("register component {name}: {e}")))
    };
    Ok(ComponentIds {
        transform: reg(
            "TransformComponent",
            std::mem::size_of::<TransformComponent>(),
            std::mem::align_of::<TransformComponent>(),
        )?,
        mesh: reg(
            "Mesh3D",
            std::mem::size_of::<Mesh3D>(),
            std::mem::align_of::<Mesh3D>(),
        )?,
        draw_mat: reg(
            "DrawMaterial",
            std::mem::size_of::<DrawMaterial>(),
            std::mem::align_of::<DrawMaterial>(),
        )?,
        skinned_mesh: with_skinned.then(|| {
            reg(
                "SkinnedMesh3D",
                std::mem::size_of::<SkinnedMesh3D>(),
                std::mem::align_of::<SkinnedMesh3D>(),
            )
            .expect("register SkinnedMesh3D")
        }),
        point_light: with_lights.then(|| {
            reg(
                "PointLight",
                std::mem::size_of::<PointLight>(),
                std::mem::align_of::<PointLight>(),
            )
            .expect("register PointLight")
        }),
        animation_player: with_animations.then(|| {
            reg(
                "AnimationPlayer",
                std::mem::size_of::<AnimationPlayer>(),
                std::mem::align_of::<AnimationPlayer>(),
            )
            .expect("register AnimationPlayer")
        }),
    })
}

// One uploaded primitive: handle + local bounds (the material comes from
// the parsed primitive at spawn time — static vs skinned pick different
// material handles).
struct UploadedMesh {
    handle: MeshHandle,
    bounds_min: [f32; 3],
    bounds_max: [f32; 3],
}

/// Move the packed bytes into `Mesh` and hand them to the host (the FFI
/// copies the bytes; the Mesh is dropped here). One engine work item of the
/// `Meshes` stage.
fn upload_packed(
    api: &EngineApi,
    index: usize,
    packed: vertex::PackedPrimitive,
) -> Result<UploadedMesh, GltfError> {
    if packed.vertex_bytes.is_empty() {
        return Err(GltfError::Decode(format!(
            "primitive {index} has no vertices"
        )));
    }
    let mut mesh = Mesh::empty();
    mesh.vertex_bytes = packed.vertex_bytes;
    mesh.vertex_size = packed.vertex_size;
    mesh.indices = packed.indices;
    mesh.bounds_min = packed.bounds_min;
    mesh.bounds_max = packed.bounds_max;
    let handle = api.mesh.create_packed(&mesh, 0);
    if !handle.is_valid() {
        return Err(GltfError::EngineRefused(format!(
            "mesh upload of primitive {index} failed (engine log has the cause)"
        )));
    }
    Ok(UploadedMesh {
        handle,
        bounds_min: packed.bounds_min,
        bounds_max: packed.bounds_max,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use deerpunk_engine_common::texture_image::{CompressedFormat, CompressedImage, TextureImage};

    // ── LoadProgress::fraction ──

    /// The documented stage weights (Images 55%, Geometry 20%, Materials
    /// 15%, Meshes 8%, Entities 2%) with exact endpoints.
    #[test]
    fn fraction_weights() {
        let f = |stage, done, total| LoadProgress { stage, done, total }.fraction();
        assert_eq!(f(LoadStage::Buffers, 0, 1), 0.0);
        assert_eq!(f(LoadStage::Images, 0, 0), 0.55); // empty stage = done
        assert!((f(LoadStage::Images, 1, 2) - 0.275).abs() < 1e-6);
        assert!((f(LoadStage::Geometry, 1, 4) - 0.60).abs() < 1e-6);
        assert_eq!(f(LoadStage::Materials, 10, 10), 0.90);
        assert_eq!(f(LoadStage::Meshes, 0, 5), 0.90);
        // Hostile input stays inside 0..=1.
        assert_eq!(f(LoadStage::Images, 9, 4), 0.55);
        assert_eq!(f(LoadStage::Entities, 7, 7), 1.0);
    }

    /// `fraction` never decreases while a load walks its stages, and ends
    /// at exactly 1.
    #[test]
    fn fraction_is_monotonic() {
        let stages = [
            (LoadStage::Buffers, 1u32),
            (LoadStage::Images, 3),
            (LoadStage::Geometry, 7),
            (LoadStage::Materials, 2),
            (LoadStage::Meshes, 5),
            (LoadStage::Entities, 4),
        ];
        let mut last = 0.0f32;
        for (stage, total) in stages {
            for done in 0..=total {
                let fraction = LoadProgress { stage, done, total }.fraction();
                assert!(
                    fraction >= last,
                    "{stage:?} {done}/{total}: {fraction} < {last}"
                );
                last = fraction;
            }
        }
        assert_eq!(last, 1.0);
    }

    // ── staged CPU stages on a fixture scene ──

    /// Unique per-test fixture directory (tests run in parallel threads).
    fn fixture_dir(test: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "deerpunk-gltf-staged-{}-{test}",
            std::process::id()
        ))
    }

    fn png_bytes(size: u32, pixel: [u8; 4]) -> Vec<u8> {
        let mut image = image::RgbaImage::new(size, size);
        for p in image.pixels_mut() {
            *p = image::Rgba(pixel);
        }
        let mut out = std::io::Cursor::new(Vec::new());
        image
            .write_to(&mut out, image::ImageFormat::Png)
            .expect("encode png");
        out.into_inner()
    }

    fn base64(data: &[u8]) -> String {
        const TABLE: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
        for chunk in data.chunks(3) {
            let b = [
                chunk[0],
                *chunk.get(1).unwrap_or(&0),
                *chunk.get(2).unwrap_or(&0),
            ];
            let n = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
            out.push(TABLE[(n >> 18) as usize & 63] as char);
            out.push(TABLE[(n >> 12) as usize & 63] as char);
            out.push(if chunk.len() > 1 {
                TABLE[(n >> 6) as usize & 63] as char
            } else {
                '='
            });
            out.push(if chunk.len() > 2 {
                TABLE[n as usize & 63] as char
            } else {
                '='
            });
        }
        out
    }

    /// Two triangles, two materials (albedo → image 0, normal → image 1),
    /// two PNG images as data URIs, one node.
    fn write_fixture(dir: &Path) {
        std::fs::create_dir_all(dir).expect("create fixture dir");
        let png0 = base64(&png_bytes(2, [255, 0, 0, 255]));
        let png1 = base64(&png_bytes(2, [0, 255, 0, 255]));
        let bin = {
            let mut bin = Vec::new();
            let mut push_vec3 = |buf: &mut Vec<u8>, v: [f32; 3]| {
                for f in v {
                    buf.extend_from_slice(&f.to_le_bytes());
                }
            };
            for p in [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
                push_vec3(&mut bin, p);
            }
            for uv in [[0.0f32, 0.0], [1.0, 0.0], [0.0, 1.0]] {
                for f in uv {
                    bin.extend_from_slice(&f.to_le_bytes());
                }
            }
            for i in 0u16..3 {
                bin.extend_from_slice(&i.to_le_bytes());
            }
            for p in [[2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [2.0, 1.0, 0.0]] {
                push_vec3(&mut bin, p);
            }
            for uv in [[0.0f32, 0.0], [1.0, 0.0], [0.0, 1.0]] {
                for f in uv {
                    bin.extend_from_slice(&f.to_le_bytes());
                }
            }
            for i in 0u16..3 {
                bin.extend_from_slice(&i.to_le_bytes());
            }
            bin
        };
        let bin_b64 = base64(&bin);
        assert_eq!(bin.len(), 132);
        let json = format!(
            r#"{{
                "asset": {{"version": "2.0"}},
                "scene": 0,
                "scenes": [{{"nodes": [0]}}],
                "nodes": [{{"mesh": 0, "name": "tris"}}],
                "meshes": [{{"primitives": [
                    {{"attributes": {{"POSITION": 0, "TEXCOORD_0": 1}}, "indices": 2, "material": 0}},
                    {{"attributes": {{"POSITION": 3, "TEXCOORD_0": 4}}, "indices": 5, "material": 1}}
                ]}}],
                "materials": [
                    {{"name": "albedo", "pbrMetallicRoughness": {{
                        "baseColorTexture": {{"index": 0}}, "metallicFactor": 0.0, "roughnessFactor": 1.0
                    }}}},
                    {{"name": "normalled", "pbrMetallicRoughness": {{"baseColorFactor": [1.0, 1.0, 1.0, 1.0]}},
                      "normalTexture": {{"index": 1}}}}
                ],
                "images": [
                    {{"uri": "data:image/png;base64,{png0}"}},
                    {{"uri": "data:image/png;base64,{png1}"}}
                ],
                "textures": [{{"source": 0}}, {{"source": 1}}],
                "accessors": [
                    {{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                      "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]}},
                    {{"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC2"}},
                    {{"bufferView": 2, "componentType": 5123, "count": 3, "type": "SCALAR"}},
                    {{"bufferView": 3, "componentType": 5126, "count": 3, "type": "VEC3",
                      "min": [2.0, 0.0, 0.0], "max": [3.0, 1.0, 0.0]}},
                    {{"bufferView": 4, "componentType": 5126, "count": 3, "type": "VEC2"}},
                    {{"bufferView": 5, "componentType": 5123, "count": 3, "type": "SCALAR"}}
                ],
                "bufferViews": [
                    {{"buffer": 0, "byteOffset": 0, "byteLength": 36}},
                    {{"buffer": 0, "byteOffset": 36, "byteLength": 24}},
                    {{"buffer": 0, "byteOffset": 60, "byteLength": 6}},
                    {{"buffer": 0, "byteOffset": 66, "byteLength": 36}},
                    {{"buffer": 0, "byteOffset": 102, "byteLength": 24}},
                    {{"buffer": 0, "byteOffset": 126, "byteLength": 6}}
                ],
                "buffers": [{{"byteLength": 132, "uri": "data:application/octet-stream;base64,{bin_b64}"}}]
            }}"#
        );
        std::fs::write(dir.join("fixture.gltf"), json).expect("write fixture");
    }

    /// A `.gltf` with **file URI** images: albedo → `albedo.png`, packed
    /// metallicRoughness → `mr.png` (composed ORM, factors neutral).
    fn write_file_uri_fixture(dir: &Path) {
        std::fs::create_dir_all(dir).expect("create fixture dir");
        std::fs::write(dir.join("albedo.png"), png_bytes(4, [255, 0, 0, 255]))
            .expect("write albedo.png");
        std::fs::write(dir.join("mr.png"), png_bytes(4, [0, 255, 128, 255])).expect("write mr.png");
        let mut bin = Vec::new();
        for p in [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
            for f in p {
                bin.extend_from_slice(&f.to_le_bytes());
            }
        }
        for uv in [[0.0f32, 0.0], [1.0, 0.0], [0.0, 1.0]] {
            for f in uv {
                bin.extend_from_slice(&f.to_le_bytes());
            }
        }
        for i in 0u16..3 {
            bin.extend_from_slice(&i.to_le_bytes());
        }
        let bin_b64 = base64(&bin);
        let json = format!(
            r#"{{
                "asset": {{"version": "2.0"}},
                "scene": 0,
                "scenes": [{{"nodes": [0]}}],
                "nodes": [{{"mesh": 0, "name": "tri"}}],
                "meshes": [{{"primitives": [
                    {{"attributes": {{"POSITION": 0, "TEXCOORD_0": 1}}, "indices": 2, "material": 0}}
                ]}}],
                "materials": [
                    {{"name": "shaded", "pbrMetallicRoughness": {{
                        "baseColorTexture": {{"index": 0}},
                        "metallicRoughnessTexture": {{"index": 1}},
                        "metallicFactor": 1.0, "roughnessFactor": 1.0
                    }}}}
                ],
                "images": [{{"uri": "albedo.png"}}, {{"uri": "mr.png"}}],
                "textures": [{{"source": 0}}, {{"source": 1}}],
                "accessors": [
                    {{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                      "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]}},
                    {{"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC2"}},
                    {{"bufferView": 2, "componentType": 5123, "count": 3, "type": "SCALAR"}}
                ],
                "bufferViews": [
                    {{"buffer": 0, "byteOffset": 0, "byteLength": 36}},
                    {{"buffer": 0, "byteOffset": 36, "byteLength": 24}},
                    {{"buffer": 0, "byteOffset": 60, "byteLength": 6}}
                ],
                "buffers": [{{"byteLength": 66, "uri": "data:application/octet-stream;base64,{bin_b64}"}}]
            }}"#
        );
        std::fs::write(dir.join("fixture.gltf"), json).expect("write fixture");
    }

    /// `prefer_ktx2` loads `.ktx2` siblings instead of decoding the PNGs:
    /// the albedo image skips the decode entirely (progress totals count it
    /// out), the metallicRoughness image still decodes because the ORM
    /// composer needs its pixels, and the published albedo payload is the
    /// compressed blocks. Without the option both images decode as before.
    #[test]
    fn prefer_ktx2_resolves_siblings_on_temp_fixture() {
        let dir = fixture_dir("ktx2");
        write_file_uri_fixture(&dir);
        let lengths: Vec<usize> = (0..3u32)
            .map(|level| CompressedImage::level_bytes(CompressedFormat::Astc4x4, 4, 4, level))
            .collect();
        std::fs::write(
            dir.join("albedo.ktx2"),
            ktx2::build_ktx2(158, 4, 4, &lengths, 0),
        )
        .expect("write albedo.ktx2");
        std::fs::write(
            dir.join("mr.ktx2"),
            ktx2::build_ktx2(158, 4, 4, &lengths, 0),
        )
        .expect("write mr.ktx2");

        // With prefer_ktx2: the albedo sibling replaces the decode, the
        // composer input keeps decoding.
        let opts = GltfLoadOptions::new().with_prefer_ktx2(true);
        let mut load = SceneLoad::open(&dir, "fixture.gltf", &opts).expect("open");
        assert_eq!(load.totals.images, 1, "only the composer input decodes");
        loop {
            match load.step_cpu(Duration::MAX) {
                None => continue,
                Some(Ok(())) => break,
                Some(Err(error)) => panic!("cpu stages failed: {error:?}"),
            }
        }
        let parsed = load.parsed.as_ref().expect("cpu half done");
        let images: Vec<(&str, bool)> = parsed
            .images
            .iter()
            .map(|(key, image)| {
                (
                    key.as_str(),
                    matches!(image.as_ref(), TextureImage::Compressed(_)),
                )
            })
            .collect();
        // img0 = the KTX2 albedo (compressed); ormc0 = composed from the
        // decoded metallicRoughness (RGBA8).
        assert_eq!(
            images,
            vec![("img0", true), ("ormc0", false)],
            "albedo arrives compressed, composed ORM stays RGBA"
        );
        // The KTX2 slot carries the sibling's dimensions.
        let compressed = parsed
            .images
            .iter()
            .find(|(key, _)| key == "img0")
            .map(|(_, image)| image.width())
            .expect("img0 published");
        assert_eq!(compressed, 4);

        // Default options keep the plain decode path.
        let mut load =
            SceneLoad::open(&dir, "fixture.gltf", &GltfLoadOptions::new()).expect("open");
        assert_eq!(load.totals.images, 2, "both images decode");

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `open` → one `step_cpu` item per call walks Buffers → Images →
    /// Geometry with the right totals and produces the parsed scene.
    #[test]
    fn staged_cpu_stages_parse_fixture() {
        let dir = fixture_dir("cpu");
        write_fixture(&dir);

        let opts = GltfLoadOptions::new();
        let mut load = SceneLoad::open(&dir, "fixture.gltf", &opts).expect("open");
        // One image per work item, so the walk below lists every step.
        load.decode_batch = 1;
        assert_eq!(
            load.progress(),
            LoadProgress {
                stage: LoadStage::Buffers,
                done: 0,
                total: 1,
            }
        );

        // `Duration::ZERO` runs exactly one work item per call.
        let mut seen = vec![load.progress()];
        loop {
            match load.step_cpu(Duration::ZERO) {
                None => seen.push(load.progress()),
                Some(Ok(())) => break,
                Some(Err(error)) => panic!("cpu stages failed: {error:?}"),
            }
        }
        // Later calls keep reporting the finished CPU half.
        assert!(matches!(load.step_cpu(Duration::ZERO), Some(Ok(()))));

        // The parse output: both materials, both packed primitives, the two
        // published images (albedo of material 0, normal of material 1) and
        // the node.
        let parsed = load.parsed.as_ref().expect("cpu half done");
        assert_eq!(parsed.materials.len(), 2);
        assert_eq!(parsed.primitives.len(), 2);
        assert_eq!(parsed.nodes.len(), 1);
        let keys: Vec<&str> = parsed.images.iter().map(|(k, _)| k.as_str()).collect();
        assert_eq!(keys, ["img0", "nrm1"]);
        assert_eq!(parsed.primitives[0].packed.indices, [0u32, 1, 2]);
        assert_eq!(
            parsed.primitives[1].packed.vertex_bytes.len(),
            3 * vertex::VERTEX_STRIDE
        );

        // The progress walked the CPU stages with the right totals.
        let stages: Vec<(LoadStage, u32, u32)> =
            seen.iter().map(|p| (p.stage, p.done, p.total)).collect();
        assert_eq!(
            stages,
            vec![
                (LoadStage::Buffers, 0, 1),
                (LoadStage::Images, 0, 2),
                (LoadStage::Images, 1, 2),
                (LoadStage::Images, 2, 2),
                (LoadStage::Geometry, 0, 4), // 2 materials + 2 primitives
                (LoadStage::Geometry, 1, 4),
                (LoadStage::Geometry, 2, 4),
                (LoadStage::Geometry, 3, 4),
                (LoadStage::Geometry, 4, 4),
                (LoadStage::Materials, 0, 2),
            ]
        );
        // Monotonic overall fraction across the walked stages.
        let mut last = 0.0f32;
        for progress in &seen {
            let fraction = progress.fraction();
            assert!(fraction >= last, "{progress:?}: {fraction} < {last}");
            last = fraction;
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A `SceneLoad` dropped mid-load releases the texture-store entries
    /// published under its prefix.
    #[test]
    fn dropped_load_releases_published_textures() {
        let dir = fixture_dir("drop");
        write_fixture(&dir);
        let prefix = textures::scene_prefix(&dir.join("fixture.gltf").display().to_string());

        let load = SceneLoad::open(&dir, "fixture.gltf", &GltfLoadOptions::new()).expect("open");
        // Simulate the materials hand-off having published an entry.
        textures::publish(
            &format!("{prefix}img0"),
            std::sync::Arc::new(deerpunk_engine_common::texture_image::TextureImage::Rgba(
                deerpunk_engine_common::texture_image::RgbaImage {
                    width: 1,
                    height: 1,
                    pixels: vec![0; 4],
                },
            )),
        );
        assert!(textures::scene_published(&prefix));

        drop(load);
        assert!(!textures::scene_published(&prefix));

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// One `Images` work item decodes `decode_batch` images in parallel and
    /// keeps the file order: a batch covering the fixture's two images
    /// finishes the stage in one item, with the same pixels a sequential
    /// decode produces.
    #[test]
    fn images_decode_in_parallel_batches() {
        let dir = fixture_dir("batch");
        write_fixture(&dir);

        let opts = GltfLoadOptions::new();
        let mut load = SceneLoad::open(&dir, "fixture.gltf", &opts).expect("open");
        load.decode_batch = 4;
        assert!(matches!(load.step_cpu(Duration::ZERO), None)); // buffers
        assert_eq!(
            load.progress(),
            LoadProgress {
                stage: LoadStage::Images,
                done: 0,
                total: 2
            }
        );
        assert!(matches!(load.step_cpu(Duration::ZERO), None)); // both images
        assert_eq!(
            load.progress(),
            LoadProgress {
                stage: LoadStage::Images,
                done: 2,
                total: 2
            }
        );

        fn shape(data: &gltf::image::Data) -> (u32, u32, &[u8]) {
            (data.width, data.height, data.pixels.as_slice())
        }
        let sequential: Vec<_> = load
            .gltf
            .document
            .images()
            .map(|image| {
                gltf::image::Data::from_source(image.source(), Some(&load.base), &load.buffers)
                    .expect("sequential decode")
            })
            .collect();
        let batched: Vec<_> = load
            .sources
            .iter()
            .map(|slot| match slot.as_ref().expect("decoded slot") {
                ImageSource::Decode(data) => shape(data),
                ImageSource::Ktx2(_) => panic!("data-URI fixture has no KTX2 siblings"),
            })
            .collect();
        let expected: Vec<_> = sequential.iter().map(shape).collect();
        assert_eq!(batched, expected);

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Times the staged loader's CPU half (buffers, image decode, parse) on
    /// the real Bistro asset, per stage. Ignored by default so the suite
    /// stays fast; run with `cargo test -p deerpunk-engine-gltf --release
    /// bistro -- --ignored --nocapture` (without `--release` for the debug
    /// cost).
    #[test]
    #[ignore = "times the real Bistro asset"]
    fn bistro_cpu_stage_timing() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../examples/showcase/gamedir/scenes/bistro");
        if !dir.join("BistroExterior.gltf").is_file() {
            log::warn!("bistro asset not present at {}", dir.display());
            return;
        }
        let mut load =
            SceneLoad::open(&dir, "BistroExterior.gltf", &GltfLoadOptions::new()).expect("open");
        let all = Instant::now();
        let mut stage = load.progress().stage;
        let mut stage_start = Instant::now();
        loop {
            match load.step_cpu(Duration::ZERO) {
                Some(Ok(())) => break,
                Some(Err(error)) => panic!("cpu stages failed: {error:?}"),
                None => {}
            }
            let current = load.progress().stage;
            if current != stage {
                log::info!("bistro: {stage:?} {:?}", stage_start.elapsed());
                stage = current;
                stage_start = Instant::now();
            }
        }
        let parsed = load.parsed.as_ref().expect("cpu half done");
        eprintln!(
            "bistro: {stage:?} {:?}; cpu half {:?} in batches of {} images — \
             {} materials, {} primitives, {} images",
            stage_start.elapsed(),
            all.elapsed(),
            load.decode_batch,
            parsed.materials.len(),
            parsed.primitives.len(),
            load.totals.images
        );
    }
}
