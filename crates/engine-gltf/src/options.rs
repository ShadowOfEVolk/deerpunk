//! Loader configuration.

use glam::Quat;
use std::path::PathBuf;

/// Rotation that maps glTF axes into engine axes. glTF is Y-up, metres,
/// right-handed; the engine is Z-up (HL style: X = right, Y = forward,
/// Z = up — see `crates/engine-common/src/coord.rs`, gravity
/// `(0, 0, -9.81)` in `deerpunk-physics/src/world.rs`).
///
/// [`default_root_rotation`] is +90° about X: glTF +Y (up) → engine +Z,
/// glTF +Z (front) → engine −Y.
pub fn default_root_rotation() -> Quat {
    Quat::from_rotation_x(std::f32::consts::FRAC_PI_2)
}

/// Loader options. The default is spec-conformant glTF: Y-up rotated into the
/// engine's Z-up on the scene root, metres, opaque materials on
/// `shaders/mesh.wgsl`, MASK materials on `shaders/gltf_pbr_cutout.wgsl`
/// (opaque pass with alpha test), BLEND materials on
/// `shaders/gltf_pbr_alpha.wgsl`, skinned primitives (`JOINTS_0` /
/// `WEIGHTS_0`) on `shaders/gltf_pbr_skinned.wgsl`, textures at native size.
#[derive(Clone, Debug)]
pub struct GltfLoadOptions {
    /// Rotation put on the scene root entity. glTF nodes keep their
    /// file-local TRS untouched — the whole up-axis conversion lives on this
    /// single root, so per-file conventions that disagree with the spec are
    /// fixed by changing only this rotation (and [`Self::scale`]).
    pub root_rotation: Quat,
    /// Uniform scale put on the scene root entity. glTF is metres; assets
    /// authored in centimetres load with `scale = 0.01`.
    pub scale: f32,
    /// Shader for `alphaMode: OPAQUE` materials (`file://` path into the
    /// gamedir, as `MaterialsApi::create` expects).
    pub opaque_shader: String,
    /// Shader for `alphaMode: MASK` materials: opaque-pass cut-outs with the
    /// alpha test at the fixed 0.5 cutoff (other `alphaCutoff` values are
    /// logged as dropped by the loader).
    pub cutout_shader: String,
    /// Shader for BLEND materials. BLEND relies on the pass' straight alpha
    /// blending.
    pub alpha_shader: String,
    /// Shader for primitives that carry `JOINTS_0` / `WEIGHTS_0` (skinned
    /// meshes). Alpha mode still routes: MASK adds the `ALPHA_CUTOFF` define
    /// (fixed 0.5 test like the cut-out shader), `doubleSided` adds
    /// `DOUBLE_SIDED`. There is no skinned transparent variant — a BLEND
    /// material on skinned primitives renders through this opaque-pass
    /// shader and is logged as approximated.
    pub skinned_shader: String,
    /// Flip normal-map green channels before upload. glTF normal maps are
    /// OpenGL-style (green channel points at the image top); the engine's
    /// mesh shaders sample with wgpu's top-left V and negate the cotangent
    /// bitangent, which matches OpenGL-style maps. Leave off unless a file
    /// ships DirectX-style normal maps.
    pub flip_normal_green: bool,
    /// Clamp the long texture edge to this many texels before upload
    /// (0 = native). Collapses texture-array size classes for scenes with
    /// many distinct texture sizes; 1024 is a good value for large scenes.
    pub max_texture_size: u32,
    /// Prefer GPU block-compressed KTX2 siblings over decoding the glTF
    /// images: a texture URI ending in `.png` / `.jpg` whose sibling
    /// `<stem>.ktx2` exists (ASTC 4×4 or BC7, full mip chain — see
    /// `examples/showcase/prepare_bistro.py`) loads the KTX2 instead, so
    /// nothing is decoded on the CPU. Off by default; textures that feed
    /// the ORM composer always decode (composition needs pixels).
    pub prefer_ktx2: bool,
    /// Multiplier on the emissive factor (`× KHR_materials_emissive_strength`)
    /// as it becomes the material's `_Emission` radiance, in scene units
    /// where a sunlit white surface is 1.0. glTF factors are authored for a
    /// tonemapped look; a real lamp's emitting surface is a few percent of
    /// daylight, so values around 0.04 keep lamps from outshining the day
    /// while eye adaptation still lifts them at night. 1.0 passes the
    /// factor through unchanged.
    pub emissive_scale: f32,
    /// Directory holding ozz archives for this scene (`None` = no
    /// `AnimationPlayer`): `<dir>/<scene file stem>_skeleton.ozz` plus one
    /// `<dir>/<AnimationName>.ozz` per glTF animation, produced by
    /// `examples/showcase/tools/ozz_import.sh`. When set, every skin with a
    /// skinned drawable gets an `AnimationPlayer` (paused on the first clip)
    /// on the skinned entity, and the scene's animation handles free with the
    /// scene. Path relative to the gamedir, resolved by the engine file
    /// system.
    pub animations_dir: Option<PathBuf>,
}

impl Default for GltfLoadOptions {
    fn default() -> Self {
        Self {
            root_rotation: default_root_rotation(),
            scale: 1.0,
            opaque_shader: "file://shaders/mesh.wgsl".to_owned(),
            cutout_shader: "file://shaders/gltf_pbr_cutout.wgsl".to_owned(),
            alpha_shader: "file://shaders/gltf_pbr_alpha.wgsl".to_owned(),
            skinned_shader: "file://shaders/gltf_pbr_skinned.wgsl".to_owned(),
            flip_normal_green: false,
            max_texture_size: 0,
            prefer_ktx2: false,
            emissive_scale: 1.0,
            animations_dir: None,
        }
    }
}

impl GltfLoadOptions {
    /// Spec-conformant defaults: engine up-axis fix, metres, native textures.
    pub fn new() -> Self {
        Self::default()
    }

    /// Uniform root scale in engine units per glTF metre.
    pub fn with_scale(mut self, scale: f32) -> Self {
        self.scale = scale;
        self
    }

    /// Rotation of the scene root entity (see [`Self::root_rotation`]).
    pub fn with_root_rotation(mut self, rotation: Quat) -> Self {
        self.root_rotation = rotation;
        self
    }

    /// Shader for OPAQUE materials.
    pub fn with_opaque_shader(mut self, path: impl Into<String>) -> Self {
        self.opaque_shader = path.into();
        self
    }

    /// Shader for MASK materials (opaque-pass cut-outs).
    pub fn with_cutout_shader(mut self, path: impl Into<String>) -> Self {
        self.cutout_shader = path.into();
        self
    }

    /// Shader for BLEND materials.
    pub fn with_alpha_shader(mut self, path: impl Into<String>) -> Self {
        self.alpha_shader = path.into();
        self
    }

    /// Shader for skinned primitives (`JOINTS_0` / `WEIGHTS_0`).
    pub fn with_skinned_shader(mut self, path: impl Into<String>) -> Self {
        self.skinned_shader = path.into();
        self
    }

    /// Flip normal-map green channels (DirectX-style maps).
    pub fn with_flip_normal_green(mut self, flip: bool) -> Self {
        self.flip_normal_green = flip;
        self
    }

    /// Clamp the long texture edge (0 = native size).
    pub fn with_max_texture_size(mut self, max: u32) -> Self {
        self.max_texture_size = max;
        self
    }

    /// Load GPU block-compressed `.ktx2` siblings instead of decoding the
    /// images (see [`Self::prefer_ktx2`]).
    pub fn with_prefer_ktx2(mut self, prefer: bool) -> Self {
        self.prefer_ktx2 = prefer;
        self
    }

    /// Scale the emissive factors (see [`Self::emissive_scale`]).
    pub fn with_emissive_scale(mut self, scale: f32) -> Self {
        self.emissive_scale = scale;
        self
    }

    /// Attach `AnimationPlayer`s from the ozz archives in `dir`
    /// (see [`Self::animations_dir`]).
    pub fn with_animations_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.animations_dir = Some(dir.into());
        self
    }
}
