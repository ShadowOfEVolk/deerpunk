//! Loader configuration.

use glam::Quat;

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
/// `shaders/mesh.wgsl`, MASK / BLEND materials on
/// `shaders/gltf_pbr_alpha.wgsl`, textures at native size.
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
    /// Shader for MASK and BLEND materials. MASK additionally loads the
    /// shader with the `ALPHA_MASK` define (alpha cut-out in the fragment
    /// shader); BLEND relies on the pass' straight alpha blending.
    pub alpha_shader: String,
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
}

impl Default for GltfLoadOptions {
    fn default() -> Self {
        Self {
            root_rotation: default_root_rotation(),
            scale: 1.0,
            opaque_shader: "file://shaders/mesh.wgsl".to_owned(),
            alpha_shader: "file://shaders/gltf_pbr_alpha.wgsl".to_owned(),
            flip_normal_green: false,
            max_texture_size: 0,
            prefer_ktx2: false,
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

    /// Shader for MASK / BLEND materials.
    pub fn with_alpha_shader(mut self, path: impl Into<String>) -> Self {
        self.alpha_shader = path.into();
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
}
