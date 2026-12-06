//! Shader metadata extracted from `#@` decorator lines in `.wgsl` files.
//!
//! Format (inline in WGSL, stripped by preprocessor before naga):
//! ```wgsl
//! #@shader pass=mesh_opaque queue=1000 filter=linear
//!
//! #@vertex position float3, normal float3, uv float2, atlas_rect float4, ext_float2_0 float2, ext_float4_0 float4
//!
//! #@prop _BaseColor color [1,1,1,1]
//! @group(0) @binding(0) var<uniform> u_material: MaterialUniform;
//!
//! #@prop _BaseMap texture2d white
//! @group(0) @binding(1) var base_map: texture_2d<f32>;
//! ```
//!
//! Binding index comes from the actual `@binding(N)` in WGSL — not duplicated
//! in the `#@prop` line. The preprocessor associates each `#@prop` with the
//! next `@group/@binding var` or struct field below it.
//!
//! `#@shader` keys: `pass` (pipeline category), `queue` (sort key), `skinned`
//! (bone palette in group 0), `blend` (alpha output mode), `filter`
//! (how the material textures are sampled, see [`TextureFilter`]),
//! `cull` (face-culling override for the mesh pipelines, see [`CullMode`])
//! and `define` (cvar-driven shader permutations, see [`CvarDefine`]).

/// Render pass / pipeline category. Parsed from `#@shader pass=...`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RenderPass {
    /// Opaque PBR mesh, depth-tested, forward.
    MeshOpaque,
    /// Alpha-blended mesh, sorted back-to-front.
    MeshTransparent,
    /// Fullscreen skybox, drawn before opaque, no depth write.
    Skybox,
    /// Fullscreen post effect (tonemap, blur, etc.).
    Fullscreen,
    /// Terrain splat (existing path, may converge later).
    Terrain,
}

impl RenderPass {
    /// Parse from string (used by `#@shader pass=...`).
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim() {
            "mesh_opaque" => Some(Self::MeshOpaque),
            "mesh_transparent" => Some(Self::MeshTransparent),
            "skybox" => Some(Self::Skybox),
            "fullscreen" => Some(Self::Fullscreen),
            "terrain" => Some(Self::Terrain),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::MeshOpaque => "mesh_opaque",
            Self::MeshTransparent => "mesh_transparent",
            Self::Skybox => "skybox",
            Self::Fullscreen => "fullscreen",
            Self::Terrain => "terrain",
        }
    }
}

/// Property kind — determines how a value is stored, validated, and bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PropertyKind {
    Float,
    Color,
    Vec3,
    Vec4,
    Texture2d,
    TextureCube,
}

impl PropertyKind {
    /// Parse from string (used by `#@prop name kind default`).
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim() {
            "float" => Some(Self::Float),
            "color" => Some(Self::Color),
            "vec3" => Some(Self::Vec3),
            "vec4" => Some(Self::Vec4),
            "texture2d" => Some(Self::Texture2d),
            "texture_cube" | "texturecube" => Some(Self::TextureCube),
            _ => None,
        }
    }
}

/// A single property's metadata, extracted from a `#@prop` line.
#[derive(Clone, Debug)]
pub struct ShaderPropertyMeta {
    /// Property name, e.g. `"_BaseColor"`. Must match keys in `MaterialAsset`.
    pub name: String,
    /// Value kind (float, color, texture2d, ...).
    pub kind: PropertyKind,
    /// Default value when the material does not specify this property.
    pub default: PropDefault,
    /// Binding index, filled from the `@binding(N)` of the associated WGSL entry.
    /// None until the preprocessor associates it with a binding.
    pub binding: Option<u32>,
}

/// Default value for a property, parsed from the `#@prop` line.
#[derive(Clone, Debug)]
pub enum PropDefault {
    Float(f32),
    Color([f32; 4]),
    Vec3([f32; 3]),
    Vec4([f32; 4]),
    /// Texture fallback name: "white", "black", "normal", etc.
    Texture(String),
}

/// Alpha output mode for a pass. Parsed from `#@shader blend=...`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BlendMode {
    /// Standard alpha blending (`src-alpha, 1-src-alpha`). Mesh default.
    #[default]
    Alpha,
    /// Additive (`one, one`) — bright particles, glows.
    Additive,
}

impl BlendMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim() {
            "alpha" | "" => Some(Self::Alpha),
            "additive" => Some(Self::Additive),
            _ => None,
        }
    }
}

/// Face culling of the mesh pipelines. Parsed from `#@shader cull=...`;
/// `Auto` (the default, key omitted) keeps the per-pass default —
/// `mesh_opaque` culls back faces, `mesh_transparent` culls nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CullMode {
    /// Per-pass default (opaque → back faces, transparent → none).
    #[default]
    Auto,
    /// Cull back faces (front-facing triangles stay visible).
    Back,
    /// Cull front faces (interior / flipped-geometry views).
    Front,
    /// Cull nothing: two-sided geometry (foliage cards, cloth, awnings).
    None,
}

impl CullMode {
    /// Parse from string (used by `#@shader cull=...`).
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim() {
            "back" => Some(Self::Back),
            "front" => Some(Self::Front),
            "none" => Some(Self::None),
            _ => None,
        }
    }
}

/// Depth-buffer handling of the mesh pipelines. Parsed from
/// `#@shader depth=...`; `Normal` (the default, key omitted) = depth-tested
/// with `LessEqual`, `None` = the draw ignores the depth buffer entirely
/// (always passes, never writes — HUD-like overlays, use-target markers).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ShaderDepth {
    /// Depth-tested (`LessEqual`), writes depth in depth-capable passes.
    #[default]
    Normal,
    /// Ignores the depth buffer: always passes, never writes.
    None,
}

impl ShaderDepth {
    /// Parse from string (used by `#@shader depth=...`).
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim() {
            "normal" | "" => Some(Self::Normal),
            "none" => Some(Self::None),
            _ => None,
        }
    }
}

/// How a shader's material textures are sampled. Parsed from
/// `#@shader filter=...`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TextureFilter {
    /// Nearest texels with a linear mip chain: pixel atlases. The default.
    #[default]
    Nearest,
    /// Trilinear with anisotropy: photographs and baked scenes.
    Linear,
}

impl TextureFilter {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim() {
            "nearest" | "" => Some(Self::Nearest),
            "linear" => Some(Self::Linear),
            _ => None,
        }
    }
}

/// A preprocessor define whose activation is driven by a cvar
/// (`define=FULLBRIGHT:r_fullbright` in `#@shader`). The shader registry
/// compiles one variant per active define-set: when the cvar is currently
/// truthy the define is on, when not the define is off — materials and
/// entities never rebuild on a toggle, the mesh pipeline caches pick the
/// compiled variant at draw time.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CvarDefine {
    /// Preprocessor define name (`#ifdef FULLBRIGHT`).
    pub define: String,
    /// Cvar that selects the variant (`r_fullbright`).
    pub cvar: String,
}

/// Shader-level metadata, extracted from `#@shader` line(s).
#[derive(Clone, Debug, Default)]
pub struct ShaderMeta {
    /// Render pass (pipeline category). None = error / not set.
    pub pass: Option<RenderPass>,
    /// Sort key within the pass (lower = drawn first).
    pub queue: u32,
    /// Skinned mesh opaque: group 0 includes a bone palette (`mesh_skinned` layout).
    pub skinned: bool,
    /// Alpha output mode (`blend=additive` for particles/glows).
    pub blend: BlendMode,
    /// Face culling override for the mesh pipelines (`cull=none` for
    /// two-sided geometry). [`CullMode::Auto`] keeps the per-pass default.
    pub cull: CullMode,
    /// Depth-buffer handling (`depth=none` ignores the depth buffer).
    pub depth: ShaderDepth,
    /// Optional `#@vertex` mesh channel list (see [`super::vertex_layout`]).
    pub vertex_layout: Option<super::vertex_layout::VertexLayoutSpec>,
    /// Property declarations, in source order.
    pub properties: Vec<ShaderPropertyMeta>,
    /// Texture sampling of the materials (`filter=linear` for photographs).
    pub texture_filter: TextureFilter,
    /// Cvar-driven defines (`define=NAME:cvar`), in declaration order. Only
    /// shaders declaring these react to the bound cvars.
    pub cvar_defines: Vec<CvarDefine>,
}
