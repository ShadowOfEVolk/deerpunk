//! Shader registry — loads `.wgsl` files, preprocesses `#@` metadata,
//! compiles via naga, reflects bind group layouts, caches by (path, defines).
//!
//! See `.tasks/todo/TASK-002` for the `#@` decorator format.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use deerpunk_engine_common::material::{
    shader_meta::BlendMode, RenderPass, ShaderMeta, ShaderPreprocessor, VertexLayoutSpec,
};

use crate::shader_fallback::ERROR_MESH_WGSL;

/// Stable id for a compiled shader variant.
pub type ShaderId = deerpunk_engine_common::material::ShaderId;

/// A loaded shader: metadata + WGSL source + compiled bind group layout entries.
#[derive(Clone)]
pub struct ShaderDef {
    pub id: ShaderId,
    /// Load path key (`file://shaders/brush.wgsl`, etc.).
    pub path: String,
    pub meta: ShaderMeta,
    /// Clean WGSL (no `#@`, `#define` applied) — ready for wgpu::ShaderSource.
    pub wgsl: String,
    /// Raw WGSL the last compile ran on (the `#@`/`#include` form), kept so
    /// the shadow-caster variant can be compiled from the same source.
    pub source: Arc<str>,
    /// Preprocessor defines the variant was compiled with.
    pub defines: Vec<String>,
    /// Reflected bind group layout entries (group 0 = material group).
    pub bindings: Vec<BindingEntry>,
    /// Set when the requested WGSL failed and [`ERROR_MESH_WGSL`] was substituted.
    pub compile_error: Option<String>,
    /// The `#@vertex` layout. A mesh pass always carries one: the preprocessor
    /// rejects a mesh shader without the line. Other passes have none.
    pub vertex_layout: Option<VertexLayoutSpec>,
    /// True when any function of the compiled WGSL contains a `discard`
    /// (`naga::Statement::Kill`; over-approximation). The occlusion depth
    /// prepass keeps such fragment stages — cutout texels must not write
    /// depth — and drops the fragment stage of everything else.
    pub fragment_discards: bool,
}

/// A reflected binding entry from naga.
#[derive(Clone, Debug)]
pub struct BindingEntry {
    pub group: u32,
    pub binding: u32,
    /// Element kind: for a `binding_array<...>` this is the kind of the array's
    /// base type (an array of `texture_2d_array` reports [`BindingKind::Texture2dArray`]).
    pub kind: BindingKind,
    /// True when the binding is a `binding_array<...>` (e.g. the texture set).
    pub array: bool,
    pub visibility: BindingVisibility,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BindingKind {
    Uniform,
    Storage,
    Texture2d,
    Texture2dArray,
    TextureCube,
    Sampler,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BindingVisibility {
    Vertex,
    Fragment,
    All,
}

/// Registry of compiled shader variants. Cached by (path, sorted defines).
pub struct ShaderRegistry {
    /// ShaderId → ShaderDef. Index 0 = none.
    defs: Vec<Arc<ShaderDef>>,
    /// (path, sorted_defines) → ShaderId
    cache: HashMap<(String, String), ShaderId>,
    /// Base ShaderId → its shadow-caster variant (see
    /// [`ShaderRegistry::load_shadow_variant`]).
    shadow_variants: HashMap<ShaderId, ShaderId>,
}

impl ShaderRegistry {
    pub fn new() -> Self {
        Self {
            defs: Vec::new(),
            cache: HashMap::new(),
            shadow_variants: HashMap::new(),
        }
    }

    /// Load (or get cached) shader by path + defines.
    ///
    /// `path` — e.g. `"file://shaders/pbr.wgsl"` or a raw path.
    /// `defines` — preprocessor keys for ubershader variants.
    /// `source` — the raw .wgsl file contents (caller reads the file).
    pub fn load(
        &mut self,
        path: &str,
        defines: &[String],
        source: &str,
        content_root: &Path,
    ) -> Result<ShaderId, String> {
        let defines_key = canonical_defines(defines);
        let cache_key = (path.to_string(), defines_key.clone());

        if let Some(&id) = self.cache.get(&cache_key) {
            return Ok(id);
        }

        match compile_shader_source(path, defines, source, content_root) {
            Ok((meta, wgsl, bindings, fragment_discards)) => {
                let id = self.defs.len() as ShaderId + 1;
                self.defs.push(Arc::new(make_shader_def(
                    id,
                    path,
                    meta,
                    Arc::from(source),
                    defines.to_vec(),
                    wgsl,
                    bindings,
                    fragment_discards,
                    None,
                )));
                self.cache.insert(cache_key, id);
                crate::upload_log::shader(path, &defines_key);
                Ok(id)
            }
            Err(e) => {
                log::error!(
                    "[shader] '{path}' (defines={defines_key:?}): {e} — using engine error material"
                );
                let (meta, wgsl, bindings, fragment_discards) =
                    compile_shader_source(path, &[], ERROR_MESH_WGSL, content_root)
                        .map_err(|e2| format!("engine error shader failed: {e2}"))?;
                let id = self.defs.len() as ShaderId + 1;
                self.defs.push(Arc::new(make_shader_def(
                    id,
                    path,
                    meta,
                    Arc::from(ERROR_MESH_WGSL),
                    Vec::new(),
                    wgsl,
                    bindings,
                    fragment_discards,
                    Some(e),
                )));
                self.cache.insert(cache_key, id);
                Ok(id)
            }
        }
    }

    /// Get a shader def by id.
    pub fn get(&self, id: ShaderId) -> Option<&Arc<ShaderDef>> {
        if id == 0 {
            return None;
        }
        self.defs.get(id as usize - 1)
    }

    /// Find a shader by path + defines (reverse lookup of the cache).
    pub fn get_by_path(&self, path: &str, defines: &[String]) -> Option<&Arc<ShaderDef>> {
        let defines_key = canonical_defines(defines);
        let key = (path.to_string(), defines_key);
        let &id = self.cache.get(&key)?;
        self.get(id)
    }

    /// Number of loaded shader variants.
    pub fn len(&self) -> usize {
        self.defs.len()
    }

    /// Human-readable shader path for HUD (`r_speeds 3`).
    pub fn path_for_id(&self, id: ShaderId) -> Option<&str> {
        self.get(id).map(|d| d.path.as_str())
    }

    /// All cached `(path, defines_key)` pairs (for hot-reload).
    pub fn cached_variants(&self) -> Vec<(String, String)> {
        self.cache.keys().cloned().collect()
    }

    /// Recompile WGSL for an already-loaded variant (same [`ShaderId`], new source).
    pub fn reload(
        &mut self,
        path: &str,
        defines: &[String],
        source: &str,
        content_root: &Path,
    ) -> Result<ShaderId, String> {
        let defines_key = canonical_defines(defines);
        let cache_key = (path.to_string(), defines_key.clone());
        let id = self
            .cache
            .get(&cache_key)
            .copied()
            .ok_or_else(|| format!("shader not loaded: {path}"))?;

        match compile_shader_source(path, defines, source, content_root) {
            Ok((meta, wgsl, bindings, fragment_discards)) => {
                self.defs[id as usize - 1] = Arc::new(make_shader_def(
                    id,
                    path,
                    meta,
                    Arc::from(source),
                    defines.to_vec(),
                    wgsl,
                    bindings,
                    fragment_discards,
                    None,
                ));
            }
            Err(e) => {
                log::error!(
                    "[shader] reload '{path}' (defines={defines_key:?}): {e} — using engine error material"
                );
                let (meta, wgsl, bindings, fragment_discards) =
                    compile_shader_source(path, &[], ERROR_MESH_WGSL, content_root)
                        .map_err(|e2| format!("engine error shader failed: {e2}"))?;
                self.defs[id as usize - 1] = Arc::new(make_shader_def(
                    id,
                    path,
                    meta,
                    Arc::from(ERROR_MESH_WGSL),
                    Vec::new(),
                    wgsl,
                    bindings,
                    fragment_discards,
                    Some(e),
                ));
            }
        }
        Ok(id)
    }
}

impl Default for ShaderRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl ShaderDef {
    /// The `#@vertex` layout; mesh passes always carry one, because the
    /// preprocessor rejects a mesh shader without the line.
    pub fn mesh_vertex_layout(&self) -> Option<&VertexLayoutSpec> {
        self.vertex_layout.as_ref()
    }

    /// Skinned opaque mesh: bone palette in group 0 binding 1 (`mesh_skinned` layout).
    pub fn uses_skinned_mesh_vertex(&self) -> bool {
        if self.meta.skinned {
            return true;
        }
        self.meta.pass == Some(RenderPass::MeshOpaque)
            && self
                .bindings
                .iter()
                .any(|b| b.group == 0 && b.binding == 1 && b.kind == BindingKind::Uniform)
    }

    /// `#@shader pass=mesh_transparent` — alpha blend, depth write off.
    pub fn mesh_transparent(&self) -> bool {
        self.meta.pass == Some(RenderPass::MeshTransparent)
    }

    /// `#@shader blend=additive` — additive instead of alpha blending.
    pub fn additive_blend(&self) -> bool {
        self.meta.blend == BlendMode::Additive
    }

    pub fn mesh_queue(&self) -> u32 {
        self.meta.queue
    }
}

/// Canonicalize defines: sorted, comma-joined. Empty → "".
fn canonical_defines(defines: &[String]) -> String {
    if defines.is_empty() {
        return String::new();
    }
    let mut sorted: Vec<&str> = defines.iter().map(|s| s.as_str()).collect();
    sorted.sort_unstable();
    sorted.join(",")
}

fn compile_shader_source(
    path: &str,
    defines: &[String],
    source: &str,
    content_root: &Path,
) -> Result<(ShaderMeta, String, Vec<BindingEntry>, bool), String> {
    let base = ShaderPreprocessor::shader_include_base(content_root, path);
    let preprocessed = ShaderPreprocessor::process_at(source, defines, base.as_deref())
        .map_err(|e| format!("shader preprocess '{path}': {e}"))?;
    let module = parse_and_validate(&preprocessed.wgsl)?;
    let bindings = reflect_bindings(&module);
    let fragment_discards = module_fragment_discards(&module);
    Ok((
        preprocessed.meta,
        preprocessed.wgsl,
        bindings,
        fragment_discards,
    ))
}

#[allow(clippy::too_many_arguments)]
fn make_shader_def(
    id: ShaderId,
    path: &str,
    meta: ShaderMeta,
    source: Arc<str>,
    defines: Vec<String>,
    wgsl: String,
    bindings: Vec<BindingEntry>,
    fragment_discards: bool,
    compile_error: Option<String>,
) -> ShaderDef {
    // A mesh pass without `#@vertex` never reaches this point: the preprocessor rejects it.
    let vertex_layout = meta.vertex_layout.clone();
    ShaderDef {
        id,
        path: path.to_string(),
        meta,
        source,
        defines,
        wgsl,
        bindings,
        compile_error,
        vertex_layout,
        fragment_discards,
    }
}

/// Parse the WGSL and validate it, catching errors early.
fn parse_and_validate(wgsl: &str) -> Result<naga::Module, String> {
    use naga::valid::{Capabilities, ValidationFlags, Validator};
    let module = naga::front::wgsl::parse_str(wgsl).map_err(|e| format!("naga parse: {e:?}"))?;
    let _ = Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(&module)
        .map_err(|e| format!("naga validate: {e:?}"))?;
    Ok(module)
}

/// True when any function of the module contains a `discard` statement
/// (`naga::Statement::Kill`), nested blocks included. Over-approximates: the
/// occlusion depth prepass keeps such fragment stages, never drops one.
pub(crate) fn module_fragment_discards(module: &naga::Module) -> bool {
    fn block_discards(block: &naga::Block) -> bool {
        block.iter().any(|statement| match statement {
            naga::Statement::Kill => true,
            naga::Statement::Block(inner) => block_discards(inner),
            naga::Statement::If { accept, reject, .. } => {
                block_discards(accept) || block_discards(reject)
            }
            naga::Statement::Switch { cases, .. } => {
                cases.iter().any(|case| block_discards(&case.body))
            }
            naga::Statement::Loop {
                body,
                continuing,
                break_if: _,
            } => block_discards(body) || block_discards(continuing),
            _ => false,
        })
    }
    // Entry points (`@fragment fs_main`, …) live outside `module.functions`.
    module
        .functions
        .iter()
        .any(|(_, function)| block_discards(&function.body))
        || module
            .entry_points
            .iter()
            .any(|entry| block_discards(&entry.function.body))
}

/// Reflect bind group entries from a parsed naga module.
///
/// Extracts all `@group(N) @binding(M)` resource bindings.
fn reflect_bindings(module: &naga::Module) -> Vec<BindingEntry> {
    let mut entries = Vec::new();

    // Walk module types and global variables for @group/@binding.
    for (_, var) in module.global_variables.iter() {
        let Some(binding) = &var.binding else {
            continue;
        };
        let group = binding.group;
        let binding_idx = binding.binding;

        let (kind, array) = classify_binding(&module, var);
        let visibility = if var.space == naga::AddressSpace::Uniform {
            BindingVisibility::All
        } else {
            BindingVisibility::Fragment
        };

        entries.push(BindingEntry {
            group,
            binding: binding_idx,
            kind,
            array,
            visibility,
        });
    }

    entries.sort_by_key(|e| (e.group, e.binding));
    entries
}

/// Classify a naga global variable into a BindingKind, plus whether it is a
/// `binding_array` (`array == true`; `kind` then describes the element type).
fn classify_binding(module: &naga::Module, var: &naga::GlobalVariable) -> (BindingKind, bool) {
    fn image_kind(dim: naga::ImageDimension, arrayed: bool) -> BindingKind {
        match (dim, arrayed) {
            (naga::ImageDimension::D2, true) => BindingKind::Texture2dArray,
            (naga::ImageDimension::D2, false) => BindingKind::Texture2d,
            (naga::ImageDimension::Cube, _) => BindingKind::TextureCube,
            _ => BindingKind::Texture2d,
        }
    }
    match &module.types[var.ty].inner {
        naga::TypeInner::Image { dim, arrayed, .. } => (image_kind(*dim, *arrayed), false),
        naga::TypeInner::Sampler { .. } => (BindingKind::Sampler, false),
        naga::TypeInner::BindingArray { base, .. } => {
            let kind = match &module.types[*base].inner {
                naga::TypeInner::Image { dim, arrayed, .. } => image_kind(*dim, *arrayed),
                _ => BindingKind::Storage,
            };
            (kind, true)
        }
        // Buffers: naga keeps the pointee type on the global (`array<..>` /
        // `struct ..`); storage buffers report [`BindingKind::Storage`].
        naga::TypeInner::Array { .. } | naga::TypeInner::Struct { .. } => {
            let kind = if matches!(var.space, naga::AddressSpace::Storage { .. }) {
                BindingKind::Storage
            } else {
                BindingKind::Uniform
            };
            (kind, false)
        }
        _ => (BindingKind::Uniform, false),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_and_reflect() {
        let src = r#"#@shader pass=mesh_opaque queue=1000
#@vertex position float3

#@prop _BaseColor color [1,1,1,1]
@group(0) @binding(0) var<uniform> u_material: MaterialUniform;

#@prop _BaseMap texture2d white
@group(0) @binding(1) var base_map: texture_2d<f32>;

@group(0) @binding(2) var samp: sampler;

struct MaterialUniform {
    base_color: vec4<f32>,
};

@vertex
fn vs_main(@location(0) pos: vec3<f32>) -> @builtin(position) vec4<f32> {
    return vec4<f32>(pos, 1.0);
}

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    return u_material.base_color;
}
"#;
        let mut reg = ShaderRegistry::new();
        let id = reg.load("test.wgsl", &[], src, Path::new(".")).unwrap();
        let def = reg.get(id).unwrap();
        assert_eq!(def.meta.pass, Some(RenderPass::MeshOpaque));
        assert_eq!(def.meta.properties.len(), 2);
        assert_eq!(def.bindings.len(), 3);
        assert_eq!(def.bindings[0].binding, 0);
        assert_eq!(def.bindings[0].kind, BindingKind::Uniform);
        assert!(!def.bindings[0].array);
        assert_eq!(def.bindings[1].binding, 1);
        assert_eq!(def.bindings[1].kind, BindingKind::Texture2d);
        assert!(!def.bindings[1].array);
        assert_eq!(def.bindings[2].binding, 2);
        assert_eq!(def.bindings[2].kind, BindingKind::Sampler);
        assert!(!def.bindings[2].array);
    }

    /// `binding_array` bindings report the element kind with `array == true`;
    /// storage SSBOs report `Storage` (texture-set / mesh-globals layout).
    #[test]
    fn binding_array_reflects_element_kind() {
        let src = r#"enable wgpu_binding_array;
#@shader pass=mesh_opaque queue=1000
#@vertex position float3
struct MaterialData {
    color: vec4<f32>,
};
struct LightsUniform2 {
    count: u32,
};
@group(1) @binding(0) var<storage, read> materials: array<MaterialData>;
@group(1) @binding(1) var u_albedo: binding_array<texture_2d_array<f32>, 8>;
@group(1) @binding(2) var u_2d: binding_array<texture_2d<f32>, 4>;
@group(1) @binding(3) var samp: sampler;
@group(2) @binding(0) var<uniform> lights_u: LightsUniform2;
@vertex fn vs_main(@location(0) p: vec3<f32>) -> @builtin(position) vec4<f32> { return vec4<f32>(p, 1.0); }
@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }
"#;
        let mut reg = ShaderRegistry::new();
        let id = reg.load("arr.wgsl", &[], src, Path::new(".")).unwrap();
        let def = reg.get(id).unwrap();
        let find = |g: u32, b: u32| {
            def.bindings
                .iter()
                .find(|e| e.group == g && e.binding == b)
                .unwrap()
        };
        let materials = find(1, 0);
        assert_eq!(materials.kind, BindingKind::Storage);
        assert!(!materials.array);
        let albedo = find(1, 1);
        assert_eq!(albedo.kind, BindingKind::Texture2dArray);
        assert!(albedo.array);
        let plain_2d = find(1, 2);
        assert_eq!(plain_2d.kind, BindingKind::Texture2d);
        assert!(plain_2d.array);
        assert_eq!(find(1, 3).kind, BindingKind::Sampler);
        assert!(!find(1, 3).array);
        assert_eq!(find(2, 0).kind, BindingKind::Uniform);
    }

    #[test]
    fn broken_shader_uses_error_material() {
        let mut reg = ShaderRegistry::new();
        let id = reg
            .load("bad.wgsl", &[], "not valid wgsl {{{", Path::new("."))
            .unwrap();
        let def = reg.get(id).unwrap();
        assert!(def.compile_error.is_some());
        assert!(def.wgsl.contains("0.92, 0.08, 0.78"));
    }

    #[test]
    fn cache_dedup() {
        let src = r#"#@shader pass=mesh_opaque queue=0
#@vertex position float3
@group(0) @binding(0) var<uniform> u: f32;
@vertex fn vs(@location(0) p: vec3<f32>) -> @builtin(position) vec4<f32> { return vec4<f32>(p, 1.0); }
@fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }
"#;
        let mut reg = ShaderRegistry::new();
        let id1 = reg.load("a.wgsl", &[], src, Path::new(".")).unwrap();
        let id2 = reg.load("a.wgsl", &[], src, Path::new(".")).unwrap();
        assert_eq!(id1, id2);
    }

    /// `discard` detection drives the depth prepass: a discarding fragment
    /// stage survives in the depth-only pipeline (cutout texels must not
    /// write depth), a plain one is dropped. Nested blocks count too.
    #[test]
    fn fragment_discards_flags_kill_statements() {
        let plain = r#"#@shader pass=mesh_opaque queue=0
#@vertex position float3
@group(0) @binding(0) var<uniform> u: f32;
@vertex fn vs(@location(0) p: vec3<f32>) -> @builtin(position) vec4<f32> { return vec4<f32>(p, 1.0); }
@fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }
"#;
        let cutout = r#"#@shader pass=mesh_opaque queue=0
#@vertex position float3
@group(0) @binding(0) var<uniform> u: f32;
@vertex fn vs(@location(0) p: vec3<f32>) -> @builtin(position) vec4<f32> { return vec4<f32>(p, 1.0); }
@fragment fn fs(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    if (uv.x < 0.5) {
        discard;
    }
    return vec4<f32>(1.0);
}
"#;
        let mut reg = ShaderRegistry::new();
        let plain_id = reg.load("plain.wgsl", &[], plain, Path::new(".")).unwrap();
        assert!(!reg.get(plain_id).unwrap().fragment_discards);
        let cutout_id = reg
            .load("cutout.wgsl", &[], cutout, Path::new("."))
            .unwrap();
        assert!(reg.get(cutout_id).unwrap().fragment_discards);
    }
}
#[cfg(test)]
mod billboard_gpu_tests {
    const INTERNAL: &str = "../engine-resource/assets/internal";

    fn internal_path(rel: &str) -> std::path::PathBuf {
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join(INTERNAL)
            .join(rel)
    }

    fn compile(path: &str, rel: &str) -> Result<(), String> {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(INTERNAL);
        let src = std::fs::read_to_string(internal_path(rel))
            .unwrap_or_else(|e| panic!("{rel} on disk: {e}"));
        super::compile_shader_source(path, &[], &src, &root).map(|_| ())
    }

    /// The native instanced particle shader (static quad + 40-byte
    /// `GpuParticle` instances) must survive preprocess + naga reflect.
    #[test]
    fn internal_billboard_instanced_shader_reflects() {
        let res = compile(
            "internal://shaders/particles/billboard_instanced.wgsl",
            "shaders/particles/billboard_instanced.wgsl",
        );
        assert!(res.is_ok(), "billboard_instanced.wgsl: {:?}", res.err());
    }
}
